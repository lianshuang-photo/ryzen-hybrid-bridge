# 890M 复测

极摩客 EVO-X1 Pro，Ryzen AI 9 HX 470，Radeon 890M，Omarchy Linux，暂存目录位于 `/dev/shm`（tmpfs），至多输出 96 token。两条路径均以 Python `perf_counter()` 从发起请求计到收到首 token 通知，均计入一次分词并找回全部验收码。

## 端到端对照（P1：`--transfer direct --kv-type f16 --max-gpu-tail 256`）

| GGUF | 输入 token | 纯 Vulkan 首字 | PR #6 基线首字 | P1 接力首字 | 相对纯 Vulkan | 纯 Vulkan / P1 出字 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B UD-Q4_K_XL | 4,107 | 5.24 s | 3.36 s | **2.70 s** | **1.94×** | 24.52 / **24.89 tok/s** |
| Qwen3.5-4B UD-Q4_K_XL | 7,383 | 9.63 s | 5.48 s | **4.85 s** | **1.99×** | 23.94 / **24.47 tok/s** |
| Qwen3.5-4B UD-Q4_K_XL | 14,421 | 19.74 s | 11.62 s | **10.58 s** | **1.87×** | 22.60 / **22.94 tok/s** |
| Qwen3.5-4B UD-IQ2_XXS | 4,107 | 5.17 s | — | **2.70 s** | **1.91×** | 40.04 / **40.76 tok/s** |
| Qwen3.5-4B UD-IQ2_XXS | 7,383 | 8.98 s | 5.65 s | **4.85 s** | **1.85×** | 38.95 / **39.29 tok/s** |

*(注：`UD-IQ2_XXS` 在 14,421 token 样本上因低比特量化自身精度限制，纯 Vulkan 对照与接力路径均丢失验收码，未列入上表。)*

## 关键消融结论

- **C++ 直出 + 只读 `mmap` + `flm_state` 复用**（`--max-gpu-tail 0`，`UD-Q4_K_XL`）：7,383 token 状态交接总开销（导出 + 转换 + 导入）由 `0.67 s` 降至 `0.11 s`（6.0×），14,421 token 由 `1.06 s` 降至 `0.18 s`（6.0×），同时省去中间 `state.bin` 与 Vulkan 侧 `std::string` 全量零初始化缓冲。
- **512-token NPU 分块对齐**（`--max-gpu-tail 256`）：NPU 预填会向上对齐到 512 并运行 `lm_head`；把 ≤ 256 的尾部余数交由 Vulkan 批量计算后，4,107 token（余 10）首字由 `2.86 s` 降至 `2.57 s`，14,421 token（余 84）由 `10.65 s` 降至 `10.42 s`；同时对余数 480（7,649 token）保持 NPU 处理（`4.99 s`），避免盲目设为 `512` 引起的 `+303 ms` 反劣化。
- **KV 类型实测（`f16` vs `bf16`）**：`bf16` KV 可正确接力且首 token 一致，但 Zen 5 AVX-512F/F16C 转换已达内存带宽极限（导出耗时 `0.080 s` vs `0.081 s` 无显著差异），且 RADV 驱动报告 `bf16: 0` 使 `bf16` 出字略慢约 0.5%–2%（`UD-IQ2_XXS` 7K：`38.95` vs `39.74 tok/s`），因此默认保持 `f16`。

## 增量 Prefix Cache 复测（P2：`--prefix-cache --max-gpu-delta 512`，`UD-Q4_K_XL`）

为避免两种路径共享同一份上下文槽位，`--prefix-cache --mode both` 采用两段独立连续会话先后运行（中间通过 `reset` 清理缓存），而非逐 prompt 交错；下面分别给出 `gpu-first` 与 `split-first` 两种顺序的实测，两组趋势与耗时基本一致。

从分工定位上看：**短增量追问（`ΔN ≤ 512`）在开启 `--prefix-cache` 后走同一条纯 GPU 增量续算通路（直接跳过 NPU）**，主要价值是让混合方案在多轮/同文档追问时不再退回 5 秒重算；**混合 NPU 接力的真实算力加速主要体现在首轮长文冷启动（~1.8–1.9×）与对话中途续贴大段新文档（~1.6×）**。

| 场景 | 纯 Vulkan + 缓存首字 (`gpu-first` / `split-first`) | P2 首字 (`gpu-first` / `split-first`) | 命中与增量指标 |
| --- | ---: | ---: | --- |
| 同 7K 文档首问（冷启动，7,383 tok） | `9.242 s` / `9.346 s` | **`5.065 s` / `4.928 s`** | `prefix_import_s = 0.025 s`，`cache_restore_s = 0`，`decode_tps = 24.88–25.23 tok/s` |
| 同 7K 文档第 2 问（7,377 tok） | `0.388 s` / `0.394 s` | **`0.376 s` / `0.383 s`** | `gpu_cached_tokens = 7,168`，补算 `209` tok，`cache_restore_s ≈ 0.5–0.6 ms`，跳过 NPU |
| 同 7K 文档第 3 问（7,377 tok） | `0.381 s` / `0.398 s` | **`0.379 s` / `0.392 s`** | MRU 命中续期保留 `7,168` 锚点，仍跳过 NPU 并准确提取目标条目 |
| 多轮 ChatML 剥离 `<think>`（7,435 tok，第 2 轮） | — | **`0.458 s`**（首轮 `4.954 s`） | 命中 Pre-`<think>` / 512 对齐锚点 `7,168`，补算 `267` tok，`cache_restore_s = 0.50 ms` |
| 7K → 11.4K 大增量续贴文档（11,409 tok） | `5.877 s` / `5.897 s`（算 `4,241` tok） | **`3.625 s` / `3.620 s`**（NPU 算 `4,096` tok） | NPU 续算 `7,168 -> 11,264`（`prefill_s = 3.10 s`），`R5F79Q` + `M9T63W` 均找回 |
| 交错请求（7K → 683 tok 无关请求 → 11.4K） | — | **`3.731 s`** | 通过 `flm_state_api::state_write` 从历史槽位写回 `7,168` 后续算 `4,096`（`prefill_s = 3.186 s`） |

*(注：同版不传 `--prefix-cache` 时 `vulkan-worker` 严格保持 `n_seq_max = 1`、`kv_unified = false`，冷启动 7,383 tok 实测纯 Vulkan `9.476 s` / 接力 `5.086 s`、`decode_tps = 24.99 tok/s`、`expected_hits = 2`。)*
