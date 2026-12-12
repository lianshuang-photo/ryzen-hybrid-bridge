# 多模型支持、Qwen3.5-9B 满血预填解锁与 MoE 边界实测

本文档记录 `ryzen-hybrid-bridge` 在 AMD Ryzen AI 9 HX 470（Radeon 890M + XDNA2 NPU，Omarchy Linux，双通道内存）上扩展至 **Qwen3.5-9B** 的完整方案，以及与 **Qwen4-35B-A3B (MoE)** 的对比实测结论。

---

## 一、Qwen3.5-9B 直接兼容与 Acc16 预填解锁

### 1.1 状态几何完全同构，C++ 桥接层零改动

`Qwen3.5-9B` 与 `Qwen3.5-4B` 虽然在隐层宽度和中间层宽度不同（9B 为 `hidden_size = 4096`、`intermediate_size = 12288`；4B 为 `2560 / 9216`），但两者的**跨设备持久状态尺寸与层排布完全一致**：
- 总层数：`32` 层（每 4 层为 1 组：3 层 Gated DeltaNet + 1 层全注意力）
- 8 层全注意力 KV 状态：`num_key_value_heads = 4`，`head_dim = 256`，`KV_WIDTH = 1024`
- 24 层 GDN 状态：`CHANNELS = 8192`，`VALUE_HEADS = 32`，`HEAD_DIM = 128`，`KERNEL = 3`

因此 `src/flm_worker.cpp`、`src/vulkan_worker.cpp` 与 `tools/transfer.py` 无需修改即可直接以相同格式无缝交接 `Qwen3.5-9B`。

### 1.2 为什么官方 `Qwen3.5-9B-NPU2` 需要补齐 Acc16 内核

FastFlowLM 官方发行包（实测至 `v1.0.15` 与 `v1.0.16`）中的 `xclbins/Qwen3.5-9B-NPU2` 仅携带了基础的 `mm.xclbin`、`conv.xclbin`、`attn.xclbin`、`GateDeltaNet_prefill.xclbin`、`layer.xclbin` 与 `lm_head.xclbin`，**缺少以下 4 个通用预填内核与开关文件**：
- `mm_acc16.xclbin`
- `mm_rtm2_glu.xclbin`
- `qwen3_5.switches`（启用 `GDN_CHUNK_MODE=1` 等分块预填加速开关）
- `qwen3_5_acc16.switches`

检查 FastFlowLM `qwen3_5vl_acc16.hpp` 与 `qwen3_5vl_prefill.hpp` 可确认，这 4 个文件在 4B 与 9B 之间**完全与隐层维度解耦**（矩阵乘的 `Din/256` 经由运行时参数传入，注意力与 GDN 头尺寸完全一致）。只保留 9B 原生 `layer.xclbin` / `lm_head.xclbin`，并从同版本的 `Qwen3.5-4B-NPU2` 补齐上述 4 个文件后，9B NPU 预填速度即可从 `~489 tok/s` 拉满至 `~1,182 tok/s`。

### 1.3 转换与运行命令

~~~bash
# 1. 从本地 Qwen3.5-9B GGUF 转换出与桥接匹配的 NPU Q4NX 包（与步骤 3 使用同一份 GGUF）
#    tools/convert_q4nx.py 会自动放行 Qwen35_9B、将 Q4_1 提升为 Q4_K，
#    并在存在独立 output.weight 时跳过重复的 embed_tokens 导出
python3 tools/convert_q4nx.py \
  "$GGUF_9B" "$Q4NX_MODEL_9B" \
  --flm-source "$FLM_SOURCE" --template "$FLM_9B_TEMPLATE" --link-template

# 2. 从同版本 FastFlowLM 目录组装 Qwen3.5-9B-Acc16-NPU2 内核目录
python3 tools/prepare_9b_xclbins.py --flm-root "$FLM_ROOT"

# 3. 运行 9B 桥接评测（指定 --xclbin-folder Qwen3.5-9B-Acc16-NPU2）
python3 tools/run.py \
  --flm "$FLM_BINARY" --flm-worker build/flm-worker.so --npu-model "$Q4NX_MODEL_9B" \
  --xclbin-folder Qwen3.5-9B-Acc16-NPU2 \
  --vulkan-worker build/vulkan-worker \
  --cpu-backend "$FABRIC_LIB/libqvac-ggml-cpu-zen4.so" \
  --vulkan-backend "$FABRIC_LIB/libqvac-ggml-vulkan.so" --gguf "$GGUF_9B" \
  --prompt examples/retrieval-7k.txt --expect R5F79Q --expect K8X41V \
  --log-dir runs/qwen35-9b-acc16
~~~

---

## 二、890M 实测数据：`Qwen3.5-9B` 消融与全量化矩阵

以下全部测试在 EVO-X1 Pro（890M，`/dev/shm` 暂存，P2 代码 `--transfer direct --kv-type f16 --max-gpu-tail 256`）上完成，全部条目均命中 `2/2` 验收码且与纯 Vulkan 基线保持完全一致的首 token。

### 2.1 预填内核消融（7,383 token，`UD-Q4_K_XL`）

| NPU xclbin 配置 | NPU 预填耗时 | NPU 预填速度 | 接力首字 TTFT | 纯 Vulkan 首字 | 相对纯 Vulkan |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原厂 `Qwen3.5-9B-NPU2` | `14.66 s` | `489 tok/s` | `15.38 s` | `15.76 s` | `1.03×` |
| + `mm_rtm2_glu` + `qwen3_5.switches` | `9.25 s` | `775 tok/s` | `9.95 s` | `15.76 s` | `1.58×` |
| **+ `mm_acc16` + `qwen3_5_acc16.switches`** | **`6.06 s`** | **`1,182 tok/s`** | **`6.76 s`** | `15.76 s` | **`2.33×`** |

### 2.2 冷启动全量化端到端矩阵（Acc16 混合接力 vs 纯 Vulkan）

| GGUF 量化版本 | 输入 token | 纯 Vulkan 首字 | Acc16 接力首字 | 相对纯 Vulkan | 纯 Vulkan / Acc16 出字 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.5-9B UD-Q4_K_XL` | `4,107` | `8.63 s` | **`3.64 s`** | **`2.37×`** | `15.05 / 15.01 tok/s` |
| `Qwen3.5-9B UD-Q4_K_XL` | `7,383` | `15.76 s` | **`6.76 s`** | **`2.33×`** | `14.87 / 14.91 tok/s` |
| `Qwen3.5-9B UD-Q4_K_XL` | `14,421` | `31.76 s` | **`13.84 s`** | **`2.29×`** | `14.23 / 14.16 tok/s` |
| `Qwen3.5-9B UD-IQ3_XXS` | `4,107` | `8.76 s` | **`3.64 s`** | **`2.41×`** | `21.14 / 21.28 tok/s` |
| `Qwen3.5-9B UD-IQ3_XXS` | `7,383` | `15.77 s` | **`6.61 s`** | **`2.39×`** | `20.75 / 20.89 tok/s` |
| `Qwen3.5-9B UD-IQ3_XXS` | `14,421` | `31.76 s` | **`13.81 s`** | **`2.30×`** | `19.63 / 19.75 tok/s` |
| `Qwen3.5-9B UD-IQ2_XXS` | `4,107` | `8.16 s` | **`3.60 s`** | **`2.27×`** | `26.25 / 26.21 tok/s` |
| `Qwen3.5-9B UD-IQ2_XXS` | `7,383` | `14.77 s` | **`6.59 s`** | **`2.24×`** | `25.55 / 25.49 tok/s` |
| `Qwen3.5-9B UD-IQ2_XXS` | `14,421` | `29.72 s` | **`13.75 s`** | **`2.16×`** | `23.96 / 23.90 tok/s` |

### 2.3 `--prefix-cache` 多轮增量表现（9B `UD-Q4_K_XL`）

| 场景 | 纯 Vulkan + 缓存首字 | Acc16 混合 + 缓存首字 | 说明 |
| --- | ---: | ---: | --- |
| 7.4K 同文档短追问 | `0.62 s` | **`0.61 s`** | 命中 GPU `kv_unified` 锚点并跳过 NPU |
| 7.4K -> 11.4K 大增量续贴文档 | `9.65 s` | **`4.85 s`（`1.99×`）** | NPU 增量预填 4,096 token 仅耗时 `4.09 s` |

---

## 三、MoE 模型（`Qwen4-35B-A3B`）异构边界与 890M 桌面混载实测

我们在同一台 890M 上通过独立的实验性探测桥接（NPU 端使用 `FastFlowLM v1.0.15 / v1.0.16`，Vulkan 解码端使用 `Qwen4-35B-A3B-UD-IQ2_XS`、`batch = ubatch = 2048`），评估了 35B 级高稀疏 MoE 模型（256 选 8 路由 + QSA 稀疏注意力 + GDN + 21 GB Engram PLE）在双通道平台上的收益边界：

### 3.1 空载跨长度对比（`v1.0.15` vs `v1.0.16` vs 纯 Vulkan）

| 输入长度 | `v1.0.15` NPU 预填 / 接力首字 | `v1.0.16` NPU 预填 / 接力首字 | 纯 Vulkan TTFT | `v1.0.16` 接力 vs 纯 Vulkan |
| --- | ---: | ---: | ---: | --- |
| **7K** (`7,381` tok) | `18.66 s` (`396 tok/s`) / `18.92 s` | `15.93 s` (`463 tok/s`) / `16.53 s` | `14.76 s` (`500 tok/s`) | 慢 `1.77 s` (`0.89×`) |
| **14K** (`14,836` tok) | `35.39 s` (`419 tok/s`) / `35.77 s` | `31.63 s` (`469 tok/s`) / `32.74 s` | `31.55 s` (`470 tok/s`) | 预填持平，总首字慢 `1.20 s` (`0.96×`) |
| **32K** (`32,667` tok) | `84.76 s` (`385 tok/s`) / `85.45 s` | **`71.15 s`** (`459 tok/s`) / **`73.63 s`** | `79.31 s` (`412 tok/s`) | **快 `5.68 s`（`1.08×`，预填快 `8.16 s`）** |
| **64K** (`65,254` tok) | `161.83 s` (`403 tok/s`) / `163.33 s` | **`147.83 s`** (`441 tok/s`) / **`152.50 s`** | `197.59 s` (`330 tok/s`) | **快 `45.08 s`（`1.30×`）** |

- 接力后在 Vulkan `UD-IQ2_XS` 上的解码速度维持 `22.1–25.3 tok/s`（显著高于纯 NPU 的 `~14 tok/s`）。
- **为何空载短文本不及 4B/9B 翻倍**：在 `batch = 2,048` 预填下，256 个路由专家几乎全部激活，NPU 仍需流式读取全量 `21.35 GB` `Q4NX` 权重（比 Vulkan `13 GB` `UD-IQ2_XS` 多近 64% 内存流量），在双通道内存下被带宽限制在 `~469 tok/s`；且 Qwen4 目前仍有 >55% 预填时间留在 CPU 上（QSA 稀疏选块/注意力 + GDN 递推 + Hyper-Connections/PLE）。

### 3.2 桌面混载实测（14K 预填 + 并发 1080p 120 FPS OpenGL ES 3D 渲染）

在 `/dev/dri/renderD128` 并发运行 `1920x1080` 光线步进 3D 渲染（锁定 120 FPS 目标，模拟高刷桌面/合成器/视频着色器负载），通过 `hwmon` (`amdgpu PPT` / `k10temp`) 与 `gpu_busy_percent` 在 14K 预填窗口以 100 ms 间隔采样：

| 混载场景 (14K prompt) | LLM 首字 TTFT | 3D 平均 FPS | 3D 1% Low FPS | 帧时间 均值 / P99 / 最大 (ms) | iGPU 占用率 | APU PPT 均值 / 预填能耗 | GPU 均值温度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **仅 1080p120 3D 负载** | — | `120.00 FPS` | `115.45 FPS` | `8.33 / 8.66 / 9.14 ms` | `58.0%` | `52.26 W` / — | `68.7 °C` |
| **纯 Vulkan 14K + 3D 混载** | `59.95 s` *(慢 +90.0%)* | `114.48 FPS` | `63.25 FPS` | `8.73 / 15.81 / 61.92 ms` | `99.3%` | `53.99 W` / `3,236.8 J` | `77.2 °C` |
| **NPU `v1.0.16` 14K + 3D 混载** | **`35.45 s` (`1.69×`)** | **`119.05 FPS`** | **`99.77 FPS`** | `8.40 / 10.02 /` **`11.39 ms`** | **`71.0%`** | `53.97 W` / **`1,900.6 J` (-41.3%)** | **`69.3 °C` (-7.9 °C)** |

结论：对于 **Qwen3.5-4B / 9B** 稠密模型，本桥接可直接提供 **`2.0× ~ 2.4×`** 的冷启动加速与 **`2.0×`** 长文追问加速；对于 **Qwen4-35B-A3B** 等超大 MoE 模型，异构桥接的主要价值在于 **64K+ 超长文节省数十秒、`1.7×` 于纯 NPU 的出字速度，以及在桌面伴随 GPU 负载时把 14K 混载首字快出 `1.69×`、最大帧卡顿降低 `5.4×`、预填能耗降低 `41.3%`**。
