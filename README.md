# Ryzen Hybrid Bridge

把 FastFlowLM 的 NPU 预填状态交给 QVAC 版 llama.cpp 的 Vulkan 后端。当前原型支持 Qwen3.5-4B 纯文本、可配置采样与 32K 上下文（默认单请求无状态，也支持通过 `--prefix-cache` 顺序复用多轮对话与长文追问前缀）。

FastFlowLM 处理 512 对齐的输入前缀（默认把不超过 `--max-gpu-tail 256` 的尾部零头留给 GPU），在 C++ 侧多线程完成 KV 精度转换与卷积/GDN 状态重排，直接写出 QVAC `llama_state_seq` 检查点。Vulkan 通过只读 `mmap` 零拷贝导入状态并验证位置，批量补算剩余输入 token，再生成所有输出。

| 设备 | 状态 |
| --- | --- |
| 极摩客 EVO-X1 Pro，Radeon 890M，Omarchy Linux | 已实测 Q4 和 IQ2（含 4K/7K/14K 接力） |
| 联想小新 Pro 16 GT，Radeon 880M，Windows 11 | 已用原版 NPU DLL 验证端到端接力，源码嵌入构建待测 |

## 依赖

- [FastFlowLM v1.0.15](https://github.com/ROCm/FastFlowLM/releases/tag/v1.0.15) 和对应的开发源码 `c8106a253a55`，Linux 使用 XRT 版及开发头文件。
- [QVAC llama.cpp 源码 `v12429.2.0`](https://github.com/tetherto/qvac-fabric-llm.cpp/tree/v12429.2.0)，以及匹配的 [QVAC Fabric 0.38.0 Linux runtime](https://www.npmjs.com/package/@qvac/fabric-linux-x64/v/0.38.0) CPU、Vulkan 插件。桥接写入的序列状态布局与这个版本绑定。Linux 解码器构建使用 CMake、Ninja、clang++ 和匹配的 libc++。
- Python 和 `pip install -r requirements.txt`。转换权重另需 FastFlowLM dev kit 的 Python 依赖。
- 一份 Qwen3.5-4B（或 Qwen3.5-9B）GGUF、对应的官方 NPU2 模型模板，以及用同一份 GGUF 转出的 FastFlowLM 模型目录；运行 9B 时建议先用 `tools/prepare_9b_xclbins.py` 组装 `Qwen3.5-9B-Acc16-NPU2` 内核目录。

## Linux 构建和复现

~~~bash
python3 tools/build_linux.py \
  --flm-source "$FLM_SOURCE" --qvac-source "$QVAC_SOURCE" \
  --fabric-lib "$FABRIC_LIB" --libcxx-root "$LIBCXX_ROOT"

python3 tools/convert_q4nx.py "$GGUF" "$Q4NX_MODEL" \
  --flm-source "$FLM_SOURCE" --template "$OFFICIAL_FLM_MODEL"

python3 tools/run.py \
  --flm "$FLM_BINARY" --flm-worker build/flm-worker.so --npu-model "$Q4NX_MODEL" \
  --vulkan-worker build/vulkan-worker \
  --cpu-backend "$FABRIC_LIB/libqvac-ggml-cpu-zen4.so" \
  --vulkan-backend "$FABRIC_LIB/libqvac-ggml-vulkan.so" --gguf "$GGUF" \
  --prompt examples/retrieval-7k.txt --expect R5F79Q --expect K8X41V \
  --log-dir runs/retrieval
~~~

`$FLM_BINARY` 指向 FastFlowLM 的原版启动器。三个工具都会校验 `--flm-source` 是否为钉死的 `c8106a253a55`；快照布局、源码补丁和 Q4NX 转换器都绑在这个版本上，不匹配不会报错而是静默出错。如果 `$FLM_SOURCE` 是 git 仓库但 commit 不对，三个工具都会直接中止，其中 `tools/build_linux.py` 和 `tools/convert_q4nx.py` 可用 `--allow-flm-revision-mismatch` 绕过；如果它是解压出来的发布包（没有 `.git`），则无从校验，三个工具只打印一行 WARNING 继续，此时需要自己确认它确实是 v1.0.15 的源码。构建脚本默认从指定源码构建 `libllama`，也可以传 `--llama-lib` 复用已构建的匹配库。`$FABRIC_LIB` 是包含 ggml 后端共享库的 0.38.0 runtime 目录。`$LIBCXX_ROOT` 含 `include/c++/v1` 和 `lib`。模型转换的目标目录和日志目录应当是新目录。

命令会启动专用 FastFlowLM 和 Vulkan 进程，每个提示生成一行 JSON 对照结果，同时连同本次运行的参数写入 `--log-dir` 下的 `results.jsonl`。`--prompt` 可重复传入；`--transfer` 默认使用 `direct`（C++ 直出检查点，也可用 `python` 走 `FLM2` + `tools/transfer.py` 对照），`--max-gpu-tail` 默认 `256`（传 `0` 退回固定 `N−1` 切分），另有 `--kv-type {f16,bf16}`、`--mode {both,split,gpu}` 和 `--min-bridge-tokens` 可调。启用 `--prefix-cache` 后，连续传入的 `--prompt` 会复用 GPU `kv_unified` 多槽位 KV/GDN 锚点与 NPU `flm_state` 历史槽位：新增 token 数不超过 `--max-gpu-delta`（默认 `512`）时直接由 Vulkan 增量续算并跳过 NPU 交接，更大增量则先在 NPU 上增量预填再接力；以 `<|im_start|>` 开头的提示词会按原生 ChatML 模板直接分词而不额外套壳。Python 从发送请求计到收到第一个 token 的通知，两条路径都计入一次分词。混合路径还包含状态导出、转换、导入和 Vulkan 补算的尾部输入 token。Q4NX 转换会重排并重新量化部分张量，GPU 出字使用原始 GGUF。

每次桥接使用独立的请求目录。请求完成或校验失败后立即清理，等待超时时保留至 FastFlowLM 停止后清理。`--work-root` 可指定有足够空间的暂存目录，例如 Linux 的 tmpfs。专用 FastFlowLM 进程在模型加载线程上处理桥接请求，加载完成的标记由桥接程序写入。更新协议后需重新构建 FastFlowLM 桥接模块和 Vulkan worker。

## 测试

状态转换层的回归测试不需要 NPU、GPU 或模型权重，合成快照后走真实的 `convert()`，再用项目自带的 `gpu_reference()` 回读并逆转所有重排。

~~~bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
~~~

- [890M 复测数据](docs/benchmark.md)
- [Qwen3.5-9B 启用与 MoE 模型实测对比](docs/models-and-moe.md)
- [Windows 移植与验证](docs/windows.md)
- [Cherry Studio 接入说明](docs/cherry-studio.md)

## 常驻进程与流式文本

重新构建 Vulkan worker 后，可以复用上面命令的模型、后端和日志参数，移除 `--prompt` 和 `--expect`，加上 `--stdio --mode split`。进程启动一次，按顺序处理多个请求。客户端负责组织对话模板、管理进程和转换 SDK 事件。混合模式下 FastFlowLM 仍使用回环地址启动。

仅使用 Vulkan 时，改用 `--stdio --mode gpu`，省略 `--flm`、`--flm-worker` 和 `--npu-model`。此模式只加载 GGUF，不启动 FastFlowLM，无需 NPU 权重。两种模式共用下方的请求和响应格式。

标准输入输出使用 UTF-8 JSON Lines。收到 `{"ready":true}` 后发送一行，等待本次生成结束后再发送下一行。

```json
{"prompt":"你好","context":4096,"inputLimit":3900,"maxTokens":128}
```

可选字段 `"sampling":{"temperature":0.7,"topK":40,"topP":0.9,"repeatPenalty":1.05,"frequencyPenalty":0,"presencePenalty":0}` 对两种模式均生效。省略时沿用贪心生成。采样器每次请求重建，仅惩罚最近 64 个已生成 token。温度默认 0（惩罚后贪心），范围 0–100。topK 默认 0（关闭），topP 默认 1，范围 0–1。重复惩罚默认 1，范围 0.01–100。频率和存在惩罚默认 0，范围 -2 到 2。请同步升级 Python 入口与 Vulkan worker。

`sampling.minP` 范围 0–1，默认 0。可用 `sampling.seed` 固定采样种子（无符号 32 位整数，4294967295 表示随机种子）。以下请求字段均为可选，默认关闭。

- `stopSequences` 最多 32 个非空字符串，单条不超过 1024 字节。命中后终止生成，不输出停止串。
- `thinkingBudget` 仅在提示词已打开思考段时传入。正整数上限为 32768，实际最多使用剩余生成预算的一半，达到限制后写入 `</think>` 和换行，计入生成预算。
- `detectLoops` 检测周期不超过 128 token、至少 6 次且覆盖至少 96 token 的完全重复。思考段重复时提前结束思考，正文重复时以 `length: true` 结束。需要输出大量重复内容时可关闭。
- `stopAfterToolCalls` 在工具调用结束后连续输出 8 个空白字符时停止。保留常规换行分隔的并行调用和非空白后缀，由客户端验证完整调用。

`prompt` 可以是纯文本或上面说明的原生 ChatML。三个预算参数均为 1 到 32768 的整数。输入上限是 `inputLimit` 和 `context - 1` 的较小值。生成上限是 `maxTokens` 和剩余上下文的较小值。输入超限时进程发送 `{"error":"context_overflow"}` 并退出。

每个 `delta` 包含完整的 UTF-8 文本，保留换行。最后一行给出实际输入和生成 token 数，`length` 表示是否用尽生成预算。请求中设置 `"includeDecodeTps": true` 时，最后一行还会包含 `decode_tps`。该值直接取自 Vulkan worker，按首个到最后一个生成 token 之间的间隔计算，未计入预填和传输耗时。无法测量时返回 0。示例输出如下。

```json
{"delta":"你好"}
{"delta":"！\n"}
{"input":14,"generated":3,"length":false,"decode_tps":42.125}
```

关闭标准输入后，调度器在当前请求结束时释放两个 worker。中途取消时，宿主需要终止整个进程组并清理专用临时目录。若没有收到结束事件就遇到 EOF，客户端应将本次请求视为失败。
