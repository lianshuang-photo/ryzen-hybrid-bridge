# Cherry Studio 接入说明

## 本地 AI SDK 引擎

Linux x64 主机可以从 Node.js 22 及以上版本加载 [engine.mjs](../engine.mjs)。它启动常驻的 Python 调度进程，通过标准输入输出传递请求和增量结果。客户端无需配置 HTTP 服务。FastFlowLM 启动器仍会在回环地址运行。

先按照 [构建说明](../README.md) 重新编译支持 `READY pieces-v1` 的 Vulkan worker，并准备 FastFlowLM、QVAC、Python 环境和匹配的 NPU 权重。单独下载 JS 文件无法提供这些依赖。当前支持纯文本 ChatML、贪心解码、单个串行请求和最多 32768 个上下文 token。采样参数不生效。可参考 [Qwen3.5-4B 和 9B 的状态布局与内核要求](models-and-moe.md)。其他 GGUF 需要单独验证转换和状态布局。

将环境变量 `RYZEN_BRIDGE_CONFIG` 指向可信的本机 JSON 文件。用 GGUF 的 SHA-256 小写十六进制摘要替换占位符，每个摘要对应由同一文件转换的 NPU 权重。宿主负责校验 GGUF 文件。使用内嵌 worker 时省略 `flmWorker`。

```json
{
  "python": "/opt/bridge/.venv/bin/python",
  "run": "/opt/bridge/tools/run.py",
  "flm": "/opt/flm/flm",
  "flmWorker": "/opt/bridge/build/flm-worker.so",
  "vulkanWorker": "/opt/bridge/build/vulkan-worker",
  "cpuBackend": "/opt/fabric/libqvac-ggml-cpu-zen4.so",
  "vulkanBackend": "/opt/fabric/libqvac-ggml-vulkan.so",
  "models": {
    "<sha256>": {
      "npuModel": "/opt/models/qwen-4b-q4nx",
      "xclbinFolder": "Qwen3.5-4B-NPU2"
    }
  }
}
```

```js
import { loadModel } from './engine.mjs'

const { model, dispose } = await loadModel({
  modelId: 'qwen3.5-4b', modelPath: '/opt/models/qwen.gguf',
  sha256: '<sha256>', contextSize: 4096
})
try {
  const { stream } = await model.doStream({
    prompt: [{ role: 'user', content: [{ type: 'text', text: '你好' }] }],
    maxOutputTokens: 128
  })
  for await (const part of stream) {
    if (part.type === 'text-delta') process.stdout.write(part.delta)
  }
} finally {
  await dispose()
}
```

`model` 提供 AI SDK `LanguageModelV3` 的 `doGenerate` 和 `doStream`。可通过 `providerOptions.ryzen.maxInputTokens` 缩小输入预算。输入超限会返回 `context_overflow`。加载期间可传 `signal`，生成期间可传 `abortSignal` 或取消流。取消会终止整个进程组，调用方应在异常后释放实例并重新加载。Windows 进程树管理尚未实现。

## 早期 HTTP 方案

两台机器的桥接验收完成后，先给独立进程提供 OpenAI 兼容 API。Cherry Studio 通过现有自定义服务商接入，模型列表使用 `GET /v1/models`，聊天使用 `POST /v1/chat/completions`。流式响应从真实的第一枚生成 token 开始发送内容。进程管理、NPU/GPU 状态传输和量化包都留在本项目。第一版验收使用本机服务和单请求。 [Cherry Studio 自定义 AI 服务商](https://cherryai.com/docs/en/pre-basic/providers/zi-ding-yi-fu-wu-shang/)

已核对的 Cherry Studio PR 截至 2026-12-11 仍处于开放状态。

- #23997 接收 `return_progress` 对应的 `prompt_progress` SSE 事件，在首 token 前显示预填进度。基础聊天通过后，可以把 NPU 已处理 token 数映射到这套协议。后端仍需单独考虑状态导入阶段的耗时。 [预填进度 PR](https://github.com/CherryHQ/cherry-studio/pull/23997)
- #23091 给本地推理服务 llamay 增加 OpenAI 和 Anthropic 兼容的服务商预设。用户先用自定义服务商验证协议，接入稳定后可参考此 PR 减少手动配置。 [本地服务商预设 PR](https://github.com/CherryHQ/cherry-studio/pull/23091)

在公开的 Cherry Studio PR 中以 FastFlowLM 和 Lemonade 为关键词检索，未找到导出 FastFlowLM 状态并交给 Vulkan 的实现。Lemonade 已有 FLM 和 llama.cpp 后端，适合后续比较部署体验。 [Lemonade 后端文档](https://github.com/lemonade-sdk/lemonade/blob/main/docs/dev/backends-reference.md)
