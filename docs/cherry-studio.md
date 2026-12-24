# Cherry Studio 接入说明

两台机器的桥接验收完成后，先给独立进程提供 OpenAI 兼容 API。Cherry Studio 通过现有自定义服务商接入，模型列表使用 `GET /v1/models`，聊天使用 `POST /v1/chat/completions`。流式响应从真实的第一枚生成 token 开始发送内容。进程管理、NPU/GPU 状态传输和量化包都留在本项目。第一版验收使用本机服务和单请求。 [Cherry Studio 自定义 AI 服务商](https://cherryai.com/docs/en/pre-basic/providers/zi-ding-yi-fu-wu-shang/)

已核对的 Cherry Studio PR 截至 2026-12-11 仍处于开放状态。

- #23997 接收 `return_progress` 对应的 `prompt_progress` SSE 事件，在首 token 前显示预填进度。基础聊天通过后，可以把 NPU 已处理 token 数映射到这套协议。后端仍需单独考虑状态导入阶段的耗时。 [预填进度 PR](https://github.com/CherryHQ/cherry-studio/pull/23997)
- #23091 给本地推理服务 llamay 增加 OpenAI 和 Anthropic 兼容的服务商预设。用户先用自定义服务商验证协议，接入稳定后可参考此 PR 减少手动配置。 [本地服务商预设 PR](https://github.com/CherryHQ/cherry-studio/pull/23091)

在公开的 Cherry Studio PR 中以 FastFlowLM 和 Lemonade 为关键词检索，未找到导出 FastFlowLM 状态并交给 Vulkan 的实现。Lemonade 已有 FLM 和 llama.cpp 后端，适合后续比较部署体验。 [Lemonade 后端文档](https://github.com/lemonade-sdk/lemonade/blob/main/docs/dev/backends-reference.md)
