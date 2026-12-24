// Single-file AI SDK v3 engine. Native paths come exclusively from local configuration.
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createInterface } from 'node:readline'

function chatml(prompt) {
  const turns = prompt.map(({ role, content }) => {
    if (!['system', 'user', 'assistant'].includes(role)) throw new Error('Text chat only')
    const text = typeof content === 'string' ? content : content.map(part => {
      if (part.type !== 'text') throw new Error('Text chat only')
      return part.text
    }).join('')
    if (/<\|im_(start|end)\|>/.test(text)) throw new Error('Unexpected ChatML delimiter')
    return `<|im_start|>${role}\n${text}<|im_end|>\n`
  })
  return turns.join('') + '<|im_start|>assistant\n<think>\n\n</think>\n\n'
}

export async function loadModel({ modelId, modelPath, sha256, contextSize, signal }) {
  if (process.platform === 'win32') throw new Error('Process group cancellation requires POSIX')
  const config = JSON.parse(await readFile(process.env.RYZEN_BRIDGE_CONFIG, 'utf8'))
  const model = config.models[sha256]
  if (!model || !Number.isInteger(contextSize) || contextSize < 1 || contextSize > 32768) throw new Error('Missing matching NPU weights or unsupported context')
  signal?.throwIfAborted()
  const root = await mkdtemp(join(tmpdir(), 'ryzen-sdk-'))
  const args = [config.run, '--stdio', '--mode', 'split', '--gguf', modelPath,
    '--flm', config.flm, '--vulkan-worker', config.vulkanWorker,
    '--cpu-backend', config.cpuBackend, '--vulkan-backend', config.vulkanBackend,
    '--npu-model', model.npuModel, '--xclbin-folder', model.xclbinFolder,
    '--work-root', root, '--log-dir', join(root, 'logs')]
  if (config.flmWorker) args.push('--flm-worker', config.flmWorker)
  if (![config.python, ...args].every(value => typeof value === 'string' && value.length)) {
    await rm(root, { recursive: true, force: true })
    throw new Error('Invalid Ryzen bridge configuration')
  }
  const child = spawn(config.python, args, { detached: true, stdio: ['pipe', 'pipe', 'inherit'] })
  const closed = new Promise(resolve => child.once('close', resolve))
  const lines = createInterface({ input: child.stdout })[Symbol.asyncIterator]()
  let stopping
  let killed = false
  function stop() {
    if (!killed && child.pid && child.exitCode === null && child.signalCode === null) {
      killed = true
      try { process.kill(-child.pid, 'SIGKILL') } catch (error) {
        if (error.code !== 'ESRCH') throw error
      }
    }
  }
  async function dispose() {
    if (!stopping) {
      child.stdin.end()
      const timer = setTimeout(stop, 6000)
      stopping = closed.then(() => {
        clearTimeout(timer)
        return rm(root, { recursive: true, force: true })
      })
    }
    await stopping
  }
  child.stdin.on('error', stop)
  async function next() {
    const line = await lines.next()
    if (line.done) throw new Error('Ryzen bridge exited')
    const event = JSON.parse(line.value)
    if (event.error) throw Object.assign(new Error(event.error), { code: event.error })
    return event
  }
  signal?.addEventListener('abort', stop, { once: true })
  try {
    await once(child, 'spawn')
    signal?.throwIfAborted()
    if (!(await next()).ready) throw new Error('Bridge failed to load')
  } catch (error) {
    stop()
    await dispose()
    signal?.throwIfAborted()
    throw error
  } finally {
    signal?.removeEventListener('abort', stop)
  }

  let busy = false
  async function generate(options, emit) {
    if (busy || stopping) throw new Error('Ryzen bridge unavailable')
    if (options.tools?.length) throw new Error('Text chat only')
    const prompt = chatml(options.prompt)
    const { abortSignal } = options
    abortSignal?.throwIfAborted()
    busy = true
    abortSignal?.addEventListener('abort', stop, { once: true })
    try {
      child.stdin.write(JSON.stringify({ prompt, context: contextSize,
        inputLimit: Math.min(options.providerOptions?.ryzen?.maxInputTokens ?? contextSize, contextSize),
        maxTokens: Math.min(options.maxOutputTokens ?? contextSize, contextSize) }) + '\n')
      for (;;) {
        const event = await next()
        abortSignal?.throwIfAborted()
        if (typeof event.delta === 'string') {
          emit(event.delta)
          continue
        }
        if (!Number.isInteger(event.input) || !Number.isInteger(event.generated)) throw new Error('Invalid result')
        return {
          finishReason: { unified: event.length ? 'length' : 'stop', raw: undefined },
          usage: {
            inputTokens: { total: event.input, noCache: undefined, cacheRead: undefined, cacheWrite: undefined },
            outputTokens: { total: event.generated, text: event.generated, reasoning: undefined }
          }
        }
      }
    } catch (error) {
      stop()
      await dispose()
      abortSignal?.throwIfAborted()
      throw error
    } finally {
      abortSignal?.removeEventListener('abort', stop)
      busy = false
    }
  }
  return {
    dispose,
    model: {
      specificationVersion: 'v3', provider: 'ryzen', modelId, supportedUrls: {},
      async doGenerate(options) {
        let text = ''
        const result = await generate(options, delta => { text += delta })
        return { ...result, content: [{ type: 'text', text }], warnings: [] }
      },
      async doStream(options) {
        return { stream: new ReadableStream({
          async start(controller) {
            controller.enqueue({ type: 'stream-start', warnings: [] })
            controller.enqueue({ type: 'text-start', id: '0' })
            const result = await generate(options, delta => controller.enqueue({ type: 'text-delta', id: '0', delta }))
            controller.enqueue({ type: 'text-end', id: '0' })
            controller.enqueue({ type: 'finish', ...result })
            controller.close()
          },
          cancel() { stop(); return dispose() }
        }) }
      }
    }
  }
}
