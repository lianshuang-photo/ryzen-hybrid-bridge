"""Exercise Node -> run.py -> two real pipes with stand-in hardware workers."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.name != "posix" or not shutil.which("node"), reason="needs POSIX and Node")
def test_engine(tmp_path):
    flm = tmp_path / "flm"
    flm.write_text("""#!/usr/bin/env python3
import os, time
from pathlib import Path
root = Path(os.environ["FLM_BRIDGE_DIRECTORY"])
(root / "attached").write_text("2")
while not (root / "quit").exists():
    for tokens in root.glob("request-*/request.tokens"):
        tokens.unlink()
        tokens.with_name("meta.json").write_text(
            '{"npu_prefill_tokens":7,"prefill_s":0,"snapshot_s":0,"checkpoint_bytes":1}')
        tokens.with_name("vulkan.bin").touch()
    time.sleep(.01)
(root / "stopped").touch()
""")
    flm.chmod(0o755)
    vulkan = tmp_path / "vulkan"
    vulkan.write_text("""#!/usr/bin/env python3
import os, sys, shlex, time
from pathlib import Path
assert os.environ["RYZEN_BRIDGE_STREAM"] == "1"
print("READY pieces-v1", flush=True)
for line in sys.stdin:
    args = shlex.split(line)
    if args[0] == "tokens":
        prompt = Path(args[1]).read_text()
        assert prompt.startswith("<|im_start|>user\\n")
        assert "assistant\\n<think>" in prompt
        assert int(args[-1]) in (5, 15)
        if int(args[-1]) >= 8:
            Path(args[2]).touch()
            print("TOKENS 8 7", flush=True)
        else:
            print("TOKENS 8 0", flush=True)
    else:
        assert args[0] == "split" and int(args[3]) == 8
        print("FIRST")
        print("PIECE e4")
        print("PIECE b8ad0a", flush=True)
        if "pause" in prompt:
            time.sleep(60)
        print("PIECE 41")
        print('RESULT {"input":8,"generated":3}', flush=True)
""")
    vulkan.chmod(0o755)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "python": sys.executable, "run": str(ROOT / "tools/run.py"), "flm": str(flm),
        "vulkanWorker": str(vulkan), "cpuBackend": str(flm), "vulkanBackend": str(vulkan),
        "models": {"digest": {"npuModel": str(tmp_path), "xclbinFolder": "test"}}
    }))
    subprocess.run(["node", "--input-type=module", "-e", r"""
import assert from 'node:assert/strict'
import { loadModel } from './engine.mjs'
const load = () => loadModel({ modelId: 'test', modelPath: process.env.RYZEN_BRIDGE_CONFIG,
                              sha256: 'digest', contextSize: 16 })
const request = { prompt: [{ role: 'user', content: [{ type: 'text', text: '你好' }] }] }
const engine = await load()
try {
  const result = await engine.model.doGenerate(request)
  assert.equal(result.content[0].text, '中\nA')
  assert.equal(result.usage.inputTokens.total, 8)
  assert.equal(result.usage.outputTokens.total, 3)
  const { stream } = await engine.model.doStream(request)
  const parts = []
  for await (const part of stream) parts.push(part)
  assert.deepEqual(parts.map(p => p.type),
    ['stream-start', 'text-start', 'text-delta', 'text-delta', 'text-end', 'finish'])
  assert.equal(parts[2].delta, '中\n')
  assert.equal(parts.at(-1).finishReason.unified, 'stop')
  await assert.rejects(engine.model.doGenerate({ ...request, providerOptions: {
    ryzen: { maxInputTokens: 5 }
  }}), { code: 'context_overflow' })
} finally { await engine.dispose() }
for (const cancelReader of [true, false]) {
  const instance = await load()
  try {
    const abort = new AbortController()
    const { stream } = await instance.model.doStream({
      prompt: [{ role: 'user', content: 'pause' }], abortSignal: abort.signal
    })
    const reader = stream.getReader()
    await reader.read()
    await reader.read()
    assert.equal((await reader.read()).value.delta, '中\n')
    if (cancelReader) await reader.cancel()
    else {
      abort.abort()
      await assert.rejects(reader.read(), { name: 'AbortError' })
    }
  } finally { await instance.dispose() }
}
"""], cwd=ROOT, env={**os.environ, "RYZEN_BRIDGE_CONFIG": str(config), "TMPDIR": str(tmp_path)},
                   timeout=25, check=True)
    assert not list(tmp_path.glob("ryzen-sdk-*"))
