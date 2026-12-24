"""Exercise run.py over real pipes with stand-in hardware workers."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.name != "posix", reason="stand-in workers use executable scripts")
@pytest.mark.parametrize("overflow", [False, True])
@pytest.mark.parametrize("mode", ["split", "gpu"])
def test_stdio(tmp_path, overflow, mode):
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
print("READY pieces-v2", flush=True)
for line in sys.stdin:
    args = shlex.split(line)
    if args[0] == "tokens":
        prompt = Path(args[1]).read_text()
        assert prompt.startswith("<|im_start|>user\\n")
        assert "assistant\\n<think>" in prompt
        assert int(args[-1]) in (5, 15)
        gpu = Path("gpu-only").exists()
        if gpu:
            assert int(args[4]) >= 16
        if not gpu and int(args[-1]) >= 8:
            Path(args[2]).touch()
            print("TOKENS 8 7", flush=True)
        else:
            print("TOKENS 8 0", flush=True)
    else:
        assert args[0] == ("gpu" if gpu else "split") and int(args[3]) == 8
        if Path("resume-sampling").exists():
            assert args[4:] == ["0", "0.7", "20", "0.9", "1.05", "0.2", "0.5", "0.05", "42", "4", "1", "1", "1", "e4b8ad0a"]
        else:
            assert len(args) == 4
        print("FIRST")
        print("PIECE e4")
        print("PIECE b8ad0a", flush=True)
        for _ in range(500):
            if Path("resume").exists():
                break
            time.sleep(.01)
        else:
            raise RuntimeError("client received no incremental output")
        print("PIECE 41")
        print('RESULT {"input":8,"generated":3,"decode_tps":42.125}', flush=True)
""")
    vulkan.chmod(0o755)
    command = [
        sys.executable, ROOT / "tools/run.py", "--stdio", "--mode", mode,
        "--vulkan-worker", vulkan, "--cpu-backend", flm,
        "--vulkan-backend", vulkan, "--gguf", flm,
        "--work-root", tmp_path, "--log-dir", tmp_path / "logs", "--timeout", "8",
    ]
    if mode == "split":
        command.extend(["--flm", flm, "--npu-model", tmp_path])
    else:
        (tmp_path / "gpu-only").touch()
    request = {
        "prompt": "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "context": 16, "inputLimit": 15, "maxTokens": 16,
    }
    with subprocess.Popen(command, cwd=tmp_path, text=True, encoding="utf-8",
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        assert json.loads(process.stdout.readline()) == {"ready": True}
        for include in (True, False):
            if include:
                (tmp_path / "resume-sampling").touch()
                request["sampling"] = dict(temperature=0.7, topK=20, topP=0.9, repeatPenalty=1.05,
                                           frequencyPenalty=0.2, presencePenalty=0.5, minP=0.05, seed=42)
                request.update(thinkingBudget=4, detectLoops=True, stopAfterToolCalls=True, stopSequences=["中\n"])
                request["includeDecodeTps"] = True
            else:
                (tmp_path / "resume-sampling").unlink()
                for key in ("sampling", "thinkingBudget", "detectLoops", "stopAfterToolCalls", "stopSequences"):
                    request.pop(key)
                request.pop("includeDecodeTps")
            print(json.dumps(request, ensure_ascii=False), file=process.stdin, flush=True)
            assert json.loads(process.stdout.readline()) == {"delta": "中\n"}
            # The fake GPU cannot finish until the first complete Unicode chunk arrives.
            (tmp_path / "resume").touch()
            assert json.loads(process.stdout.readline()) == {"delta": "A"}
            expected = {"input": 8, "generated": 3, "length": False}
            if include:
                expected["decode_tps"] = 42.125
            assert json.loads(process.stdout.readline()) == expected
            (tmp_path / "resume").unlink()
        if overflow:
            print(json.dumps({**request, "inputLimit": 5}), file=process.stdin, flush=True)
            assert json.loads(process.stdout.readline()) == {"error": "context_overflow"}
        process.stdin.close()
        assert process.wait(timeout=12) == 0
        assert not process.stdout.read()
    assert not list(tmp_path.glob("ryzen-bridge-*"))


@pytest.mark.parametrize("options", [{"topK": 1.5}, {"temperature": True}, {"topP": float("nan")},
                                     {"repeatPenalty": 0}, {"frequencyPenalty": 3}, {"presencePenalty": -3}])
def test_invalid_sampling(options):
    from run import sampling_args

    with pytest.raises(ValueError):
        sampling_args(options)


@pytest.mark.parametrize("options", [
    {"sampling": {"minP": 1.1}}, {"sampling": {"seed": -1}}, {"stopSequences": [""]},
    {"detectLoops": 1}, {"thinkingBudget": -1}, {"stopAfterToolCalls": "false"},
])
def test_invalid_limits(options):
    from run import generation_args

    with pytest.raises(ValueError):
        generation_args(options)
