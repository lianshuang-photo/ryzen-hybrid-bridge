from enum import Enum
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import convert_q4nx
import flm_source
import prepare_9b_xclbins


class FakeQuantType(Enum):
    Q4_1 = "Q4_1"
    Q4_K = "Q4_K"
    Q5_K = "Q5_K"
    Q6_K = "Q6_K"
    Q8_0 = "Q8_0"
    F32 = "F32"


def build_fake_converter_modules(model_cls_name, *, include_output_weight=True):
    gguf_mod = ModuleType("gguf")
    gguf_mod.GGMLQuantizationType = FakeQuantType
    gguf_mod.dequantize = lambda data, qtype: f"deq({data},{qtype})"
    gguf_mod.quantize = lambda rows, qtype: f"q({rows},{qtype})"

    einops_mod = ModuleType("einops")
    einops_mod.rearrange = lambda tensor, pattern, **kw: SimpleNamespace(
        contiguous=lambda: ("rearranged", tensor, pattern, kw)
    )

    torch_mod = ModuleType("torch")
    torch_mod.set_num_threads = lambda n: None

    class FakeTensor:
        def __init__(self, name, tensor_type, shape=(16, 16)):
            self.name = name
            self.tensor_type = tensor_type
            self.shape = shape
            self.data = f"raw:{name}"

        def dequantize(self):
            return f"deq:{self.name}"

    class FakeRefit:
        def __init__(self, value):
            self.value = value
            self.refitted = True

        @staticmethod
        def _fit_groups(groups, nstep=4, rdelta=0.5):
            return (groups, nstep, rdelta)

    q4nx_tensor_mod = ModuleType("q4nx.gguf_tensor")
    q4nx_tensor_mod.GGUFTensor = lambda name, shape, data, qtype: SimpleNamespace(
        name=name, shape=shape, data=data, tensor_type=qtype
    )

    q4nx_mini_mod = ModuleType("q4nx.models.minicpm_v_35b")
    q4nx_mini_mod.RequantToQ4K = FakeRefit

    state = {"created_model": None}

    class FakeConverter:
        def __init__(self):
            self.gguf_tensors = {
                "token_embd.weight": FakeTensor("token_embd.weight", FakeQuantType.Q8_0),
                "blk.0.attn_qkv.weight": FakeTensor("blk.0.attn_qkv.weight", FakeQuantType.Q5_K),
                "blk.0.ssm_alpha.weight": FakeTensor("blk.0.ssm_alpha.weight", FakeQuantType.F32),
            }
            if include_output_weight:
                self.gguf_tensors["output.weight"] = FakeTensor("output.weight", FakeQuantType.Q6_K)
            self.tensor_q4nx_type_map = {
                "blk.0.attn_qkv.weight": FakeQuantType.Q4_1,
                "blk.0.ssm_alpha.weight": FakeQuantType.Q8_0,
            }
            self.forward_name_map = {
                "blk.0.ssm_alpha.weight": "model.layers.0.linear_attn.in_proj_a_proj.weight",
            }
            self.q4nx_tensors = {}
            self.converted_args = None

        def _export_q4nx_tensors(self, path, *args, **kwargs):
            self.exported = (path, dict(self.q4nx_tensors))

        def convert(self, target_dir, mode):
            self.converted_args = (target_dir, mode)
            self._export_q4nx_tensors(Path(target_dir) / "model.q4nx")

    FakeConverter.__name__ = model_cls_name
    FakeConverter.__qualname__ = model_cls_name

    def create_converter(source, extra):
        inst = FakeConverter()
        state["created_model"] = inst
        return inst

    q4nx_mod = ModuleType("q4nx")
    q4nx_mod.create_converter = create_converter

    modules = {
        "gguf": gguf_mod,
        "einops": einops_mod,
        "torch": torch_mod,
        "q4nx": q4nx_mod,
        "q4nx.gguf_tensor": q4nx_tensor_mod,
        "q4nx.models": ModuleType("q4nx.models"),
        "q4nx.models.minicpm_v_35b": q4nx_mini_mod,
    }
    return modules, state


class ConvertQ4nxTests(unittest.TestCase):
    def test_convert_9b_promotes_q4_1_skips_untied_embed_and_strips_missing_vision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            flm_src = root / "flm-src"
            (flm_src / "flm-dev-kit/FLM_Q4NX_Converter").mkdir(parents=True)
            gguf = root / "Qwen3.5-9B-UD-Q4_K_XL.gguf"
            gguf.write_bytes(b"gguf")
            template = root / "template-9b"
            template.mkdir()
            (template / "config.json").write_text(
                json.dumps({"hidden_size": 4096, "vision_model_weight": "vision_weight.q4nx"}, indent=4),
                encoding="utf-8",
                newline="\n",
            )
            (template / "tokenizer.json").write_text("{}", encoding="utf-8", newline="\n")
            (template / "chat_template.jinja").write_text("{{ bos }}", encoding="utf-8", newline="\n")
            (template / "model.q4nx").write_bytes(b"skip-me")
            target = root / "out-9b"

            modules, state = build_fake_converter_modules("Qwen35_9B", include_output_weight=True)
            cwd = os.getcwd()
            try:
                with patch.dict(sys.modules, modules), \
                     patch.object(flm_source, "check", return_value=None), \
                     patch.object(sys, "argv", [
                         "convert_q4nx.py", str(gguf), str(target),
                         "--flm-source", str(flm_src), "--template", str(template), "--link-template",
                     ]), \
                     patch("builtins.print"):
                    convert_q4nx.main()
            finally:
                os.chdir(cwd)

            model = state["created_model"]
            self.assertEqual(model.tensor_q4nx_type_map["blk.0.attn_qkv.weight"], FakeQuantType.Q4_K)
            self.assertTrue(getattr(model.gguf_tensors["blk.0.attn_qkv.weight"], "refitted", False))
            self.assertEqual(model.gguf_tensors["blk.0.ssm_alpha.weight"].tensor_type, FakeQuantType.Q8_0)
            self.assertIn("model.layers.0.linear_attn.in_proj_a_proj.bf16.weight", model.q4nx_tensors)
            self.assertNotIn("model.embed_tokens.weight", model.q4nx_tensors)
            self.assertEqual(model.converted_args, (str(target.resolve()), "language"))
            self.assertFalse((target / "model.q4nx").exists())

            out_cfg = json.loads((target / "config.json").read_text(encoding="utf-8"))
            self.assertNotIn("vision_model_weight", out_cfg)
            self.assertNotIn(b"\r\n", (target / "config.json").read_bytes())
            # Source template config.json must stay untouched (never hard-linked).
            tpl_cfg = json.loads((template / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(tpl_cfg["vision_model_weight"], "vision_weight.q4nx")

    def test_convert_4b_keeps_tied_embed_and_vision_weight_and_rejects_other_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            flm_src = root / "flm-src"
            (flm_src / "flm-dev-kit/FLM_Q4NX_Converter").mkdir(parents=True)
            gguf = root / "Qwen3.5-4B.gguf"
            gguf.write_bytes(b"gguf")
            template = root / "template-4b"
            template.mkdir()
            (template / "config.json").write_text(
                json.dumps({"hidden_size": 2560, "vision_model_weight": "vision_weight.q4nx"}, indent=4),
                encoding="utf-8",
                newline="\n",
            )
            (template / "vision_weight.q4nx").write_bytes(b"vision")
            target = root / "out-4b"

            modules, state = build_fake_converter_modules("Qwen35", include_output_weight=False)
            cwd = os.getcwd()
            try:
                with patch.dict(sys.modules, modules), \
                     patch.object(flm_source, "check", return_value=None), \
                     patch.object(sys, "argv", [
                         "convert_q4nx.py", str(gguf), str(target),
                         "--flm-source", str(flm_src), "--template", str(template),
                     ]), \
                     patch("builtins.print"):
                    convert_q4nx.main()
            finally:
                os.chdir(cwd)

            model = state["created_model"]
            self.assertEqual(model.q4nx_tensors["model.embed_tokens.weight"], "deq:token_embd.weight")
            out_cfg = json.loads((target / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(out_cfg["vision_model_weight"], "vision_weight.q4nx")
            self.assertTrue((target / "vision_weight.q4nx").is_file())

            bad_modules, _ = build_fake_converter_modules("Qwen4", include_output_weight=True)
            try:
                with patch.dict(sys.modules, bad_modules), \
                     patch.object(flm_source, "check", return_value=None), \
                     patch.object(sys, "argv", [
                         "convert_q4nx.py", str(gguf), str(root / "out-bad"),
                         "--flm-source", str(flm_src), "--template", str(template),
                     ]), \
                     self.assertRaises(SystemExit):
                    convert_q4nx.main()
            finally:
                os.chdir(cwd)


class Prepare9bXclbinsTests(unittest.TestCase):
    def test_force_preserves_source_under_case_alias_of_output(self):
        with tempfile.TemporaryDirectory() as directory:
            xclbins = Path(directory)
            dir_9b = xclbins / "Vendor" / "9B"
            dir_9b.mkdir(parents=True)
            if not (xclbins / "vendor").is_dir():
                self.skipTest("requires a case-insensitive filesystem")
            dir_4b = xclbins / "Qwen3.5-4B-NPU2"
            dir_4b.mkdir()
            for folder, names in (
                (dir_9b, prepare_9b_xclbins.REQUIRED_9B_FILES),
                (dir_4b, prepare_9b_xclbins.ACC16_4B_FILES),
            ):
                for name in names:
                    (folder / name).write_bytes(b"original")

            with self.assertRaisesRegex(ValueError, "conflicts with source_9b"):
                prepare_9b_xclbins.prepare_xclbin_folder(
                    xclbins, source_9b="vendor/9B", output_folder="Vendor", force=True,
                )
            for name in prepare_9b_xclbins.REQUIRED_9B_FILES:
                self.assertEqual((dir_9b / name).read_bytes(), b"original")

    def test_prepare_9b_xclbins_links_files_and_falls_back_when_symlink_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            xclbins = Path(directory) / "xclbins"
            dir_9b = xclbins / "Qwen3.5-9B-NPU2"
            dir_4b = xclbins / "Qwen3.5-4B-NPU2"
            dir_9b.mkdir(parents=True)
            dir_4b.mkdir(parents=True)

            for name in prepare_9b_xclbins.REQUIRED_9B_FILES + ("vision_attn.xclbin", "vision_mm.xclbin"):
                (dir_9b / name).write_bytes(f"9b:{name}".encode("utf-8"))
            for name in prepare_9b_xclbins.ACC16_4B_FILES:
                (dir_4b / name).write_bytes(f"4b:{name}".encode("utf-8"))

            out = prepare_9b_xclbins.prepare_xclbin_folder(xclbins)
            self.assertEqual(out, (xclbins / "Qwen3.5-9B-Acc16-NPU2").resolve())
            for name in prepare_9b_xclbins.REQUIRED_9B_FILES + ("vision_attn.xclbin",):
                self.assertEqual((out / name).read_bytes(), f"9b:{name}".encode("utf-8"))
            for name in prepare_9b_xclbins.ACC16_4B_FILES:
                self.assertEqual((out / name).read_bytes(), f"4b:{name}".encode("utf-8"))

            with self.assertRaises(FileExistsError):
                prepare_9b_xclbins.prepare_xclbin_folder(xclbins)

            with patch.object(prepare_9b_xclbins.os, "symlink", side_effect=OSError("no symlink")), \
                 patch.object(sys, "argv", [
                     "prepare_9b_xclbins.py", "--xclbins-dir", str(xclbins), "--force",
                 ]), \
                 patch("builtins.print"):
                prepare_9b_xclbins.main()
            self.assertEqual((out / "mm_acc16.xclbin").read_bytes(), b"4b:mm_acc16.xclbin")

            with self.assertRaises(ValueError):
                prepare_9b_xclbins.prepare_xclbin_folder(xclbins, output_folder="Qwen3.5-9B-NPU2")

            with self.assertRaises(ValueError):
                prepare_9b_xclbins.prepare_xclbin_folder(
                    xclbins, source_9b="./Qwen3.5-9B-NPU2", output_folder="Qwen3.5-9B-NPU2", force=True,
                )
            for name in prepare_9b_xclbins.REQUIRED_9B_FILES:
                self.assertTrue((dir_9b / name).is_file())

            nested_dir = xclbins / "nested" / "Qwen3.5-9B-NPU2"
            nested_dir.mkdir(parents=True)
            for name in prepare_9b_xclbins.REQUIRED_9B_FILES:
                (nested_dir / name).write_bytes(f"nested:{name}".encode("utf-8"))
            with self.assertRaises(ValueError):
                prepare_9b_xclbins.prepare_xclbin_folder(
                    xclbins, source_9b="nested/Qwen3.5-9B-NPU2", output_folder="nested", force=True,
                )
            for name in prepare_9b_xclbins.REQUIRED_9B_FILES:
                self.assertTrue((nested_dir / name).is_file())

            (dir_4b / "mm_acc16.xclbin").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "mm_acc16.xclbin"):
                prepare_9b_xclbins.prepare_xclbin_folder(xclbins, force=True)


if __name__ == "__main__":
    unittest.main()
