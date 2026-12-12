"""Convert a Qwen3.5-4B or Qwen3.5-9B GGUF using FastFlowLM's dev kit."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import flm_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--flm-source", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True,
                        help="Existing Qwen3.5-4B-NPU2 or Qwen3.5-9B-NPU2 model package (or metadata template).")
    parser.add_argument("--link-template", action="store_true",
                        help="Hard-link the template's assets instead of copying them. Saves the "
                             "space, but the two packages then share inodes, so anything that "
                             "rewrites a file in the converted package rewrites the official "
                             "template too.")
    flm_source.add_argument(parser)
    args = parser.parse_args()
    flm_source.check(args.flm_source, args.allow_flm_revision_mismatch)
    source = args.source.resolve(strict=True)
    target = args.target.resolve()
    template = args.template.resolve(strict=True)
    converter_dir = args.flm_source.resolve(strict=True) / "flm-dev-kit/FLM_Q4NX_Converter"
    if target == template:
        parser.error("The converted package and template must be separate directories")
    sys.path.insert(0, str(converter_dir))
    os.chdir(converter_dir)

    from gguf import GGMLQuantizationType, dequantize, quantize
    from q4nx.gguf_tensor import GGUFTensor
    from einops import rearrange
    import torch
    from q4nx import create_converter
    from q4nx.models.minicpm_v_35b import RequantToQ4K

    torch.set_num_threads(os.cpu_count() or 1)
    model = create_converter(str(source), "")
    if model.__class__.__name__ not in ("Qwen35", "Qwen35_9B"):
        parser.error("The bridge supports Qwen3.5-4B and Qwen3.5-9B only")
    if model.__class__.__name__ == "Qwen35_9B":
        # Match FLM's official Qwen3.5-9B flm_q4k_high_precision recipe: Q4_1
        # weights are promoted to Q4_K so projections stay on the Q4_K NPU kernels.
        for tensor_name, expected_type in list(model.tensor_q4nx_type_map.items()):
            if expected_type == GGMLQuantizationType.Q4_1:
                model.tensor_q4nx_type_map[tensor_name] = GGMLQuantizationType.Q4_K
    target.mkdir(parents=True, exist_ok=False)
    for path in template.iterdir():
        if path.name == "model.q4nx" or not path.is_file():
            continue
        destination = target / path.name
        # Copy by default. The template is the official NPU2 package and is
        # awkward to replace; a shared inode means a later in-place edit of the
        # converted package silently rewrites it. Never hard-link config.json
        # either, as text-only conversions may prune vision_model_weight.
        if args.link_template and not path.name.startswith("tokenizer") and path.name != "config.json":
            try:
                os.link(path, destination)
                continue
            except OSError:
                pass
        shutil.copyfile(path, destination)

    config_path = target / "config.json"
    if config_path.is_file():
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
        vision_weight = config_data.get("vision_model_weight")
        if isinstance(vision_weight, str) and not (target / vision_weight).is_file():
            config_data.pop("vision_model_weight", None)
            config_path.write_text(
                json.dumps(config_data, indent=4, ensure_ascii=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )

    # The native 4B xclbin uses flm_q4k for the large projections. Reuse
    # AMD's converter for this datatype when the source is a mixed GGUF.
    class Refit(RequantToQ4K):
        @staticmethod
        def _fit_groups(groups):
            return RequantToQ4K._fit_groups(groups, nstep=4, rdelta=0.5)

    extra = {}
    for name, value in model.gguf_tensors.items():
        expected = model.tensor_q4nx_type_map.get(name)
        if name == "token_embd.weight":
            # 4B ties embed_tokens and lm_head (no output.weight); 9B exports
            # untied model.embed_tokens.weight natively alongside output.weight.
            if "output.weight" not in model.gguf_tensors:
                print(f"{name}: {value.tensor_type.name}", flush=True)
                extra["model.embed_tokens.weight"] = value.dequantize()
            continue
        if name.endswith((".ssm_alpha.weight", ".ssm_beta.weight")):
            packed_name = model.forward_name_map[name]
            cpu_name = packed_name.replace("_proj.weight", "_proj.bf16.weight")
            extra[cpu_name] = rearrange(value.dequantize(), "(q g) c -> (g q) c", q=2).contiguous()
            if value.tensor_type != GGMLQuantizationType.Q8_0:
                rows = dequantize(value.data, value.tensor_type)
                data = quantize(rows, GGMLQuantizationType.Q8_0)
                model.gguf_tensors[name] = GGUFTensor(name, value.shape, data, GGMLQuantizationType.Q8_0)
        if expected == GGMLQuantizationType.Q4_K and value.tensor_type != expected:
            print(f"Refit {name}: {value.tensor_type.name} -> Q4_K", flush=True)
            model.gguf_tensors[name] = Refit(value)

    export = model._export_q4nx_tensors

    def export_with_cpu_weights(path, *args, **kwargs):
        model.q4nx_tensors.update(extra)
        export(path, *args, **kwargs)

    model._export_q4nx_tensors = export_with_cpu_weights
    model.convert(str(target), "language")



if __name__ == "__main__":
    main()
