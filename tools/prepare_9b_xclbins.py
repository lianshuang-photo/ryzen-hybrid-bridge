"""Assemble the Acc16-enabled Qwen3.5-9B xclbin directory for FastFlowLM.

Stock FastFlowLM v1.0.15/v1.0.16 packages omit the dimension-agnostic prefill
kernels and switch files (mm_acc16.xclbin, mm_rtm2_glu.xclbin,
qwen3_5.switches, qwen3_5_acc16.switches) from xclbins/Qwen3.5-9B-NPU2. Without
them, Qwen3.5-9B falls back to ~489 tok/s prefill instead of ~1,182 tok/s.
This helper combines Qwen3.5-9B-NPU2's decode/op kernels with Qwen3.5-4B-NPU2's
Acc16 prefill assets into a standalone xclbin folder for `--xclbin-folder`.
"""
import argparse
import os
from pathlib import Path
import shutil

REQUIRED_9B_FILES = (
    "GateDeltaNet_prefill.xclbin",
    "attn.xclbin",
    "conv.xclbin",
    "layer.xclbin",
    "lm_head.xclbin",
    "mm.xclbin",
)

ACC16_4B_FILES = (
    "mm_acc16.xclbin",
    "mm_rtm2_glu.xclbin",
    "qwen3_5.switches",
    "qwen3_5_acc16.switches",
)


def place_file(src: Path, dst: Path, *, copy_files: bool) -> str:
    """Place a kernel or switch file at dst via symlink, hardlink, or copy."""
    if not copy_files:
        try:
            os.symlink(src, dst)
            return "symlink"
        except OSError:
            pass
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def _paths_overlap(out_dir: Path, protected: Path) -> bool:
    """Return True if out_dir aliases, contains, or is inside protected."""
    out_candidates = {Path(os.path.abspath(out_dir)), out_dir.resolve(strict=False)}
    prot_candidates = {Path(os.path.abspath(protected)), protected.resolve(strict=False)}
    for out_path in out_candidates:
        for prot_path in prot_candidates:
            if out_path == prot_path or out_path.is_relative_to(prot_path) or prot_path.is_relative_to(out_path):
                return True
    # Realpath can preserve the spelling of components on a case-insensitive
    # filesystem. Compare directory identities along each ancestry as well.
    for candidate, other in ((out_dir, protected), (protected, out_dir)):
        for ancestor in (other, *other.parents):
            try:
                if candidate.samefile(ancestor):
                    return True
            except FileNotFoundError:
                continue
    return False


def prepare_xclbin_folder(
    xclbins_dir: Path,
    *,
    source_9b: str = "Qwen3.5-9B-NPU2",
    source_4b: str = "Qwen3.5-4B-NPU2",
    output_folder: str = "Qwen3.5-9B-Acc16-NPU2",
    copy_files: bool = False,
    force: bool = False,
) -> Path:
    """Create <xclbins_dir>/<output_folder> with 9B base + 4B Acc16 prefill assets."""
    if not output_folder or Path(output_folder).name != output_folder or output_folder in (".", ".."):
        raise ValueError(f"output_folder must be a single directory name, got {output_folder!r}")

    root = xclbins_dir.resolve(strict=True)
    raw_9b = root / source_9b
    raw_4b = root / source_4b
    if not raw_9b.is_dir():
        raise FileNotFoundError(f"Missing 9B xclbin directory: {raw_9b}")
    if not raw_4b.is_dir():
        raise FileNotFoundError(f"Missing 4B xclbin directory: {raw_4b}")

    dir_9b = raw_9b.resolve(strict=True)
    dir_4b = raw_4b.resolve(strict=True)
    out_dir = root / output_folder
    if root.is_relative_to(out_dir.resolve(strict=False)) or root == out_dir:
        raise ValueError(f"output_folder {output_folder!r} conflicts with xclbins_dir path {root}")
    for label, protected in (("source_9b", raw_9b), ("source_9b", dir_9b),
                             ("source_4b", raw_4b), ("source_4b", dir_4b)):
        if _paths_overlap(out_dir, protected):
            raise ValueError(f"output_folder {output_folder!r} conflicts with {label} path {protected}")

    missing_9b = [name for name in REQUIRED_9B_FILES if not (dir_9b / name).is_file()]
    if missing_9b:
        raise FileNotFoundError(f"Missing required files in {dir_9b}: {', '.join(missing_9b)}")

    missing_4b = [name for name in ACC16_4B_FILES if not (dir_4b / name).is_file()]
    if missing_4b:
        raise FileNotFoundError(f"Missing Acc16 prefill files in {dir_4b}: {', '.join(missing_4b)}")

    if out_dir.exists() or out_dir.is_symlink():
        if not force:
            raise FileExistsError(f"Target xclbin folder already exists: {out_dir} (pass --force to replace)")
        if out_dir.is_symlink() or out_dir.is_file():
            out_dir.unlink()
        else:
            shutil.rmtree(out_dir)

    out_dir.mkdir(parents=True, exist_ok=False)
    acc16_set = set(ACC16_4B_FILES)
    for src in sorted(dir_9b.iterdir()):
        if not src.is_file() or src.name in acc16_set:
            continue
        place_file(src, out_dir / src.name, copy_files=copy_files)

    for name in ACC16_4B_FILES:
        place_file(dir_4b / name, out_dir / name, copy_files=copy_files)

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--flm-root", type=Path, help="FastFlowLM root containing xclbins/.")
    group.add_argument("--xclbins-dir", type=Path, help="Direct path to the xclbins directory.")
    parser.add_argument("--source-9b", default="Qwen3.5-9B-NPU2")
    parser.add_argument("--source-4b", default="Qwen3.5-4B-NPU2")
    parser.add_argument("--output-folder", default="Qwen3.5-9B-Acc16-NPU2")
    parser.add_argument("--copy", action="store_true", help="Copy files instead of symlinking/hardlinking.")
    parser.add_argument("--force", action="store_true", help="Replace existing output folder.")
    args = parser.parse_args()

    xclbins_dir = (args.flm_root / "xclbins") if args.flm_root else args.xclbins_dir
    out_dir = prepare_xclbin_folder(
        xclbins_dir,
        source_9b=args.source_9b,
        source_4b=args.source_4b,
        output_folder=args.output_folder,
        copy_files=args.copy,
        force=args.force,
    )
    print(f"Prepared {out_dir}")
    print(f"Pass to tools/run.py with: --xclbin-folder {out_dir.name}")


if __name__ == "__main__":
    main()
