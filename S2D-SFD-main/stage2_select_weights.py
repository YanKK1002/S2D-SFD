import argparse
import shutil
from pathlib import Path

import torch

from core.data_paths import CODE_ROOT, DATA_ROOT, paired_roots, urhi_images
from core.evaluation import evaluate_paired, evaluate_real, load_model
from core.metrics import NoReferenceMetrics, write_scores


WEIGHT_DIR = CODE_ROOT / "stage2_weights" / "g"


def ranking(row):
    def rounded(name, missing):
        value = row.get(name)
        return round(value if value is not None else missing, 3)

    return (
        -rounded("brisque", 1e18),
        rounded("nima", -1e18),
        rounded("musiq", -1e18),
        rounded("entropy", -1e18),
        round(row["psnr"], 3),
        round(row["ssim"], 3),
    )


def main():
    parser = argparse.ArgumentParser(description="Select stage 2 checkpoints on the fixed URHI validation split")
    parser.add_argument("--weight-dir", type=Path, default=WEIGHT_DIR)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--labeled-root", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    candidates = sorted(path for path in args.weight_dir.glob("stage2_*.pth") if "best" not in path.name)
    if not candidates:
        raise FileNotFoundError(f"No stage2_*.pth candidate checkpoints in {args.weight_dir}")
    validation = urhi_images("val", args.data_root)
    print(f"URHI validation images: {len(validation)}", flush=True)
    roots = paired_roots("test", args.labeled_root or (args.data_root / "labeled"))
    judge = NoReferenceMetrics(device, ("brisque", "nima", "musiq"), allow_missing=True)
    results = []
    for checkpoint in candidates:
        print(f"Scoring {checkpoint.name}", flush=True)
        model = load_model(checkpoint, device)
        real = evaluate_real(model, validation, device, judge)
        paired = evaluate_paired(model, roots, device)["overall"]
        results.append({"checkpoint": checkpoint.name, **real, **paired})
    winner = max(results, key=ranking)
    selected = args.weight_dir / "stage2_best.pth"
    shutil.copy2(args.weight_dir / winner["checkpoint"], selected)
    write_scores(args.weight_dir / "stage2_selection.csv", results)
    print(f"Selected {winner['checkpoint']} -> {selected}")


if __name__ == "__main__":
    main()
