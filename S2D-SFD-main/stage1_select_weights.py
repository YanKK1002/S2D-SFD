import argparse
import shutil
from pathlib import Path

import torch

from core.data_paths import CODE_ROOT, DATA_ROOT, paired_roots
from core.evaluation import evaluate_paired, load_model
from core.metrics import write_scores


WEIGHT_DIR = CODE_ROOT / "stage1_weights" / "g"


def main():
    parser = argparse.ArgumentParser(description="Select the stage 1 checkpoint by paired PSNR and SSIM")
    parser.add_argument("--weight-dir", type=Path, default=WEIGHT_DIR)
    parser.add_argument("--labeled-root", type=Path, default=DATA_ROOT / "labeled")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    candidates = sorted(args.weight_dir.glob("generator_*.pth"))
    if not candidates:
        raise FileNotFoundError(f"No generator_*.pth checkpoints in {args.weight_dir}")
    device = torch.device(args.device)
    roots = paired_roots("test", args.labeled_root)
    results = []
    for checkpoint in candidates:
        print(f"Scoring {checkpoint.name}", flush=True)
        scores = evaluate_paired(load_model(checkpoint, device), roots, device)["overall"]
        results.append({"checkpoint": checkpoint.name, **scores})
    winner = results[0]
    for row in results[1:]:
        psnr_difference = row["psnr"] - winner["psnr"]
        if row["psnr"] > winner["psnr"] or (
            abs(psnr_difference) < 1e-8 and row["ssim"] > winner["ssim"]
        ):
            winner = row
    selected = args.weight_dir / "stage1_best.pth"
    shutil.copy2(args.weight_dir / winner["checkpoint"], selected)
    write_scores(args.weight_dir / "stage1_selection.csv", results)
    print(f"Selected {winner['checkpoint']} -> {selected}")


if __name__ == "__main__":
    main()
