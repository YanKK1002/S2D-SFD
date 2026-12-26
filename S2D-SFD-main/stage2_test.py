import argparse
from pathlib import Path

import torch

from core.data_paths import CODE_ROOT, DATA_ROOT, image_files
from core.evaluation import evaluate_real, load_model
from core.metrics import FadeMetrics, NoReferenceMetrics


TEST_IMAGE_DIR = DATA_ROOT / "test" / "RTTS"
WEIGHT_PATH = CODE_ROOT / "stage2_weights" / "g" / "stage2_best.pth"
RESULTS_ROOT = CODE_ROOT / "results" / "stage2"


def main():
    parser = argparse.ArgumentParser(description="Stage 2 original-resolution testing on one image folder")
    parser.add_argument("--weight", type=Path, default=WEIGHT_PATH)
    parser.add_argument("--input-dir", type=Path, default=TEST_IMAGE_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--fade-dir", type=Path, default=CODE_ROOT / "FADE_release")
    parser.add_argument("--matlab", default="matlab")
    parser.add_argument("--full-image", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    paths = image_files(args.input_dir)
    output = args.output / args.input_dir.resolve().name
    device = torch.device(args.device)
    fade = FadeMetrics(args.fade_dir, args.matlab)
    judge = NoReferenceMetrics(device)
    model = load_model(args.weight, device)
    scores = evaluate_real(model, paths, device, judge, output, fade, allow_tiles=not args.full_image)
    lines = [f"Images: {len(paths)}"]
    for name, key in (("FADE", "fade"), ("BRISQUE", "brisque"), ("NIMA", "nima"), ("Entropy", "entropy")):
        lines.append(f"{name}: {scores[key]:.6f}")
    report = "\n".join(lines)
    (output / "metrics.txt").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
