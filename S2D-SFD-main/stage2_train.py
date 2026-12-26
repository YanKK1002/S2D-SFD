import argparse
import csv
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from core.networks import WFRDNet
from core.data_paths import CODE_ROOT, DATA_ROOT, paired_roots, urhi_images
from core.supervised_loss import PerceptualAndL2Loss
from core.stage1_data_processing import MixedPairedTrainDataset
from core.stage2_data_processing import RealHazyDataset
from core.teacher_network import CorunTeacher
from core.output_discriminator import TeacherOutputDiscriminator
from core.spatial_distillation import discriminator_hinge_loss, spatial_consistency_loss
from core.spectral_distillation import MultiScaleLocalSpectralDistillation
from core.train_common import seed_everything, seed_worker, infinite_batches, load_student

STAGE1_WEIGHT = CODE_ROOT / "stage1_weights" / "g" / "stage1_best.pth"
CORUN_WEIGHT = CODE_ROOT / "pretrained_weights" / "CORUN.pth"
EPOCHS = 160
BATCH_SIZE_PAIRED = 1
BATCH_SIZE_REAL = 1
LR = 1e-5
D_LR = 1e-5
NUM_WORKERS = 4
SAVE_EVERY = 5
LAMBDA_SUP, LAMBDA_SD, LAMBDA_FD = 0.30, 0.60, 0.10
SAVE_ROOT = CODE_ROOT / "stage2_weights"


def train(args):
    seed_everything()
    device = torch.device(args.device)
    paired = MixedPairedTrainDataset(paired_roots("train", args.data_root / "labeled"), samples_per_dataset=50)
    real = RealHazyDataset(urhi_images("train", args.data_root))
    print(f"URHI training images: {len(real)}", flush=True)

    def loader(ds, batch_size):
        return DataLoader(ds, batch_size=batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=device.type=='cuda',
            drop_last=True, worker_init_fn=seed_worker)

    paired_loader = loader(paired, BATCH_SIZE_PAIRED)
    if not len(paired_loader):
        raise ValueError("Stage 2 paired training data has no complete batches")
    real_iter = infinite_batches(loader(real, BATCH_SIZE_REAL))
    student = WFRDNet().to(device)
    load_student(student, args.stage1_weight, device)
    teacher = CorunTeacher(args.corun_weight, device).eval()
    discriminator = TeacherOutputDiscriminator().to(device)
    supervised = PerceptualAndL2Loss().to(device).eval()
    spectral = MultiScaleLocalSpectralDistillation(
        patch_sizes=(32,64,128), num_projections=64, log_epsilon=1e-6,
        projection_seed=20261102, chunk_size=4, memory_efficient=True).to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=LR, betas=(0.9,0.999), eps=1e-8)
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=D_LR, betas=(0.9,0.999), eps=1e-8)
    (args.output / "g").mkdir(parents=True, exist_ok=True)
    (args.output / "d").mkdir(parents=True, exist_ok=True)
    torch.save(spectral.state_dict(), args.output / "spectral_state.pth")
    student.train()
    with (args.output / "training_log.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        loss_names = ("total", "sup", "sd", "pix", "fm", "adv", "fd", "d")
        writer.writerow(["epoch", *loss_names])
        for epoch in range(1, args.epochs + 1):
            sums = dict.fromkeys(loss_names, 0.0)
            bar = tqdm(paired_loader, desc=f"Epoch {epoch}/{args.epochs}")
            for xp, yp, _, _ in bar:
                xu, teacher_input, _ = next(real_iter)
                xp, yp, xu = xp.to(device), yp.to(device), xu.to(device)
                with torch.no_grad():
                    target = teacher(teacher_input.to(device))
                optimizer.zero_grad(set_to_none=True)
                prediction = (student(xu) + 1.0) / 2.0

                discriminator.train().requires_grad_(True)
                optimizer_d.zero_grad(set_to_none=True)
                ld = discriminator_hinge_loss(discriminator, prediction, target)
                if not torch.isfinite(ld):
                    raise RuntimeError(f"Nonfinite discriminator loss in epoch {epoch}")
                ld.backward()
                torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 5.0)
                optimizer_d.step()
                optimizer_d.zero_grad(set_to_none=True)

                sup = supervised(student(xp), yp)
                if not torch.isfinite(sup):
                    raise RuntimeError(f"Nonfinite supervised loss in epoch {epoch}")
                (LAMBDA_SUP * sup).backward()

                discriminator.eval().requires_grad_(False)
                spatial_loss, spatial_terms = spatial_consistency_loss(discriminator, prediction, target)
                frequency_loss = spectral(prediction, target)
                unsupervised = LAMBDA_SD * spatial_loss + LAMBDA_FD * frequency_loss
                if not torch.isfinite(unsupervised):
                    raise RuntimeError(f"Nonfinite distillation loss in epoch {epoch}")
                unsupervised.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
                optimizer.step()
                total = LAMBDA_SUP * sup.detach() + unsupervised.detach()
                losses = {"total": total, "sup": sup, "sd": spatial_loss, **spatial_terms,
                          "fd": frequency_loss, "d": ld}
                for name, value in losses.items():
                    sums[name] += value.item()
                bar.set_postfix(total=f"{total.item():.5f}", fd=f"{frequency_loss.item():.5f}")
            averages = {name: value / len(paired_loader) for name, value in sums.items()}
            writer.writerow([epoch, *(averages[name] for name in loss_names)])
            file.flush()
            if epoch % SAVE_EVERY == 0 or epoch == args.epochs:
                name = f"stage2_epoch{epoch:03d}_{averages['total']:.4f}.pth"
                torch.save(student.state_dict(), args.output / "g" / name)
                torch.save(discriminator.state_dict(), args.output / "d" / f"d_epoch{epoch:03d}.pth")
    torch.save(student.state_dict(), args.output / "g" / "stage2_last.pth")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Stage 2 spatial and frequency distillation")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--stage1-weight", type=Path, default=STAGE1_WEIGHT)
    parser.add_argument("--corun-weight", type=Path, default=CORUN_WEIGHT)
    parser.add_argument("--output", type=Path, default=SAVE_ROOT)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(args)
