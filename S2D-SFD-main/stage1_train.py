import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from core.networks import WFRDNet
from core.data_paths import CODE_ROOT, DATA_ROOT, paired_roots
from core.supervised_loss import PerceptualAndL2Loss
from core.stage1_data_processing import MixedPairedTrainDataset
from core.train_common import seed_everything, seed_worker

EPOCHS = 300
BATCH_SIZE = 4
LR = 1e-4
LR_MILESTONES = (200, 250)
NUM_WORKERS = 4
SAVE_EVERY = 5
SAVE_DIR = CODE_ROOT / "stage1_weights" / "g"


def train(args):
    seed_everything()
    device = torch.device(args.device)
    dataset = MixedPairedTrainDataset(paired_roots("train", args.data_root / "labeled"), samples_per_dataset=50)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=args.workers, pin_memory=device.type=='cuda', drop_last=True,
        worker_init_fn=seed_worker)
    if not len(loader):
        raise ValueError("Stage 1 training data has no complete batches")
    model = WFRDNet().to(device)
    criterion = PerceptualAndL2Loss().to(device).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9,0.999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=LR_MILESTONES, gamma=0.5)
    args.output.mkdir(parents=True, exist_ok=True)
    model.train()
    for epoch in range(1, args.epochs + 1):
        loss_sum = 0.0
        bar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}")
        for x, y, _, _ in bar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite stage 1 loss in epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += loss.item()
            bar.set_postfix(loss=f"{loss.item():.5f}", lr=optimizer.param_groups[0]["lr"])
        mean_loss = loss_sum / len(loader)
        scheduler.step()
        if epoch % SAVE_EVERY == 0 or epoch == args.epochs:
            torch.save(model.state_dict(), args.output / f"generator_epoch{epoch:03d}_{mean_loss:.4f}.pth")
    torch.save(model.state_dict(), args.output / "stage1_last.pth")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Stage 1 supervised pretraining")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=SAVE_DIR)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(args)
