import os
import math
import argparse
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# --- Imports from the project structure ---
from src.models.dncnn import DnCNN
from src.data.noisy_mnist import NoisyMNIST

# Train DnCNN on noisy MNIST with MSE + Adam.
# Requirements: MNIST 28x28 [0,1], Gaussian noise sigma=0.1, clip [0,1], MSELoss, Adam(lr=1e-3)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--sigma", type=float, default=0.1, help="standard deviation of Gaussian noise")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt", type=str, default="checkpoints/dncnn_mnist.pt")
    return p.parse_args()

def main():
    args = parse_args()

    # --- Reproducibility ---
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # --- Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- DataLoaders ---
    train_ds = NoisyMNIST(train=True, sigma=args.sigma)
    test_ds  = NoisyMNIST(train=False, sigma=args.sigma)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=torch.cuda.is_available()  # essayer avec plus de coeurs
    )
    test_loader  = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available()
    )

    # --- DnCNN Model (already defined in the context) ---
    model = DnCNN(skip_connection=True).to(device)

    # --- Loss & Optimizer ---
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # --- Training loop ---
    def run_epoch(loader, training: bool = True):
        if training:
            model.train()
        else:
            model.eval()

        running_loss = 0.0
        n = 0

        with torch.set_grad_enabled(training):
            for x_noisy, x_clean in loader:
                x_noisy = x_noisy.to(device, non_blocking=True)
                x_clean = x_clean.to(device, non_blocking=True)

                # Model output
                y_pred = model(x_noisy)

                # Target
                target = x_clean

                loss = criterion(y_pred, target)

                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()

                bs = x_noisy.size(0)
                running_loss += loss.item() * bs
                n += bs

        return running_loss / max(1, n)

    os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(train_loader, training=True)
        val_loss   = run_epoch(test_loader,  training=False)
        print(f"[Epoch {epoch:02d}/{args.epochs}] Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f}")

        # Save best
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), args.ckpt)

    print(f"Training finished. Best Val MSE: {best_val:.6f}")
    print(f"Saved checkpoint to: {args.ckpt}")

if __name__ == "__main__":
    main()
