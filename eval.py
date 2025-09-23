import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# --- Imports from the project structure ---
from src.models.dncnn import DnCNN
from src.data.noisy_mnist import NoisyMNIST

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--sigma", type=float, default=0.1, help="standard deviation of Gaussian noise")
    p.add_argument("--ckpt", type=str, default="checkpoints/dncnn_mnist.pt")
    return p.parse_args()

def evaluate_metrics(model, loader, device):
    model.eval()
    mse_total, psnr_total, n_images = 0.0, 0.0, 0

    with torch.no_grad():
        for x_noisy, x_clean in loader:
            x_noisy = x_noisy.to(device)
            x_clean = x_clean.to(device)

            y_pred = model(x_noisy)
            x_denoised = y_pred

            # Compute per-image MSE
            batch_mse = torch.mean((x_denoised - x_clean) ** 2, dim=(1,2,3))  # one MSE per image

            # Compute PSNR for each image in [0,1]
            batch_psnr = 10 * torch.log10(1.0 / batch_mse)

            mse_total += batch_mse.sum().item()
            psnr_total += batch_psnr.sum().item()
            n_images += x_noisy.size(0)

    mean_mse = mse_total / n_images
    mean_psnr = psnr_total / n_images
    return mean_mse, mean_psnr

def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Dataset/loader
    test_ds  = NoisyMNIST(train=False, sigma=args.sigma)
    test_loader  = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available()
    )

    # Model
    model = DnCNN(skip_connection=True).to(device)

    # Load checkpoint
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt)
    print(f"Loaded checkpoint from: {args.ckpt}")

    # Run evaluation
    mean_mse, mean_psnr = evaluate_metrics(model, test_loader, device)
    print(f"Test MSE: {mean_mse:.6f}, Test PSNR: {mean_psnr:.2f} dB")

if __name__ == "__main__":
    main()
