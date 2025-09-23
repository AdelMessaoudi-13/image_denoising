import argparse
import torch
import matplotlib.pyplot as plt

# --- Imports from the project structure ---
from src.models.dncnn import DnCNN
from src.data.noisy_mnist import NoisyMNIST

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n_images", type=int, default=5, help="number of images to display")
    p.add_argument("--sigma", type=float, default=0.1, help="standard deviation of Gaussian noise")
    p.add_argument("--ckpt", type=str, default="checkpoints/dncnn_mnist.pt")
    return p.parse_args()

def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Dataset
    test_ds  = NoisyMNIST(train=False, sigma=args.sigma)

    # Model
    model = DnCNN(skip_connection=True).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt)
    model.eval()
    print(f"Loaded checkpoint from: {args.ckpt}")

    # --- Example on multiple test images ---
    n_images = args.n_images   # number of images to display
    indices = torch.randint(0, len(test_ds), (n_images,))  # random sample of indices

    with torch.no_grad():
        fig, axs = plt.subplots(n_images, 3, figsize=(9, 2*n_images))

        for i, idx in enumerate(indices):
            # Get one noisy/clean pair from the dataset
            x_noisy, x_clean = test_ds[idx]

            # Add batch dimension and move to device
            x_noisy_in = x_noisy.unsqueeze(0).to(device)  # shape [1,1,28,28]

            # Forward pass through the model
            y_pred = model(x_noisy_in)

            # Convert tensors to numpy arrays for visualization
            x_noisy_np = x_noisy.squeeze().cpu().numpy()
            x_clean_np = x_clean.squeeze().cpu().numpy()
            x_denoised_np = y_pred.squeeze().cpu().numpy()

            # Plot clean image
            axs[i, 0].imshow(x_clean_np, cmap="gray")
            axs[i, 0].set_title("Clean")
            axs[i, 0].axis("off")

            # Plot noisy image
            axs[i, 1].imshow(x_noisy_np, cmap="gray")
            axs[i, 1].set_title("Noisy")
            axs[i, 1].axis("off")

            # Plot denoised image
            axs[i, 2].imshow(x_denoised_np, cmap="gray")
            axs[i, 2].set_title("Denoised")
            axs[i, 2].axis("off")

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()
