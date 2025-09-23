import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms


class NoisyMNIST(Dataset):
    """
    Returns (x_noisy, x_clean) with x in [0,1].
    x_noisy = clip(x + sigma * N(0,1), 0, 1)
    """
    def __init__(self, train: bool = True, sigma: float = 0.1):
        self.base = datasets.MNIST(
            root="./data",
            train=train,
            download=True,
            transform=transforms.ToTensor()  # already in [0,1]
        )
        self.sigma = sigma

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, _ = self.base[idx]        # x: [1,28,28] in [0,1]; we ignore the label
        noise = self.sigma * torch.randn_like(x)
        x_noisy = torch.clamp(x + noise, 0.0, 1.0)
        return x_noisy, x            # (network input, clean target)
