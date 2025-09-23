import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Module


class DnCNN_Block(Module):
    """A Block of a DnCNN.

    Notes
    -----
    This block applies: Conv2d(3x3, padding=1) -> BatchNorm2d -> ReLU.
    The number of input and output feature maps is the same.
    """
    def __init__(self, num_of_features=64):
        """
        Parameters
        ----------
        num_of_features : int, optional
            Number of convolution filters (and feature maps). The default is 64.
        """
        # 2D convolution with 3x3 kernel, stride=1, and padding=1
        # Padding=1 ensures that the spatial dimensions are preserved.
        # Bias is set to False because BatchNorm will handle the affine transformation (scale + shift).
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=num_of_features,
            out_channels=num_of_features,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )
        # Batch Normalization
        self.bn = nn.BatchNorm2d(num_features=num_of_features)

        # ReLU activation
        self.relu = nn.ReLU(inplace=True)

        # Weight initialization
        nn.init.kaiming_normal_(self.conv.weight, nonlinearity='relu')

        # BN starts as identity: gamma=1, beta=0.
        nn.init.ones_(self.bn.weight)
        nn.init.zeros_(self.bn.bias)

    def forward(self, x):
        """
        Forward pass through the block:
        input -> convolution -> batch normalization -> ReLU -> output
        """
        return self.relu(self.bn(self.conv(x)))


class DnCNN(Module):
    """A DnCNN.

    Architecture
    -----------
    - First layer: Conv(3x3, padding=1, bias=True) + ReLU
    - Intermediate layers: [Conv(3x3, padding=1, bias=False) + BN + ReLU] repeated
    - Last layer: Conv(3x3, padding=1, bias=True)  # linear output (no BN/activation)
    - Optional skip connection (residual denoising): output = x - F(x)

    Notes
    -----
    - Zero-padding is used to preserve the spatial resolution across all layers.
    - Bias is disabled in the intermediate Conv layers because BatchNorm provides
      the affine transform (scale + shift).
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        num_features: int = 64,
        num_layers: int = 10,        # total conv layers = first + (num_layers-2) blocks + last
        skip_connection: bool = True # if True: return x - F(x), else return F(x)
    ):
        """
        Parameters
        ----------
        in_channels : int, optional
            Number of input channels (e.g., 1 for grayscale, 3 for RGB). Default: 1.
        out_channels : int, optional
            Number of output channels. For denoising, typically equals in_channels. Default: 1.
        num_features : int, optional
            Number of feature maps (filters) in hidden layers. Default: 64.
        num_layers : int, optional
            Total number of convolutional layers (>= 2). Default: 10.
        skip_connection : bool, optional
            If True, output the denoised image as x - F(x). If False, output F(x) (the residual).
        """
        super().__init__()
        assert num_layers >= 2, "num_layers must be >= 2 (at least first + last conv)."

        layers = []

        # 1) First layer: Conv + ReLU (no BN).
        #    Use bias=True because there is no BN right after.
        layers += [
            nn.Conv2d(in_channels, num_features, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True)
        ]

        # 2) Intermediate layers: (Conv + BN + ReLU) repeated (num_layers - 2) times.
        num_intermediate = num_layers - 2
        for _ in range(num_intermediate):
            layers.append(DnCNN_Block(num_of_features=num_features))

        # 3) Last layer: linear Conv mapping features back to out_channels.
        #    Use bias=True because there is no BN after.
        layers += [
            nn.Conv2d(num_features, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        ]

        # Pack the full network into a single sequential for a clean forward().
        self.net = nn.Sequential(*layers)

        # Store flags and channel counts for skip-connection logic.
        self.skip_connection = skip_connection
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Get explicit handles to the first and last convs
        first_conv = self.net[0]   # nn.Conv2d
        last_conv  = self.net[-1]  # nn.Conv2d

        # First conv: He (Kaiming) normal for ReLU + zero bias
        nn.init.kaiming_normal_(first_conv.weight, nonlinearity='relu')
        if first_conv.bias is not None:
            nn.init.zeros_(first_conv.bias)

        # Last conv: start at zero so F(x) ≈ 0 => with skip, output ≈ x at init
        nn.init.zeros_(last_conv.weight)
        if last_conv.bias is not None:
            nn.init.zeros_(last_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute F(x) with the CNN.
        - If skip=True and channel counts match: return x - pred(x).
        - Otherwise: return pred(x).
        Note: with skip=True, training against x_clean makes pred(x) ≈ (x_noisy - x_clean) (noise).
              with skip=False, training against x_clean makes pred(x) ≈ x_clean (clean image).
        """
        pred = self.net(x)  # network prediction; semantics depend on training target / skip

        if self.skip_connection and (self.in_channels == self.out_channels):
            return x - pred  # residual formulation: identity + correction
        return pred
