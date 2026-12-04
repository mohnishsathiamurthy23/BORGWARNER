"""Small shared crop classifier for visible link defects; train with real labels."""

import torch
from torch import nn

from labels import CONTEXTS, DEFECTS


class DepthwiseBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class MicroGaugeVisual(nn.Module):
    """One crop at a time: (gray crop, context one-hot) -> five defect logits."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            DepthwiseBlock(16, 16, 1),
            DepthwiseBlock(16, 24, 2),
            DepthwiseBlock(24, 32, 2),
            DepthwiseBlock(32, 48, 2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(48 + len(CONTEXTS), 64), nn.ReLU(inplace=True),
                                  nn.Linear(64, len(DEFECTS)))

    def forward(self, crop: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat((self.features(crop), context), dim=1))


if __name__ == "__main__":
    model = MicroGaugeVisual().eval()
    with torch.no_grad():
        result = model(torch.zeros(2, 1, 128, 128), torch.zeros(2, len(CONTEXTS)))
    print("Parameters:", sum(p.numel() for p in model.parameters()), "output shape:", result.shape)
