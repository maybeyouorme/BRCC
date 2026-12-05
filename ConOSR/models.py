import torch
from torch import nn
from torch.nn.utils import spectral_norm


class ConOSRNet(nn.Module):
    """用于 LLR 序列的编码器、对比投影头和独立分类头。"""

    def __init__(self, num_classes):
        super().__init__()
        layers = []
        channels = 1
        for width, stride in [(32, 4), (32, 1), (64, 4), (64, 1), (128, 4), (128, 1)]:
            layers.extend([
                nn.Conv1d(channels, width, 7, stride=stride, padding=3, bias=False),
                nn.BatchNorm1d(width),
                nn.ReLU(inplace=True),
            ])
            channels = width
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.projector = spectral_norm(nn.Linear(128, 128))
        self.classifier = nn.Sequential(
            spectral_norm(nn.Linear(128, 128)), nn.ReLU(),
            spectral_norm(nn.Linear(128, num_classes)),
        )

    def encode(self, x):
        return self.encoder(x.unsqueeze(1))

    def forward(self, x):
        return self.classifier(self.encode(x))
