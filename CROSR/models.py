import torch
from torch import nn
from torch.nn import functional as F


def encoder_stage(in_channels, out_channels, depth):
    layers = []
    for _ in range(depth):
        layers.extend((
            nn.Conv1d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        ))
        in_channels = out_channels
    return nn.Sequential(*layers, nn.MaxPool1d(2), nn.Dropout(0.25))


class CROSRNet(nn.Module):
    """1D adaptation of the original VGG bottleneck ladder."""

    def __init__(self, num_classes):
        super().__init__()
        channels = (32, 64, 128)
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, 9, stride=4, padding=4, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        self.stages = nn.ModuleList(
            encoder_stage(source, target, depth)
            for source, target, depth in zip((32, 32, 64), channels, (2, 2, 4))
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(16), nn.Flatten(),
            nn.Linear(128 * 16, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
        self.compress = nn.ModuleList(nn.Conv1d(c, 16, 3, padding=1) for c in channels)
        self.expand = nn.ModuleList(nn.Conv1d(16, c, 3, padding=1) for c in channels)
        self.up = nn.ModuleList((
            nn.ConvTranspose1d(128, 64, 2, stride=2),
            nn.ConvTranspose1d(64, 32, 2, stride=2),
            nn.ConvTranspose1d(32, 32, 2, stride=2),
        ))
        self.output = nn.ConvTranspose1d(32, 1, 4, stride=4)

    def forward(self, x, reconstruct=True):
        length = x.shape[-1]
        h = self.stem(F.pad(x.unsqueeze(1), (0, (-length) % 32)))
        lateral = []
        for stage, compress, expand in zip(self.stages, self.compress, self.expand):
            h = stage(h)
            lateral.append(expand(F.relu(compress(h))))

        logits = self.classifier(h)
        if not reconstruct:
            # Original predict_x uses the expanded bottlenecks in deep-to-shallow order.
            return logits, torch.cat([z.amax(dim=-1) for z in reversed(lateral)], dim=1)

        g = lateral[2]
        for up, skip in zip(self.up, (lateral[1], lateral[0], 0)):
            g = F.relu(up(g)) + skip
        # A linear output allows reconstruction of signed LLR values.
        return logits, self.output(g).squeeze(1)[..., :length]
