import torch
import torch.nn as nn


class CNNDQNAgent(nn.Module):
    """
    6-layer CNN function approximator from Lee et al. (2019), Section III-B:
    Input: (B, 1, 32, 32)
    - Conv1: 16 filters, 5x5, stride 1, padding 2, BatchNorm, ReLU
    - Conv2: 16 filters, 5x5, stride 1, padding 2, BatchNorm, ReLU
    - MaxPool: 2x2, stride 2 -> (16, 16, 16)
    - Conv3: 32 filters, 5x5, stride 1, padding 2, BatchNorm, ReLU
    - Conv4: 32 filters, 5x5, stride 1, padding 2, BatchNorm, ReLU
    - MaxPool: 2x2, stride 2 -> (32, 8, 8) = 2048
    - FC1: 2048 -> 32, BatchNorm, ReLU
    - FC2: 32 -> 3 (linear Q-values for Long, Neutral, Short)
    All layers initialized with Xavier normal.
    """
    def __init__(self, in_channels: int = 1, num_actions: int = 3):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 16, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2
            nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.classifier = nn.Sequential(
            nn.Linear(32 * 8 * 8, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_actions)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, 1, 32, 32)
        feat = self.features(x)
        feat = feat.view(feat.size(0), -1)
        q_values = self.classifier(feat)
        return q_values
