import torch
import torch.nn as nn
from typing import Any, Dict, List, Tuple


# Architecture specifications matching Lee et al. (2019), Section IV-G (Table 10)
ARCHITECTURE_SPECS: Dict[str, Dict[str, Any]] = {
    "L6_8x16": {
        "conv_channels": [8, 8, 16, 16],
        "pool_after": [1, 3],
        "fc_hidden": 16,
    },
    "L6_16x32": {
        "conv_channels": [16, 16, 32, 32],
        "pool_after": [1, 3],
        "fc_hidden": 32,
    },
    "L6_32x64": {
        "conv_channels": [32, 32, 64, 64],
        "pool_after": [1, 3],
        "fc_hidden": 16,
    },
    "L4_16x32": {
        "conv_channels": [16, 32],
        "pool_after": [0, 1],
        "fc_hidden": 32,
    },
}


class CNNDQNAgent(nn.Module):
    """
    6-layer CNN function approximator from Lee et al. (2019), Section III-B (L6 16x32):
    Input: (B, 1, 32, 32)
    - Conv1: 16 filters, 5x5, stride 1, padding 2, BatchNorm, ReLU
    - Conv2: 16 filters, 5x5, stride 1, padding 2, BatchNorm, ReLU
    - MaxPool: 2x2, stride 2 -> (16, 16, 16)
    - Conv3: 32 filters, 5x5, stride 1, padding 2, BatchNorm, ReLU
    - Conv4: 32 filters, 5x5, stride 1, padding 2, BatchNorm, ReLU
    - MaxPool: 2x2, stride 2 -> (32, 8, 8) = 2048
    - FC1: 2048 -> 32, BatchNorm, ReLU
    - FC2: 32 -> 3 (linear Q-values for Long, Neutral, Short)
    All layers initialized with Xavier normal. No softmax output.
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


class CNNVariantDQNAgent(nn.Module):
    """
    Configurable CNN DQN supporting Lee et al. (2019) Table 10 ablation variants:
    L6_8x16, L6_16x32, L6_32x64, and L4_16x32.
    """
    def __init__(
        self,
        arch_name: str = "L6_16x32",
        in_channels: int = 1,
        num_actions: int = 3,
        input_size: int = 32,
    ):
        super().__init__()
        if arch_name not in ARCHITECTURE_SPECS:
            valid = ", ".join(ARCHITECTURE_SPECS.keys())
            raise ValueError(f"Unknown architecture '{arch_name}'. Choose from: {valid}")

        spec = ARCHITECTURE_SPECS[arch_name]
        self.arch_name = arch_name
        layers: List[nn.Module] = []
        curr_c = in_channels
        curr_hw = input_size

        for idx, out_c in enumerate(spec["conv_channels"]):
            layers.append(nn.Conv2d(curr_c, out_c, kernel_size=5, stride=1, padding=2))
            layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU(inplace=True))
            if idx in spec["pool_after"]:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
                curr_hw //= 2
            curr_c = out_c

        self.features = nn.Sequential(*layers)
        flat_dim = curr_c * curr_hw * curr_hw
        fc_hidden = spec["fc_hidden"]

        self.classifier = nn.Sequential(
            nn.Linear(flat_dim, fc_hidden),
            nn.BatchNorm1d(fc_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(fc_hidden, num_actions),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        feat = feat.view(feat.size(0), -1)
        return self.classifier(feat)


def build_cnn_dqn(
    arch_name: str = "L6_16x32",
    in_channels: int = 1,
    num_actions: int = 3,
    input_size: int = 32,
) -> nn.Module:
    """
    Factory returning the exact baseline CNNDQNAgent for L6_16x32 (32x32) so
    existing checkpoints and NumPy parity keys stay 100% compatible, and
    CNNVariantDQNAgent for Table 10 ablation variants.
    """
    if arch_name not in ARCHITECTURE_SPECS:
        valid = ", ".join(ARCHITECTURE_SPECS.keys())
        raise ValueError(f"Unknown architecture '{arch_name}'. Choose from: {valid}")
    if arch_name == "L6_16x32" and input_size == 32:
        return CNNDQNAgent(in_channels=in_channels, num_actions=num_actions)
    return CNNVariantDQNAgent(
        arch_name=arch_name,
        in_channels=in_channels,
        num_actions=num_actions,
        input_size=input_size,
    )


def summarize_model_parameters(model: nn.Module) -> Dict[str, Any]:
    """
    Returns total parameters, trainable parameters, and per-layer breakdown:
    layers = [(module_name, class_name, param_count), ...]
    """
    layer_rows: List[Tuple[str, str, int]] = []
    for name, module in model.named_modules():
        if not list(module.children()):
            direct_params = sum(p.numel() for p in module.parameters(recurse=False))
            layer_rows.append((name, module.__class__.__name__, direct_params))

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "layers": layer_rows,
    }
