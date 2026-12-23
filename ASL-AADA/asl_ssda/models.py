"""Feature encoders and two temperature-scaled classifiers."""
from __future__ import annotations

from pathlib import Path
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models


class GradReverse(torch.autograd.Function):
    """Identity in the forward pass; multiply input gradients by -eta."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, eta: float):
        ctx.eta = float(eta)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.eta * grad_output, None


def grad_reverse(x: torch.Tensor, eta: float = 1.0) -> torch.Tensor:
    return GradReverse.apply(x, eta)


class AlexNetBase(nn.Module):
    """ImageNet AlexNet through fc7, returning 4096-dimensional features.

    No network download is performed.  Supply the explicit torchvision
    ImageNet state-dict path; None is available only for architecture tests.
    """

    def __init__(self, weights_path: str | Path | None = None):
        super().__init__()
        alexnet = models.alexnet(weights=None)
        if weights_path is not None:
            weights_path = Path(weights_path)
            if not weights_path.is_file():
                raise FileNotFoundError(weights_path)
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
            alexnet.load_state_dict(state_dict, strict=True)
        self.features = alexnet.features
        # Keep the official module names and six-layer classifier, with dropout.
        self.classifier = nn.Sequential(OrderedDict(
            (f"classifier{i}", alexnet.classifier[i]) for i in range(6)
        ))
        self.feature_dim = 4096

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        if x.shape[1:] != (256, 6, 6):
            raise ValueError("AlexNet requires 224/227 pixel crops with a 6x6 final map")
        return self.classifier(x.flatten(1))

    def output_num(self) -> int:
        return self.feature_dim


class ResNet34Base(nn.Module):
    """Paper backbone with the author's pooling convention and no ImageNet fc.

    The author's model/resnet.py differs from torchvision in max-pooling:
    padding=0 and ceil_mode=True.  Preserve that along with fixed AvgPool2d(7).
    ImageNet weights are loaded strictly before replacing the unused 1000-way
    fc.  The encoder outputs the original unnormalized 512-dimensional vector.
    """

    def __init__(self, weights_path: str | Path | None = None):
        super().__init__()
        network = models.resnet34(weights=None)
        if weights_path is not None:
            weights_path = Path(weights_path)
            if not weights_path.is_file():
                raise FileNotFoundError(weights_path)
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
            network.load_state_dict(state_dict, strict=True)
        network.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=0, ceil_mode=True)
        network.avgpool = nn.AvgPool2d(7)
        network.fc = nn.Identity()
        self.network = network
        self.feature_dim = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def output_num(self) -> int:
        return self.feature_dim


class PredictorDeep(nn.Module):
    """Official fc1 -> GRL(optional) -> L2 normalization -> fc2 / T head."""

    def __init__(self, num_class: int, inc: int, temp: float = 0.05):
        super().__init__()
        if temp <= 0:
            raise ValueError("Temperature must be positive")
        self.fc1 = nn.Linear(inc, 512)
        self.fc2 = nn.Linear(512, num_class, bias=False)
        self.num_class = num_class
        self.temp = float(temp)
        # Author main calls weights_init(self.F1), not .apply(weights_init).
        # That call does not recurse, so the actual author heads retain the
        # default nn.Linear initialization.  Preserve that behavior here.

    def forward(self, x: torch.Tensor, reverse: bool = False, eta: float = 1.0):
        x = self.fc1(x)
        if reverse:
            x = grad_reverse(x, eta)
        return self.fc2(F.normalize(x, p=2, dim=1)) / self.temp

    def representation(self, features: torch.Tensor) -> torch.Tensor:
        """Normalized 512-dimensional pre-prototype features for diagnostics."""
        return F.normalize(self.fc1(features), p=2, dim=1)


def build_models(
    num_classes: int,
    weights_path: str | Path | None,
    temp: float = 0.05,
    net: str = "alexnet",
):
    """Return (G, F1, F2) without coupling to any other reproduction project."""
    encoders = {"alexnet": AlexNetBase, "resnet34": ResNet34Base}
    if net not in encoders:
        raise ValueError(f"Unsupported backbone: {net}")
    encoder = encoders[net](weights_path)
    return (
        encoder,
        PredictorDeep(num_class=num_classes, inc=encoder.feature_dim, temp=temp),
        PredictorDeep(num_class=num_classes, inc=encoder.feature_dim, temp=temp),
    )
