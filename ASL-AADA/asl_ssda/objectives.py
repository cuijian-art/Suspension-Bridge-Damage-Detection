"""Adversarial entropy and maximum mean discrepancy objectives."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def adversarial_entropy(
    head: nn.Module,
    features: torch.Tensor,
    lamda: float = 0.1,
    eta: float = 1.0,
    domain: str = "tar",
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Match official adentropy, including its signs and log epsilon.

    Source returns +lambda*H; target returns -lambda*H.  Reversal is
    inside the head AFTER fc1, affecting the encoder and fc1, not fc2.
    A target mask, when supplied, uses the complete batch as denominator.
    """
    if domain not in {"src", "tar"}:
        raise ValueError("domain must be 'src' or 'tar'")
    probabilities = F.softmax(head(features, reverse=True, eta=eta), dim=1)
    negative_entropy = (probabilities * torch.log(probabilities + 1e-5)).sum(1)
    if domain == "src":
        return -lamda * negative_entropy.mean()
    if mask is not None:
        negative_entropy = negative_entropy * mask
    return lamda * negative_entropy.mean()


def source_adversarial_entropy(head, features, lamda=0.1, eta=1.0):
    return adversarial_entropy(head, features, lamda, eta, domain="src")


def target_adversarial_entropy(head, features, lamda=0.1, eta=1.0, mask=None):
    return adversarial_entropy(head, features, lamda, eta, domain="tar", mask=mask)


def _validate_features(source: torch.Tensor, target: torch.Tensor):
    if source.ndim != 2 or target.ndim != 2:
        raise ValueError("MMD expects two (batch, features) matrices")
    if source.shape[1] != target.shape[1] or not len(source) or not len(target):
        raise ValueError("MMD requires nonempty batches with equal feature dimensions")


def linear_mmd(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Squared distance of batch means; preserve the author's float32 cast."""
    _validate_features(source, target)
    delta = source.float().mean(0) - target.float().mean(0)
    return delta.dot(delta)


def rbf_mmd(
    source: torch.Tensor,
    target: torch.Tensor,
    kernel_mul: float = 2.0,
    kernel_num: int = 5,
    fix_sigma: float | None = None,
) -> torch.Tensor:
    """Official biased multi-kernel MMD, computed without an N*N*D tensor.

    The adaptive bandwidth is detached, matching author `.data` semantics.
    Only the identical-feature zero-bandwidth case adds an epsilon guard.
    """
    _validate_features(source, target)
    total = torch.cat((source, target), dim=0)
    squared_norms = total.square().sum(1, keepdim=True)
    distances = (squared_norms + squared_norms.T - 2.0 * total @ total.T).clamp_min(0.0)
    diagonal = torch.eye(len(total), dtype=torch.bool, device=total.device)
    distances = distances.masked_fill(diagonal, 0.0)
    if fix_sigma is None:
        bandwidth = distances.detach().sum() / (len(total)**2 - len(total))
    else:
        bandwidth = total.new_tensor(float(fix_sigma))
    bandwidth = bandwidth.clamp_min(torch.finfo(total.dtype).eps)
    bandwidth = bandwidth / (kernel_mul ** (kernel_num // 2))
    kernels = sum(torch.exp(-distances / (bandwidth * kernel_mul**i))
                  for i in range(kernel_num))
    n_source = len(source)
    return (kernels[:n_source, :n_source].mean()
            + kernels[n_source:, n_source:].mean()
            - kernels[:n_source, n_source:].mean()
            - kernels[n_source:, :n_source].mean())


def combined_mmd(
    source_features: torch.Tensor,
    target_weak: torch.Tensor,
    target_strong: torch.Tensor,
) -> torch.Tensor:
    """Official weak/strong average of RBF + linear MMD, without the 0.1 weight."""
    return 0.5 * (
        rbf_mmd(target_weak, source_features)
        + rbf_mmd(target_strong, source_features)
        + linear_mmd(target_weak, source_features)
        + linear_mmd(target_strong, source_features)
    )

