"""Compact PyTorch 2D CNN classifier with Grad-CAM explainability for RadarShield AI."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device() -> torch.device:
    """Automatically select CUDA GPU when available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count parameters in a PyTorch model."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


class RadarShieldCNN(nn.Module):
    """Lightweight 4-block 2D CNN (<100K params) for radar STFT classification.

    Expected input shape: (B, 1, 128, 64).
    """

    def __init__(self, num_classes: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.block1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2),
        )
        # Final convolutional block targeted by Grad-CAM hooks (16x8 spatial grid)
        self.block4 = nn.Sequential(
            nn.Conv2d(48, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(64, 32),
            nn.ReLU(inplace=False),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.pool(x)
        logits = self.classifier(x)
        return logits

    def compute_gradcam(
        self,
        x: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute Grad-CAM heatmap on the final convolutional layer.

        Args:
            x: Input tensor of shape (1, 1, H, W) or (B, 1, H, W). Only first item is explained.
            target_class: Optional class index to explain. Defaults to argmax prediction.

        Returns:
            Tuple (heatmap, logits, probs):
                heatmap: float32 array of shape (H, W) normalized to [0, 1]
                logits: float32 array of shape (num_classes,)
                probs: float32 array of shape (num_classes,)
        """
        cam_engine = GradCAM(self, target_layer=self.block4)
        try:
            return cam_engine.generate(x, target_class=target_class)
        finally:
            cam_engine.remove_hooks()


class GradCAM:
    """Forward/backward hook manager for computing Grad-CAM attention maps."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(
        self,
        _module: nn.Module,
        _inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output

    def _save_gradient(
        self,
        _module: nn.Module,
        _grad_input: Tuple[Optional[torch.Tensor], ...],
        grad_output: Tuple[Optional[torch.Tensor], ...],
    ) -> None:
        if grad_output and grad_output[0] is not None:
            self._gradients = grad_output[0]

    def remove_hooks(self) -> None:
        """Detach forward and backward hooks."""
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(
        self,
        x: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run forward + backward pass to compute Grad-CAM for the first sample in x."""
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.shape[0] > 1:
            x = x[:1]

        was_training = self.model.training
        self.model.eval()

        device = next(self.model.parameters()).device
        inp = x.to(device).detach().requires_grad_(True)

        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            logits = self.model(inp)
            probs = F.softmax(logits, dim=1)

            cls_idx = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)
            score = logits[0, cls_idx]
            score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        activations = self._activations.detach()
        gradients = self._gradients.detach()

        # Global average pooling of gradients across spatial dims (H', W')
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * activations, dim=1, keepdim=True)
        cam = F.relu(cam)

        cam_up = F.interpolate(
            cam,
            size=(inp.shape[2], inp.shape[3]),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam_min = float(cam_up.min().item())
        cam_max = float(cam_up.max().item())
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam_up - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = torch.zeros_like(cam_up)

        if was_training:
            self.model.train()

        return (
            cam_norm.cpu().numpy().astype(np.float32),
            logits[0].detach().cpu().numpy().astype(np.float32),
            probs[0].detach().cpu().numpy().astype(np.float32),
        )


def model_summary_dict(model: RadarShieldCNN) -> Dict[str, int]:
    """Return compact architecture statistics."""
    return {
        "total_parameters": count_parameters(model, trainable_only=False),
        "trainable_parameters": count_parameters(model, trainable_only=True),
        "num_classes": model.num_classes,
    }
