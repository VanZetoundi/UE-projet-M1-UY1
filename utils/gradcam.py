"""
utils/gradcam.py
Implémentation Grad-CAM pour le CNN Hiérarchique.
Visualise les zones décisives de la tête maladie.
"""

import numpy as np
import torch
import torch.nn.functional as F
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image


class GradCAM:
    """
    Grad-CAM sur la dernière couche convolutive d'EfficientNet-B0.
    L = ReLU( sum_k alpha_k * A_k )
    alpha_k = (1/Z) sum_ij dY^c / dA^k_ij
    """

    def __init__(self, model, target_layer):
        self.model  = model
        self._act   = None
        self._grad  = None

        self._fh = target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "_act", o.detach())
        )
        self._bh = target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "_grad", go[0].detach())
        )

    def compute(self, x: torch.Tensor, disease_class_idx: int | None = None):
        """
        Retourne : (cam [H,W], disease_idx, confidence)
        """
        self.model.eval()
        # Désactiver SiLU inplace pour la compatibilité backward
        _set_inplace(self.model, False)

        x = x.to(next(self.model.parameters()).device).requires_grad_(True)
        lp, ld = self.model(x)

        if disease_class_idx is None:
            _, _, di, dc, _ = self.model.predict(x.detach())
            disease_class_idx = di[0].item()

        conf = float(F.softmax(ld, dim=-1)[0, disease_class_idx].item())

        self.model.zero_grad()
        ld[0, disease_class_idx].backward()

        w   = self._grad.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((w * self._act).sum(1, keepdim=True))
        cam = cam.squeeze().detach().cpu().numpy()

        # Normaliser entre 0 et 1
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        _set_inplace(self.model, True)
        return cam, disease_class_idx, conf

    def remove(self):
        self._fh.remove()
        self._bh.remove()


def _set_inplace(model, value: bool):
    """Active ou désactive le mode inplace sur toutes les activations."""
    import torch.nn as nn
    for m in model.modules():
        if isinstance(m, (nn.ReLU, nn.SiLU)):
            m.inplace = value


def cam_to_heatmap_rgb(cam: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Redimensionne et convertit en heatmap RGB [0,1]."""
    cam_r = cv2.resize(cam, size[::-1])   # cv2 prend (w,h)
    colormap = cm.get_cmap("jet")
    return colormap(cam_r)[..., :3]


def overlay(img_np: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Superpose la heatmap Grad-CAM sur l'image originale."""
    h, w   = img_np.shape[:2]
    heat   = cam_to_heatmap_rgb(cam, (h, w))
    return np.clip(alpha * heat + (1 - alpha) * img_np, 0, 1)


def build_gradcam_figure(orig_np: np.ndarray, cam: np.ndarray,
                          plant_name: str, disease_name: str,
                          conf: float, correct: bool | None = None):
    """
    Retourne une figure Matplotlib avec 3 sous-images :
    Original | Heatmap | Overlay
    """
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.patch.set_facecolor("white")

    h, w = orig_np.shape[:2]
    heat = cam_to_heatmap_rgb(cam, (h, w))
    over = overlay(orig_np, cam)

    axes[0].imshow(orig_np);  axes[0].set_title("Original", fontsize=10)
    axes[1].imshow(heat);     axes[1].set_title("Carte Grad-CAM", fontsize=10)
    axes[2].imshow(over)

    label = f"({plant_name}, {disease_name})\nConf. {conf*100:.1f}%"
    axes[2].set_title(label, fontsize=9, color="#1a1a1a")

    for ax in axes:
        ax.axis("off")

    for ax in axes:
        for sp in ax.spines.values():
            sp.set_visible(False)

    plt.tight_layout(pad=0.5)
    return fig