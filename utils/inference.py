"""
utils/inference.py
Pipeline d'inférence complet :
  - Transforms image
  - Monte Carlo Dropout
  - Score autoencodeur
  - Table de décision finale
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

from models.loader import LoadedModels, DeployConfig


# ── Transforms ────────────────────────────────────────────────────────────────

def build_transforms(cfg: DeployConfig):
    mean, std = cfg.mean, cfg.std
    cnn_tf = T.Compose([
        T.Resize((cfg.img_size_cnn, cfg.img_size_cnn)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    ae_tf = T.Compose([
        T.Resize((cfg.img_size_ae, cfg.img_size_ae)),
        T.ToTensor(),
        # Pas de normalisation pour l'autoencodeur (reconstruction en [0,1])
    ])
    return cnn_tf, ae_tf


# ── MC Dropout helpers ────────────────────────────────────────────────────────

def enable_mc_dropout(model: nn.Module):
    """Active Dropout uniquement pendant l'inférence MC."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


@dataclass
class MCResult:
    pred_plant_idx:   int
    pred_disease_idx: int
    conf_plant:       float
    conf_disease:     float
    sigma_plant:      float
    sigma_disease:    float
    probs_disease:    np.ndarray     # [n_diseases] — probabilités moyennées


def mc_dropout_predict(model, x: torch.Tensor, cfg: DeployConfig, T: int) -> MCResult:
    """
    T passes forward avec Dropout activé.
    Retourne la moyenne et l'écart-type des probabilités.
    """
    model.eval()
    enable_mc_dropout(model)

    all_p, all_d = [], []
    with torch.no_grad():
        for _ in range(T):
            lp, ld = model(x)
            all_p.append(F.softmax(lp, dim=-1).cpu().numpy())

            # Proba maladie masquée
            _, _, _, _, ld_m = model.predict(x)
            all_d.append(F.softmax(ld_m, dim=-1).cpu().numpy())

    p_arr = np.stack(all_p)   # [T, B, n_plants]
    d_arr = np.stack(all_d)   # [T, B, n_diseases]

    mean_p = p_arr.mean(0)
    mean_d = d_arr.mean(0)
    std_p  = p_arr.std(0)
    std_d  = d_arr.std(0)

    pred_p = int(mean_p[0].argmax())
    pred_d = int(mean_d[0].argmax())

    return MCResult(
        pred_plant_idx   = pred_p,
        pred_disease_idx = pred_d,
        conf_plant       = float(mean_p[0, pred_p]),
        conf_disease     = float(mean_d[0, pred_d]),
        sigma_plant      = float(std_p[0, pred_p]),
        sigma_disease    = float(std_d[0, pred_d]),
        probs_disease    = mean_d[0],
    )


# ── Résultat final ─────────────────────────────────────────────────────────────

@dataclass
class PredictionResult:
    status:           str       # SAIN / MALADIE / ANOMALIE / PHOTO_INEXPLOITABLE
    plant_name:       str
    disease_name:     str
    conf_plant:       float
    conf_disease:     float
    sigma_disease:    float
    ae_score:         float
    ae_threshold:     float
    probs_disease:    np.ndarray
    mc_passes:        int
    is_demo:          bool = False


def decision(plant_name: str, disease_name: str,
             sigma: float, ae_score: float, cfg: DeployConfig) -> str:
    if sigma > cfg.mcd_sigma_uncertain:
        return "PHOTO_INEXPLOITABLE"
    if ae_score > cfg.ae_threshold and sigma > cfg.mcd_sigma_reliable:
        return "ANOMALIE"
    if ae_score > cfg.ae_threshold:
        return "MALADIE"
    return "SAIN"


def run_inference(pil_image: Image.Image,
                  models: LoadedModels,
                  mc_passes: Optional[int] = None) -> PredictionResult:
    """
    Point d'entrée principal de l'inférence.
    Retourne toujours un PredictionResult (mode réel ou démo).
    """
    cfg = models.cfg
    T   = mc_passes or cfg.mcd_passes

    if not models.fully_loaded:
        return _demo_inference(pil_image, cfg, T)

    cnn_tf, ae_tf = build_transforms(cfg)
    img_rgb = pil_image.convert("RGB")

    cnn_t = cnn_tf(img_rgb).unsqueeze(0).to(models.device)
    ae_t  = ae_tf(img_rgb).unsqueeze(0).to(models.device)

    # Score anomalie
    ae_score = float(models.ae.anomaly_score(ae_t).item())

    # Monte Carlo Dropout
    mc = mc_dropout_predict(models.cnn, cnn_t, cfg, T)

    plant_name   = cfg.plant_name(mc.pred_plant_idx)
    disease_name = cfg.disease_name(mc.pred_disease_idx)
    status       = decision(plant_name, disease_name, mc.sigma_disease, ae_score, cfg)

    return PredictionResult(
        status        = status,
        plant_name    = plant_name,
        disease_name  = disease_name,
        conf_plant    = mc.conf_plant,
        conf_disease  = mc.conf_disease,
        sigma_disease = mc.sigma_disease,
        ae_score      = ae_score,
        ae_threshold  = cfg.ae_threshold,
        probs_disease = mc.probs_disease,
        mc_passes     = T,
        is_demo       = False,
    )


def _demo_inference(pil_image: Image.Image,
                    cfg: DeployConfig, T: int) -> PredictionResult:
    """
    Inférence heuristique quand les modèles ne sont pas disponibles.
    Signale clairement que c'est une démonstration.
    """
    arr = np.array(pil_image.resize((224, 224))).astype(float) / 255.0
    mean_g   = arr[:, :, 1].mean()
    mean_r   = arr[:, :, 0].mean()
    std_all  = arr.std()

    ae_score = float(np.clip((1 - mean_g / (mean_r + 1e-6)) * 0.004, 0.0, 0.008))
    sigma    = float(np.clip(std_all * 1.5, 0.02, 0.30))

    plant_idx   = 0 if mean_g > mean_r else 1
    plant_name  = cfg.plant_name(plant_idx)
    valid_d     = cfg.plant_to_disease_indices.get(str(plant_idx), [0])
    disease_idx = valid_d[int(std_all * 100) % len(valid_d)]
    disease_name= cfg.disease_name(disease_idx)

    conf_d = float(np.clip(0.60 + (1 - std_all) * 0.25, 0.50, 0.92))
    status = decision(plant_name, disease_name, sigma, ae_score, cfg)

    dummy_probs = np.zeros(cfg.n_diseases)
    dummy_probs[disease_idx] = conf_d
    for d in valid_d:
        if d != disease_idx:
            dummy_probs[d] = (1 - conf_d) / max(len(valid_d) - 1, 1)

    return PredictionResult(
        status        = status,
        plant_name    = plant_name,
        disease_name  = disease_name,
        conf_plant    = float(np.clip(0.7 + mean_g * 0.3, 0.5, 0.99)),
        conf_disease  = conf_d,
        sigma_disease = sigma,
        ae_score      = ae_score,
        ae_threshold  = cfg.ae_threshold,
        probs_disease = dummy_probs,
        mc_passes     = T,
        is_demo       = True,
    )