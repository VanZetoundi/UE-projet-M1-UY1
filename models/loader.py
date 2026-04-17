"""
models/loader.py
Chargement, mise en cache et vérification des modèles.
Gère le CNN Hiérarchique, l'Autoencodeur et la config de déploiement.
"""

import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import torch
import streamlit as st

from models.architecture import HierarchicalCNN, ConvAE


# Chemins par défaut (relatifs à la racine de l'app)
MODEL_DIR   = Path("models")
CNN_PATH    = MODEL_DIR / "hierachical_cnn_best.pt"
AE_PATH     = MODEL_DIR / "autoencoder_final.pt"
CFG_PATH    = MODEL_DIR / "deployment_config.json"


@dataclass
class DeployConfig:
    n_plants: int                       = 2
    n_diseases: int                     = 37
    img_size_cnn: int                   = 224
    img_size_ae: int                    = 128
    mean: list                          = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list                           = field(default_factory=lambda: [0.229, 0.224, 0.225])
    idx2plant: dict                     = field(default_factory=dict)
    idx2disease: dict                   = field(default_factory=dict)
    plant_to_disease_indices: dict      = field(default_factory=dict)
    ae_threshold: float                 = 0.00313
    mcd_passes: int                     = 20
    mcd_sigma_reliable: float           = 0.05
    mcd_sigma_uncertain: float          = 0.15

    @classmethod
    def from_json(cls, path: Path) -> "DeployConfig":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            n_plants                = data["n_plants"],
            n_diseases              = data["n_diseases"],
            img_size_cnn            = data["img_size_cnn"],
            img_size_ae             = data["img_size_ae"],
            mean                    = data["mean"],
            std                     = data["std"],
            idx2plant               = data["idx2plant"],
            idx2disease             = data["idx2disease"],
            plant_to_disease_indices= data["plant_to_disease_indices"],
            ae_threshold            = data["ae_threshold"],
            mcd_passes              = data["mcd_passes"],
            mcd_sigma_reliable      = data["mcd_sigma_reliable"],
            mcd_sigma_uncertain     = data["mcd_sigma_uncertain"],
        )

    def plant_name(self, idx: int) -> str:
        return self.idx2plant.get(str(idx), f"Plant_{idx}")

    def disease_name(self, idx: int) -> str:
        return self.idx2disease.get(str(idx), f"Disease_{idx}")


@dataclass
class LoadedModels:
    cnn: Optional[HierarchicalCNN] = None
    ae:  Optional[ConvAE]          = None
    cfg: Optional[DeployConfig]    = None
    device: str                    = "cpu"
    cnn_available: bool            = False
    ae_available: bool             = False
    cfg_available: bool            = False

    @property
    def fully_loaded(self) -> bool:
        return self.cnn_available and self.ae_available and self.cfg_available


@st.cache_resource(show_spinner=False)
def load_all_models() -> LoadedModels:
    """
    Charge les modèles une seule fois (mise en cache Streamlit).
    Retourne un objet LoadedModels avec les statuts de disponibilité.
    """
    result = LoadedModels()
    result.device = "cuda" if torch.cuda.is_available() else "cpu"

    # Config
    if CFG_PATH.exists():
        try:
            result.cfg           = DeployConfig.from_json(CFG_PATH)
            result.cfg_available = True
        except Exception as e:
            st.warning(f"Impossible de charger la config : {e}")
            result.cfg = DeployConfig()
    else:
        result.cfg = DeployConfig()

    cfg = result.cfg

    # CNN Hiérarchique
    if CNN_PATH.exists():
        try:
            # Construire le mapping entier->liste d'entiers
            p2d = {int(k): [int(i) for i in v]
                   for k, v in cfg.plant_to_disease_indices.items()}

            cnn = HierarchicalCNN(
                n_plants                  = cfg.n_plants,
                n_diseases                = cfg.n_diseases,
                plant_to_disease_indices  = p2d,
            )
            ckpt = torch.load(CNN_PATH, map_location="cpu", weights_only=False)
            state = ckpt.get("model_state", ckpt)
            cnn.load_state_dict(state, strict=True)
            cnn.to(result.device)
            cnn.eval()
            result.cnn           = cnn
            result.cnn_available = True
        except Exception as e:
            st.error(f"Erreur chargement CNN : {e}")

    # Autoencodeur
    if AE_PATH.exists():
        try:
            ae = ConvAE()
            ckpt = torch.load(AE_PATH, map_location="cpu", weights_only=False)
            state = ckpt.get("model_state", ckpt)
            ae.load_state_dict(state, strict=True)
            ae.to(result.device)
            ae.eval()
            result.ae           = ae
            result.ae_available = True
        except Exception as e:
            st.error(f"Erreur chargement Autoencodeur : {e}")

    return result