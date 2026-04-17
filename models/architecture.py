"""
models/architecture.py
Définitions des architectures : CNN Hiérarchique et Autoencodeur Conv.
Reproduit fidèlement les classes du notebook d'entraînement.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


class HierarchicalCNN(nn.Module):
    """
    CNN à deux têtes pour classification hiérarchique.

    Tête 1 -> Plante  (Tomate / Maïs)
    Tête 2 -> Maladie conditionnée à la plante prédite
              (masquage biologique à l'inférence)
    """

    def __init__(self, n_plants: int, n_diseases: int,
                 plant_to_disease_indices: dict,
                 encoder_path: str | None = None):
        super().__init__()
        self.n_plants   = n_plants
        self.n_diseases = n_diseases

        # Masque binaire [n_plants, n_diseases]
        mask = torch.zeros(n_plants, n_diseases)
        for pidx, didxs in plant_to_disease_indices.items():
            for didx in didxs:
                mask[int(pidx), int(didx)] = 1.0
        self.register_buffer("disease_mask", mask)

        # Backbone EfficientNet-B0
        bb = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.enc_dim  = bb.classifier[1].in_features   # 1280
        bb.classifier = nn.Identity()
        self.backbone = bb

        # Charger les poids si fournis
        if encoder_path:
            try:
                ckpt = torch.load(encoder_path, map_location="cpu", weights_only=False)
                sd   = ckpt.get("state_dict", ckpt)
                missing, unexpected = self.backbone.load_state_dict(sd, strict=False)
            except Exception:
                pass   # On continue sans poids pré-entraînés

        # Tête plante
        self.head_plant = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(self.enc_dim, 256), nn.ReLU(True),
            nn.Dropout(0.3),
            nn.Linear(256, n_plants),
        )
        # Tête maladie
        self.head_disease = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(self.enc_dim, 512), nn.ReLU(True),
            nn.Dropout(0.3),
            nn.Linear(512, n_diseases),
        )

    def forward(self, x):
        feat = self.backbone(x)
        return self.head_plant(feat), self.head_disease(feat)

    @torch.no_grad()
    def predict(self, x):
        """
        Inférence hiérarchique masquée.
        Retourne : plant_idx, plant_conf, disease_idx, disease_conf, disease_logits_masked
        """
        lp, ld = self.forward(x)

        plant_probs = F.softmax(lp, dim=-1)
        plant_idx   = plant_probs.argmax(dim=-1)
        plant_conf  = plant_probs.max(dim=-1).values

        plant_mask  = self.disease_mask[plant_idx]
        ld_masked   = ld.masked_fill(plant_mask == 0, float("-inf"))
        dis_probs   = F.softmax(ld_masked, dim=-1)
        dis_idx     = dis_probs.argmax(dim=-1)
        dis_conf    = dis_probs.max(dim=-1).values

        return plant_idx, plant_conf, dis_idx, dis_conf, ld_masked


class ConvAE(nn.Module):
    """
    Autoencodeur convolutif entraîné sur images saines uniquement.
    Le score MSE de reconstruction sert de score d'anomalie.
    """

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32),  nn.ReLU(True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def anomaly_score(self, x):
        with torch.no_grad():
            return F.mse_loss(self(x), x, reduction="none").mean(dim=[1, 2, 3])