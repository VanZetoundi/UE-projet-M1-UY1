"""
components/page_inference.py
Page "Tester le modele" :
  - Upload image
  - Inférence réelle (ou démo si modèles absents)
  - Affichage résultat, graphique top-k, Grad-CAM
"""

import io
import numpy as np
import streamlit as st
from PIL import Image

from models.loader import LoadedModels
from utils.inference import run_inference
from components.widgets import (
    section_label, kpi_grid, card, result_box,
    top_k_probs_chart, show_plot_or_placeholder, confidence_bar,
    metrics_table
)
from components.style import STATUS_CONFIG


def render_inference(models: LoadedModels):

    st.markdown("""
    <h1>Tester le modele de detection</h1>
    <p style="color:#555555; font-size:13px; margin:4px 0 6px 0;">
        Uploadez une image de feuille de tomate ou de mais
        pour obtenir un diagnostic automatique.
    </p>
    <div class="ag-divider"></div>
    """, unsafe_allow_html=True)

    # Bandeau statut modeles
    _model_status_banner(models)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # Layout principal
    col_left, col_right = st.columns([1, 1.4], gap="large")

    with col_left:
        section_label("Image a analyser")
        uploaded = st.file_uploader(
            "Choisir une image",
            type=["jpg", "jpeg", "png", "webp"],
            help="JPG, PNG, WEBP. Taille recommandee : 224x224 px minimum.",
            label_visibility="collapsed",
        )

        pil_image = None
        if uploaded:
            pil_image = Image.open(uploaded).convert("RGB")
            st.image(pil_image, caption=f"{uploaded.name}", use_column_width=True)
            w, h = pil_image.size
            st.markdown(
                f'<span style="font-size:10px;color:#888;font-family:monospace;">'
                f'{w} x {h} px</span>',
                unsafe_allow_html=True
            )

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        section_label("Parametres d'inference")

        n_passes = st.slider(
            "Passes Monte Carlo Dropout (T)",
            min_value=5, max_value=50, value=20, step=5,
            help="Plus T est eleve, plus l'estimation d'incertitude est precise."
        )
        show_gradcam = st.checkbox(
            "Calculer et afficher la carte Grad-CAM",
            value=True,
            help="Necessite les modeles .pt charges. Ajoute ~2s de calcul."
        )

        run_btn = st.button(
            "Lancer l'analyse",
            disabled=(pil_image is None),
        )

    with col_right:
        section_label("Diagnostic")

        if pil_image is None:
            _empty_state()
        elif run_btn or True:
            # Lancer l'inference
            with st.spinner("Analyse en cours..."):
                result = run_inference(pil_image, models, mc_passes=n_passes)

            # Afficher le résultat
            result_box(result)

            # Graphique top-8 maladies
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            section_label("Distribution de probabilite (top 8)")
            fig = top_k_probs_chart(
                result.probs_disease,
                models.cfg.idx2disease,
                k=8,
            )
            st.pyplot(fig, use_container_width=True)

            # Grad-CAM
            if show_gradcam:
                st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
                section_label("Carte Grad-CAM")
                _render_gradcam(pil_image, models, result)

    # Table de decision
    st.divider()
    _decision_table(models)

    # Classes disponibles
    st.divider()
    _disease_catalog(models)


# ── Sous-composants ──────────────────────────────────────────────────────────

def _model_status_banner(models: LoadedModels):
    if models.fully_loaded:
        st.markdown("""
        <div style="background:#111111;color:#ffffff;padding:10px 18px;
                    font-size:11px;font-weight:700;letter-spacing:1.5px;
                    text-transform:uppercase;margin-bottom:4px;">
            Inference reelle active — modeles charges
        </div>
        """, unsafe_allow_html=True)
    else:
        missing = []
        if not models.cnn_available: missing.append("hierachical_cnn_best.pt")
        if not models.ae_available:  missing.append("autoencoder_final.pt")
        if not models.cfg_available: missing.append("deployment_config.json")
        st.markdown(f"""
        <div style="background:#f5f5f5;border:1.5px solid #cccccc;
                    padding:12px 18px;font-size:12px;line-height:1.7;">
            <strong>Mode demonstration</strong> — fichiers manquants dans
            <code>models/</code> :
            <span style="font-family:'DM Mono',monospace;">
            {", ".join(missing)}
            </span><br>
            <span style="color:#888;font-size:11px;">
            Les resultats ci-dessous sont calcules par heuristique colorimetrique,
            ils ne representent pas les predictions du modele entraine.
            </span>
        </div>
        """, unsafe_allow_html=True)


def _empty_state():
    st.markdown("""
    <div style="border:1.5px dashed #cccccc;padding:50px 20px;
                text-align:center;background:#fafafa;">
        <div style="font-size:30px;margin-bottom:12px;">&#9632;</div>
        <p style="color:#888888;font-size:13px;margin:0;line-height:1.7;">
            Uploadez une image de feuille de tomate ou de mais<br>
            pour obtenir le diagnostic du modele.
        </p>
    </div>
    """, unsafe_allow_html=True)


def _render_gradcam(pil_image: Image.Image, models: LoadedModels, result):
    """Calcule et affiche Grad-CAM si le modele est disponible."""
    if not models.cnn_available:
        st.markdown("""
        <div style="background:#f7f7f7;border:1.5px dashed #cccccc;
                    padding:16px;font-size:11px;color:#888;text-align:center;">
            Grad-CAM disponible uniquement avec hierachical_cnn_best.pt charge.
        </div>
        """, unsafe_allow_html=True)
        return

    try:
        import torch
        import torchvision.transforms as T
        from utils.gradcam import GradCAM, build_gradcam_figure
        from utils.inference import build_transforms

        cnn_tf, _ = build_transforms(models.cfg)
        img_t = cnn_tf(pil_image.convert("RGB")).unsqueeze(0).to(models.device)

        target_layer = models.cnn.backbone.features[-1][-1]
        gradcam = GradCAM(models.cnn, target_layer)

        # Index de la maladie predite
        disease_idx_map = {
            v.replace("_", " "): int(k)
            for k, v in models.cfg.idx2disease.items()
        }
        disease_idx = next(
            (int(k) for k, v in models.cfg.idx2disease.items()
             if v == result.disease_name),
            None
        )

        cam, pred_d, conf = gradcam.compute(img_t, disease_class_idx=disease_idx)
        gradcam.remove()

        # Image numpy originale
        orig = np.array(pil_image.resize((224, 224))) / 255.0
        fig  = build_gradcam_figure(
            orig, cam,
            result.plant_name,
            result.disease_name.replace("_", " "),
            conf,
        )
        st.pyplot(fig, use_container_width=True)
        st.markdown(
            '<span style="font-size:10px;color:#888;">Zones sombres : neutres '
            '— zones claires/rouges : decisives pour la prediction</span>',
            unsafe_allow_html=True
        )

    except Exception as e:
        st.warning(f"Grad-CAM indisponible : {e}")


def _decision_table(models: LoadedModels):
    section_label("Table de decision finale")
    cfg = models.cfg
    rows = [
        (f"sigma > {cfg.mcd_sigma_uncertain}",
         "PHOTO INEXPLOITABLE — recommencer la prise de vue"),
        (f"AE > {cfg.ae_threshold:.5f} ET sigma > {cfg.mcd_sigma_reliable}",
         "ANOMALIE — inspecter la plante manuellement"),
        (f"AE > {cfg.ae_threshold:.5f} ET sigma <= {cfg.mcd_sigma_reliable}",
         "MALADIE — maladie identifiee avec confiance"),
        (f"AE <= {cfg.ae_threshold:.5f}",
         "SAIN — aucune maladie detectee"),
    ]
    rows_html = "".join(
        f"<tr {style}>"
        f"<td style='padding:8px 12px;font-family:DM Mono,monospace;font-size:11px;"
        f"color:#444;width:40%;'>{cond}</td>"
        f"<td style='padding:8px 12px;font-size:12px;font-weight:600;'>{outcome}</td></tr>"
        for i, (cond, outcome) in enumerate(rows)
        for style in [('style="background:#f9f9f9;"' if i % 2 else '')]
    )
    st.markdown(
        f"<table style='width:100%;border-collapse:collapse;"
        f"border:1.5px solid #111111;'><thead>"
        f"<tr style='background:#111111;color:#fff;'>"
        f"<th style='padding:9px 12px;text-align:left;font-size:10px;"
        f"letter-spacing:1.5px;'>CONDITION</th>"
        f"<th style='padding:9px 12px;text-align:left;font-size:10px;"
        f"letter-spacing:1.5px;'>RESULTAT</th></tr></thead>"
        f"<tbody>{rows_html}</tbody></table>",
        unsafe_allow_html=True
    )


def _disease_catalog(models: LoadedModels):
    section_label("Classes detectees par le modele")
    cfg = models.cfg

    # Grouper par plante
    col1, col2 = st.columns(2)
    for col, (plant_idx, plant_name) in zip([col1, col2],
                                             sorted(cfg.idx2plant.items())):
        disease_indices = cfg.plant_to_disease_indices.get(plant_idx, [])
        diseases_html = "".join(
            f"<div style='font-size:12px;padding:4px 0;"
            f"border-bottom:1px solid #eeeeee;color:#333;'>"
            f"{cfg.idx2disease.get(str(d), d).replace('_', ' ')}</div>"
            for d in sorted(disease_indices)
        )
        with col:
            card(f"""
            <div style="font-weight:700;font-size:13px;margin-bottom:12px;
                        padding-bottom:8px;border-bottom:2px solid #111111;">
                {plant_name} — {len(disease_indices)} classes
            </div>
            {diseases_html}
            """)