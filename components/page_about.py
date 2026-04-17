"""
components/page_about.py
Page "A propos du projet" : architecture, données, résultats, difficultés.
"""

import streamlit as st
from components.widgets import (
    section_label, kpi_grid, card, accent_card, divider, show_plot_or_placeholder
)


def render_about():

    st.markdown("""
    <h1>Detection Hierarchique des Maladies des Plantes</h1>
    <p style="color:#555555; font-size:14px; margin:4px 0 6px 0; line-height:1.6;">
        Pipeline complet &mdash; EDA &rarr; SimCLR &rarr; CNN Hierarchique
        &rarr; Autoencodeur &rarr; Evaluation
    </p>
    <div class="ag-divider"></div>
    """, unsafe_allow_html=True)

    kpi_grid([
        ("Images totales",   "~89 000"),
        ("Classes retenues", "37"),
        ("Plantes",          "2"),
        ("Acc. maladie",     "93.94%"),
        ("F1 Macro",         "90.30%"),
        ("Acc. plante",      "99.81%"),
    ])

    tabs = st.tabs([
        "Projet et Architecture",
        "Donnees",
        "Entrainements et Resultats",
        "Difficultes rencontrees",
    ])

    with tabs[0]:
        _tab_architecture()

    with tabs[1]:
        _tab_data()

    with tabs[2]:
        _tab_results()

    with tabs[3]:
        _tab_difficulties()


# ── Tab : Architecture ────────────────────────────────────────────────────────

def _tab_architecture():
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        section_label("Contexte et Objectif")
        card("""
        <p style="font-size:13px; line-height:1.75; margin:0;">
        Ce projet de Master 1 en <strong>Science des Donnees et Decision (SDD)</strong>
        vise a construire un systeme de detection automatique des maladies des plantes
        pour le contexte agricole africain. Le dataset <strong>TOM24</strong> regroupe
        environ <strong>89 000 images</strong> sur les cultures de
        <strong>tomate et mais</strong> : maladies fongiques, bacteriennes, virales,
        carences minerales et ravageurs.
        </p>
        <p style="font-size:13px; line-height:1.75; margin:12px 0 0 0;">
        La contribution repose sur <strong>six modules complementaires</strong>
        qui rendent le systeme credible et utile sur le terrain.
        </p>
        """)

        section_label("Resultats pipeline (400 images)")
        st.markdown("""
        <table style="width:100%;border-collapse:collapse;font-size:12px;">
        <thead><tr style="border-bottom:2px solid #111;">
            <th style="text-align:left;padding:6px 8px;">Statut</th>
            <th style="padding:6px 8px;">N</th>
            <th style="padding:6px 8px;">Acc. maladie</th>
        </tr></thead>
        <tbody>
        <tr><td style="padding:5px 8px;">Sain</td>
            <td style="padding:5px 8px;text-align:center;">297 (74.2%)</td>
            <td style="padding:5px 8px;text-align:center;font-weight:600;">93.3%</td></tr>
        <tr style="background:#f9f9f9;">
            <td style="padding:5px 8px;">Maladie</td>
            <td style="padding:5px 8px;text-align:center;">67 (16.8%)</td>
            <td style="padding:5px 8px;text-align:center;font-weight:600;">98.5%</td></tr>
        <tr><td style="padding:5px 8px;">Anomalie</td>
            <td style="padding:5px 8px;text-align:center;">27 (6.8%)</td>
            <td style="padding:5px 8px;text-align:center;font-weight:600;">81.5%</td></tr>
        <tr style="background:#f9f9f9;">
            <td style="padding:5px 8px;">Inexploitable</td>
            <td style="padding:5px 8px;text-align:center;">9 (2.2%)</td>
            <td style="padding:5px 8px;text-align:center;font-weight:600;">77.8%</td></tr>
        </tbody>
        </table>
        """, unsafe_allow_html=True)

    with col2:
        section_label("Architecture du systeme")
        st.markdown("""
        <div class="ag-card" style="font-family:'DM Mono',monospace;font-size:11.5px;
                    line-height:2;color:#111111;white-space:pre;">Photo
  |
  +-- Autoencodeur Conv. ---------> Score anomalie
  |                                        |
  +-- CNN Hierarchique (SimCLR)            |
        |                                  |
        +-- Tete 1 : Plante         <------+
        |   (Tomate / Mais)              Pipeline
        |                             de decision
        +-- Tete 2 : Maladie        <------+
            (conditionnee plante)          |
            ex: (Tomate, Late Blight)      v
                (Mais, Common Rust)
                                  MC Dropout --> Incertitude sigma
                                  Grad-CAM   --> Heatmap explicative
        </div>
        """, unsafe_allow_html=True)

        show_plot_or_placeholder(
            "plots/architecture.png",
            caption="Architecture complete du systeme",
            placeholder_text="architecture.png — a placer dans plots/"
        )

    st.divider()
    section_label("Les six contributions scientifiques")

    modules = [
        ("1 — SimCLR",
         "Pre-entraine EfficientNet-B0 sur 89k images sans labels. "
         "NT-Xent Loss avec tau=0.5, 30 epochs. Representations specialisees "
         "sur textures de maladies, superieures au transfer learning classique."),
        ("2 — CNN Hierarchique",
         "Deux tetes : Tete 1 -> Plante (99.81%), Tete 2 -> Maladie specifique. "
         "Masquage biologique : impossible de predire 'Late Blight Tomate' "
         "sur une image de Mais."),
        ("3 — Focal Loss",
         "FL(pt) = -(1-pt)^g * log(pt), gamma=2. Corrige le desequilibre "
         "entre 37 classes. Poids loss : 30% plante + 70% maladie. "
         "WeightedRandomSampler complementaire."),
        ("4 — Autoencodeur Conv.",
         "Entraine uniquement sur 3 790 images saines. Score MSE de "
         "reconstruction comme indicateur d'anomalie. Seuil p95 = 0.00313. "
         "AUC ROC = 0.683."),
        ("5 — Monte Carlo Dropout",
         "T=20 passes forward avec Dropout actif a l'inference. Quantifie "
         "l'incertitude epistemique (sigma). Distingue 'plante anormale' "
         "de 'photo inexploitable'."),
        ("6 — Grad-CAM",
         "L = ReLU(sum_k alpha_k * A_k). Visualise les zones decisives "
         "de l'image sans annotation supplementaire. Outil d'explication "
         "pour l'agriculteur."),
    ]

    cols = st.columns(3)
    for i, (title, desc) in enumerate(modules):
        with cols[i % 3]:
            accent_card(f"""
            <div style="font-weight:700;font-size:12px;margin-bottom:8px;">
                {title}
            </div>
            <p style="font-size:12px;color:#555555;line-height:1.7;margin:0;">
                {desc}
            </p>
            """)


# ── Tab : Données ─────────────────────────────────────────────────────────────

def _tab_data():
    section_label("Sources de donnees")
    card("""
    <p style="font-size:13px;line-height:1.75;margin:0;">
    Les donnees proviennent de la fusion de plusieurs sources complementaires :
    <strong>TOM24</strong> (dataset principal, ~89 000 images, tomate et mais)
    et des sources en ligne d'instituts agronomiques d'Afrique subsaharienne
    pour enrichir les classes sous-representees.
    </p>
    <p style="font-size:13px;line-height:1.75;margin:10px 0 0 0;color:#555;">
    Cultures : <strong>Tomate</strong> (Solanum lycopersicum)
    et <strong>Mais</strong> (Zea mays).
    Split stratifie 70/15/15 : 30 244 / 6 481 / 6 482 images.
    </p>
    """)

    st.divider()
    section_label("Distribution des classes")
    col1, col2 = st.columns(2)
    with col1:
        show_plot_or_placeholder(
            "plots/eda_distribution.png",
            "Distribution par classe — rouge = supprimee (< 100 images)",
            "eda_distribution.png — a placer dans plots/"
        )
    with col2:
        show_plot_or_placeholder(
            "plots/eda_global_overview.png",
            "Vue globale EDA",
            "eda_global_overview.png — a placer dans plots/"
        )

    st.divider()
    section_label("Galerie d'exemples")
    col1, col2 = st.columns(2)
    with col1:
        show_plot_or_placeholder(
            "plots/eda_gallery_maize_disease.png",
            "Galerie Mais",
            "eda_gallery_maize_disease.png — a placer dans plots/"
        )
    with col2:
        show_plot_or_placeholder(
            "plots/eda_gallery_tomato_disease.png",
            "Galerie Tomate",
            "eda_gallery_tomato_disease.png — a placer dans plots/"
        )

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        section_label("Desequilibre et strategies")
        card("""
        <ul style="font-size:13px;line-height:2;margin:0;padding-left:18px;">
            <li><strong>Focal Loss (gamma=2)</strong> — reduit le poids des exemples faciles</li>
            <li><strong>WeightedRandomSampler</strong> — surcharge les classes minoritaires</li>
            <li><strong>Augmentation train</strong> — flip H/V, rotation +-30, ColorJitter,
                GaussianBlur, RandomCrop</li>
            <li><strong>Seuil minimal</strong> — 100 images par classe conservees</li>
        </ul>
        """)
    with col2:
        section_label("Chiffres cles")
        st.markdown("""
        <table style="width:100%;border-collapse:collapse;font-size:12px;">
        <tr><td style="padding:7px 10px;color:#666;">Classes initiales</td>
            <td style="padding:7px 10px;font-weight:600;font-family:'DM Mono',monospace;">40+</td></tr>
        <tr style="background:#f9f9f9;">
            <td style="padding:7px 10px;color:#666;">Classes conservees</td>
            <td style="padding:7px 10px;font-weight:600;font-family:'DM Mono',monospace;">37</td></tr>
        <tr><td style="padding:7px 10px;color:#666;">Images totales retenues</td>
            <td style="padding:7px 10px;font-weight:600;font-family:'DM Mono',monospace;">43 207</td></tr>
        <tr style="background:#f9f9f9;">
            <td style="padding:7px 10px;color:#666;">Classes saines (AE)</td>
            <td style="padding:7px 10px;font-weight:600;font-family:'DM Mono',monospace;">3 790 images</td></tr>
        </table>
        """, unsafe_allow_html=True)


# ── Tab : Résultats ───────────────────────────────────────────────────────────

def _tab_results():
    kpi_grid([
        ("Acc. plante (test)", "99.81%"),
        ("Acc. maladie (test)", "93.94%"),
        ("F1 Macro",            "90.30%"),
        ("F1 Weighted",         "93.39%"),
        ("AE AUC ROC",          "0.683"),
        ("N test",              "6 482"),
    ])

    inner = st.tabs(["SimCLR", "CNN Hierarchique", "Autoencodeur", "Grad-CAM et MC Dropout"])

    with inner[0]:
        col1, col2 = st.columns([1.1, 1])
        with col1:
            section_label("Parametres SimCLR")
            _params_table([
                ("Architecture",  "EfficientNet-B0 + MLP Projection Head"),
                ("Dimensions",    "1280 -> 1280 -> 64"),
                ("Epochs",        "30"),
                ("Batch size",    "64"),
                ("Learning rate", "3e-4 (Adam)"),
                ("Temperature",   "0.5"),
                ("Scheduler",     "CosineAnnealingLR"),
                ("Loss",          "NT-Xent (InfoNCE)"),
                ("Freeze partiel","4 premieres couches gelees"),
            ])
        with col2:
            show_plot_or_placeholder("plots/simclr_loss.png",
                                     "NT-Xent Loss — SimCLR",
                                     "simclr_loss.png — a placer dans plots/")

    with inner[1]:
        col1, col2 = st.columns([1, 1])
        with col1:
            section_label("Parametres CNN")
            _params_table([
                ("Backbone",       "EfficientNet-B0 (poids SimCLR)"),
                ("Tete 1",         "2 classes — Tomate / Mais"),
                ("Tete 2",         "37 classes avec masquage biologique"),
                ("Epochs",         "25"),
                ("Batch size",     "64"),
                ("Learning rate",  "1e-4 (AdamW)"),
                ("Loss",           "Focal Loss (gamma=2) hierarchique"),
                ("Poids loss",     "w_plant=0.3, w_disease=0.7"),
                ("Img size",       "224 x 224"),
            ])
        with col2:
            show_plot_or_placeholder("plots/clf_curves.png",
                                     "Courbes apprentissage CNN",
                                     "clf_curves.png — a placer dans plots/")

        col1, col2 = st.columns(2)
        with col1:
            show_plot_or_placeholder("plots/cm_plant.png",
                                     "Matrice confusion — Plante",
                                     "cm_plant.png — a placer dans plots/")
        with col2:
            show_plot_or_placeholder("plots/cm_disease.png",
                                     "Matrice confusion — Maladie",
                                     "cm_disease.png — a placer dans plots/")

        show_plot_or_placeholder("plots/f1_per_class.png",
                                 "F1-score par classe maladie",
                                 "f1_per_class.png — a placer dans plots/")

    with inner[2]:
        col1, col2 = st.columns([1.1, 1])
        with col1:
            section_label("Parametres Autoencodeur")
            _params_table([
                ("Architecture",     "Conv AE — 464 739 parametres"),
                ("Encodeur",         "4 blocs Conv -> BN -> ReLU (stride 2)"),
                ("Decodeur",         "4 blocs ConvTranspose -> BN -> ReLU"),
                ("Donnees train",    "3 790 images saines uniquement"),
                ("Img size",         "128 x 128"),
                ("Epochs",           "30"),
                ("Loss",             "MSE"),
                ("MSE saines",       "0.00146 +/- 0.00099"),
                ("MSE malades",      "0.00208 +/- 0.00127"),
                ("Seuil p95",        "0.00313"),
                ("AUC ROC",          "0.683"),
            ])
        with col2:
            show_plot_or_placeholder("plots/ae_scores.png",
                                     "Distributions scores MSE + ROC",
                                     "ae_scores.png — a placer dans plots/")

        col1, col2 = st.columns(2)
        with col1:
            show_plot_or_placeholder("plots/ae_recon_SAINES.png",
                                     "Reconstructions — plantes saines",
                                     "ae_recon_SAINES.png — a placer dans plots/")
        with col2:
            show_plot_or_placeholder("plots/ae_recon_MALADES.png",
                                     "Reconstructions — plantes malades",
                                     "ae_recon_MALADES.png — a placer dans plots/")

    with inner[3]:
        col1, col2 = st.columns(2)
        with col1:
            section_label("Grad-CAM")
            card("""
            <p style="font-size:13px;line-height:1.75;margin:0;">
            <strong>Formule :</strong> L = ReLU(sum_k alpha_k * A_k)<br>
            alpha_k = (1/Z) sum_ij dY^c / dA^k_ij<br><br>
            Couche cible : derniere couche SiLU d'EfficientNet-B0.
            Aucune annotation supplementaire requise.
            </p>
            """)
            show_plot_or_placeholder("plots/gradcam_examples.png",
                                     "Grad-CAM sur le test set",
                                     "gradcam_examples.png — a placer dans plots/")

        with col2:
            section_label("Monte Carlo Dropout")
            card("""
            <p style="font-size:13px;line-height:1.75;margin:0;">
            <strong>T = 20 passes</strong> forward avec Dropout actif.<br>
            <strong>sigma &lt; 0.05</strong> : prediction fiable<br>
            <strong>0.05 &le; sigma &lt; 0.15</strong> : incertain<br>
            <strong>sigma &ge; 0.15</strong> : photo inexploitable
            </p>
            """)

# ── Tab : Difficultés ─────────────────────────────────────────────────────────

def _tab_difficulties():
    section_label("Contraintes et defis rencontres")

    difficulties = [
        ("Puissance de calcul limitee",
         "Google Colab et Kaggle imposent des limitations severes : GPU T4 gratuit "
         "(16 Go), sessions qui expirent apres 12h. Le pre-entrainement SimCLR sur "
         "89k images et l'evaluation MC Dropout (20 passes x 6 482 images) "
         "representent des dizaines d'heures de calcul."),
        ("Expiration des sessions",
         "Les sessions Colab expirent aleatoirement, interrompant l'entrainement. "
         "Strategie : sauvegardes de checkpoints toutes les 5 epochs sur Google Drive, "
         "et reprise manuelle. Cela a multiplie le temps de developpement reel."),
        ("Gestion memoire GPU",
         "Le chargement simultane du CNN hierarchique et de l'autoencodeur provoque "
         "des OOM (Out Of Memory) sur les GPU gratuits. Solution : evaluation "
         "sequentielle et reduction du batch size a l'inference."),
        ("Desequilibre des classes",
         "Certaines classes rares comptent moins de 200 images contre 3 500+ pour "
         "les majoritaires. Sans Focal Loss et WeightedRandomSampler, le modele "
         "ignore completement les classes minoritaires (F1 = 0%)."),
        ("Compatibilite PyTorch / SiLU inplace",
         "Grad-CAM necessite des hooks backward incompatibles avec les activations "
         "SiLU inplace d'EfficientNet-B0. Correction : desactivation du mode inplace "
         "sur tous les modules avant calcul du gradient."),
    ]

    for title, desc in difficulties:
        accent_card(f"""
        <div style="font-weight:700;font-size:13px;margin-bottom:8px;">{title}</div>
        <p style="font-size:12px;color:#555555;line-height:1.7;margin:0;">{desc}</p>
        """)

    st.divider()
    section_label("Perspectives d'amelioration")
    card("""
    <ul style="font-size:13px;line-height:2;margin:0;padding-left:18px;">
        <li><strong>GPU cloud</strong> (Vast.ai, RunPod) — entrainement complet en 6-8h
            au lieu de semaines fragmentees.</li>
        <li><strong>SimCLR 100+ epochs</strong> — la representation contrastive gagne
            encore avec le temps de calcul.</li>
        <li><strong>Export TFLite / ONNX optimise</strong> — deploiement mobile
            hors connexion sur telephones des agriculteurs.</li>
        <li><strong>Interface multilingue</strong> — francais, anglais, langues locales
            (Ewondo, Bamileke, Haoussa).</li>
        <li><strong>Donnees temporelles</strong> — sequences d'images datees pour
            modeliser la progression des maladies.</li>
    </ul>
    """)


# ── Helper ────────────────────────────────────────────────────────────────────

def _params_table(rows: list[tuple[str, str]]):
    rows_html = "".join(
        f"<tr {style}>"
        f"<td style='padding:6px 10px;color:#666;font-size:12px;'>{k}</td>"
        f"<td style='padding:6px 10px;font-weight:600;font-size:12px;"
        f"font-family:DM Mono,monospace;'>{v}</td></tr>"
        for i, (k, v) in enumerate(rows)
        for style in [('style="background:#f9f9f9;"' if i % 2 else '')]
    )
    st.markdown(
        f"<table style='width:100%;border-collapse:collapse;border:1.5px solid #e0e0e0;'>"
        f"{rows_html}</table>",
        unsafe_allow_html=True
    )