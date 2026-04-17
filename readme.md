# AgriPreview — Detection Hierarchique des Maladies des Plantes

**M1 SDD — Projet IA — ENS Yaounde 1**
Etoundi Elihu & Ngatchangeu Siewel Neil

---

## Structure du projet

```
agripreview/
│
├── app.py                          # Point d'entree principal
│
├── models/
│   ├── __init__.py
│   ├── architecture.py             # Definitions HierarchicalCNN + ConvAE
│   ├── loader.py                   # Chargement et cache des modeles
│   ├── deployment_config.json      # Config de deploiement (mappings, seuils)
│   ├── hierachical_cnn_best.pt     # [A placer ici] Poids CNN entraine
│   └── autoencoder_final.pt        # [A placer ici] Poids Autoencodeur entraine
│
├── utils/
│   ├── __init__.py
│   ├── inference.py                # Pipeline inference complet (MC Dropout, decision)
│   └── gradcam.py                  # Implementation Grad-CAM
│
├── components/
│   ├── __init__.py
│   ├── style.py                    # CSS global et constantes de design
│   ├── sidebar.py                  # Barre de navigation + statut modeles
│   ├── widgets.py                  # Composants UI reutilisables
│   ├── page_about.py               # Page "A propos du projet"
│   └── page_inference.py           # Page "Tester le modele"
│
├── plots/                          # Graphiques generes par le notebook
│   └── *.png
│
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Ajout des modeles

Copier les fichiers `.pt` generes par le notebook dans `models/` :

```
models/hierachical_cnn_best.pt
models/autoencoder_final.pt
```

Le fichier `deployment_config.json` est deja present.

## Lancement

```bash
streamlit run app.py
```

## Ajout des graphiques EDA

Copier les `.png` generes par le notebook dans `plots/` :

```
plots/eda_distribution.png
plots/eda_global_overview.png
plots/simclr_loss.png
plots/clf_curves.png
plots/cm_plant.png
plots/cm_disease.png
plots/f1_per_class.png
plots/ae_scores.png
plots/gradcam_examples.png
plots/dashboard_final.png
...
```

## Fonctionnement de l'inference

Quand les modeles `.pt` sont presents :
1. L'image est transformee (resize 224x224, normalisation ImageNet)
2. **CNN Hierarchique** predit la plante (tete 1) et la maladie masquee (tete 2)
3. **Monte Carlo Dropout** (T passes) estime l'incertitude sigma
4. **Autoencodeur** calcule le score MSE de reconstruction
5. **Table de decision** combine AE score et sigma pour le statut final
6. **Grad-CAM** visualise les zones decisives de la prediction

Sans les modeles : mode demonstration (heuristique colorimetrique).