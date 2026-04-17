"""
app.py
Point d'entree principal — AgriPreview
Detection Hierarchique des Maladies des Plantes

Usage :
    streamlit run app.py
"""

import streamlit as st

# ── Config page (doit etre le premier appel Streamlit) ────────────────────────
st.set_page_config(
    page_title="AgriPreview — Detection Maladies Plantes",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Imports internes (apres set_page_config) ───────────────────────────────────
from components.style import GLOBAL_CSS
from components.sidebar import render_sidebar
from components.page_about import render_about
from components.page_inference import render_inference
from models.loader import load_all_models


def main():
    # Injecter le CSS global
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

    # Charger les modeles une seule fois (cache Streamlit)
    with st.spinner("Initialisation des modeles..."):
        models = load_all_models()

    # Sidebar + routing
    page = render_sidebar(models)

    if page == "A propos du projet":
        render_about()
    elif page == "Tester le modele":
        render_inference(models)


if __name__ == "__main__":
    main()