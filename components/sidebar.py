"""
components/sidebar.py
Barre latérale de navigation + indicateurs de statut des modèles.
"""

import streamlit as st
from models.loader import LoadedModels


def render_sidebar(models: LoadedModels) -> str:
    """
    Affiche la sidebar et retourne le nom de la page sélectionnée.
    """
    with st.sidebar:
        # En-tête
        st.markdown("""
        <div style="padding: 28px 20px 20px 20px; border-bottom: 2px solid #111111;">
            <div style="font-family:'Playfair Display',Georgia,serif;
                        font-size: 20px; font-weight: 800;
                        color: #111111; letter-spacing: -0.5px;">
                AgriPreview
            </div>
            <div style="font-size: 9px; font-weight: 700; color: #888888;
                        letter-spacing: 2px; text-transform: uppercase;
                        margin-top: 4px;">
                Detection des Maladies des Plantes — M1 SDD
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

        # Navigation
        st.markdown("""
        <div style="font-size:9px;font-weight:700;letter-spacing:2px;
                    text-transform:uppercase;color:#888;padding:0 20px;
                    margin-bottom:8px;">Navigation</div>
        """, unsafe_allow_html=True)

        page = st.radio(
            label="",
            options=["A propos du projet", "Tester le modele"],
            label_visibility="collapsed",
        )

        # Statut modèles
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:9px;font-weight:700;letter-spacing:2px;
                    text-transform:uppercase;color:#888;padding:0 20px;
                    margin-bottom:10px;">Statut Modeles</div>
        """, unsafe_allow_html=True)

        _status_row("CNN Hierarchique", models.cnn_available)
        _status_row("Autoencodeur",      models.ae_available)
        _status_row("Config deploiement", models.cfg_available)

        if not models.fully_loaded:
            st.markdown("""
            <div style="font-size:10px; color:#666666; padding: 12px 20px;
                        background:#f7f7f7; border-left:2px solid #aaaaaa;
                        margin: 12px 0; line-height:1.6;">
                Placer les fichiers <code>.pt</code> dans <code>models/</code>
                pour activer l'inference reelle.
            </div>
            """, unsafe_allow_html=True)

        # Pied de page
        st.markdown("""
        <div style="position:absolute; bottom:0; left:0; right:0;
                    padding:20px; border-top:1.5px solid #e0e0e0;
                    background:#fff;">
            <div style="font-size:18px; font-weight:600; color:#333;
                        line-height:1.9;">
                Etoundi Elihu <br>
                Ngatchangeu Siewel Neil
            </div>
            <div style="font-size:14px; color:#888888; letter-spacing:1px;
                        text-transform:uppercase; margin-top:4px;">
                Sous la Supervision de Dr Messi Thomas.
            </div>
        </div>
        """, unsafe_allow_html=True)

    return page


def _status_row(label: str, ok: bool):
    dot_color = "#111111" if ok else "#cccccc"
    text      = "Charge"  if ok else "Manquant"
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:8px;
                padding: 5px 20px; font-size:11px;">
        <div style="width:7px;height:7px;border-radius:50%;
                    background:{dot_color};flex-shrink:0;"></div>
        <span style="color:#333;font-weight:500;">{label}</span>
        <span style="color:#888;margin-left:auto;font-size:10px;">{text}</span>
    </div>
    """, unsafe_allow_html=True)