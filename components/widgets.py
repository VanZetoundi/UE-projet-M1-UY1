"""
components/widgets.py
Composants visuels réutilisables (KPI, cards, result box, barres de conf., etc.)
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from components.style import STATUS_CONFIG


# ── Helpers ─────────────────────────────────────────────────────────────────

def section_label(text: str):
    st.markdown(
        f'<div class="ag-label">{text}</div>',
        unsafe_allow_html=True
    )


def divider():
    st.markdown('<div class="ag-divider"></div>', unsafe_allow_html=True)


def kpi_grid(items: list[tuple[str, str]]):
    """items = [(label, value), ...]"""
    cells = "".join(
        f'<div class="kpi-cell">'
        f'<div class="kpi-val">{val}</div>'
        f'<div class="kpi-lbl">{lbl}</div>'
        f'</div>'
        for lbl, val in items
    )
    st.markdown(
        f'<div class="kpi-grid">{cells}</div>',
        unsafe_allow_html=True
    )


def card(content_html: str, dark: bool = False):
    cls = "ag-card-dark" if dark else "ag-card"
    st.markdown(f'<div class="{cls}">{content_html}</div>',
                unsafe_allow_html=True)


def accent_card(content_html: str):
    st.markdown(f'<div class="ag-card-accent">{content_html}</div>',
                unsafe_allow_html=True)


def confidence_bar(value: float, label: str = "Confiance"):
    pct = int(value * 100)
    st.markdown(f"""
    <div style="margin-bottom:12px;">
        <div style="display:flex;justify-content:space-between;
                    font-size:11px;font-weight:600;letter-spacing:0.5px;
                    margin-bottom:4px;">
            <span>{label}</span>
            <span style="font-family:'DM Mono',monospace;">{pct}%</span>
        </div>
        <div class="conf-bar-bg">
            <div class="conf-bar-fill" style="width:{pct}%;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def metrics_table(rows: list[tuple[str, str]]):
    rows_html = "".join(
        f"<tr><td class='col-key'>{k}</td><td class='col-val'>{v}</td></tr>"
        for k, v in rows
    )
    st.markdown(
        f"<table class='metrics-table'>{rows_html}</table>",
        unsafe_allow_html=True
    )


# ── Result box ────────────────────────────────────────────────────────────────

def result_box(result):
    """
    Affiche le diagnostic principal avec statut visuel.
    `result` est un objet PredictionResult.
    """
    cfg_s = STATUS_CONFIG.get(result.status, STATUS_CONFIG["ANOMALIE"])
    cls   = cfg_s["cls"]
    label = cfg_s["label"]
    color = cfg_s["color"]

    demo_badge = ""
    if result.is_demo:
        demo_badge = (
            '<span style="font-size:9px;font-weight:700;letter-spacing:1.5px;'
            'text-transform:uppercase;background:#eeeeee;color:#555;'
            'padding:2px 8px;margin-left:10px;">MODE DEMO</span>'
        )

    st.markdown(f"""
    <div class="{cls}" style="margin-bottom:18px;">
        <div class="res-title" style="color:{color};">
            {label}{demo_badge}
        </div>
        <div class="res-detail">
            <strong>Plante :</strong> {result.plant_name}<br>
            <strong>Maladie :</strong> {result.disease_name.replace("_", " ")}<br>
        </div>
    </div>
    """, unsafe_allow_html=True)

    confidence_bar(result.conf_disease, "Confiance maladie")
    confidence_bar(result.conf_plant,   "Confiance plante")

    metrics_table([
        ("Score anomalie (AE)",  f"{result.ae_score:.5f}  {'> seuil' if result.ae_score > result.ae_threshold else '< seuil'}"),
        ("Seuil AE (p95)",       f"{result.ae_threshold:.5f}"),
        ("Incertitude MC (sigma)",f"{result.sigma_disease:.4f}"),
        ("Passes MC Dropout (T)", str(result.mc_passes)),
        ("Statut final",          result.status),
    ])


# ── Probability chart ─────────────────────────────────────────────────────────

def top_k_probs_chart(probs: np.ndarray, idx2disease: dict,
                       k: int = 8, title: str = "Top maladies candidates"):
    """
    Graphique horizontal des k maladies les plus probables.
    Retourne une figure Matplotlib.
    """
    top_k  = np.argsort(probs)[::-1][:k]
    values = probs[top_k] * 100
    labels = [idx2disease.get(str(i), f"D{i}").replace("_", " ")[:26]
              for i in top_k]

    fig, ax = plt.subplots(figsize=(7, max(3, k * 0.45)))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    colors = ["#111111"] + ["#555555"] * (k - 1)
    bars   = ax.barh(range(k)[::-1], values, color=colors,
                     edgecolor="white", linewidth=0.4, height=0.6)

    ax.set_yticks(range(k)[::-1])
    ax.set_yticklabels(labels, fontsize=9, fontfamily="monospace")
    ax.set_xlabel("Probabilite (%)", fontsize=9, labelpad=8)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=10, loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)
    ax.set_xlim(0, 105)
    ax.grid(axis="x", linestyle="--", alpha=0.25, color="#cccccc")

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=8.5,
                fontfamily="monospace", color="#333333")

    plt.tight_layout()
    return fig


# ── Image display ─────────────────────────────────────────────────────────────

def show_image(pil_image, caption: str = "", width: int | None = None):
    st.image(pil_image, caption=caption, use_column_width=(width is None))


# ── Plot display helper ───────────────────────────────────────────────────────

def show_plot_or_placeholder(path, caption: str = "", placeholder_text: str = ""):
    from pathlib import Path
    p = Path(path)
    if p.exists():
        st.image(str(p), caption=caption, use_column_width=True)
    elif placeholder_text:
        st.markdown(f"""
        <div style="background:#f7f7f7; border:1.5px dashed #cccccc;
                    padding:24px; text-align:center; font-size:11px;
                    color:#999999; letter-spacing:0.5px;">
            {placeholder_text}
        </div>
        """, unsafe_allow_html=True)