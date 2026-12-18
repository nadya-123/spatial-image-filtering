import cv2
import streamlit as st


BORDER = cv2.BORDER_REPLICATE

PAGE_TITLE = "Atelier de filtrage spatial"
PAGE_ICON = "🔬"

PAGE_CSS = """
<style>
.block-container {padding-top: 1.2rem; max-width: 1400px;}
.banner {background: linear-gradient(120deg,#12263F 0%,#1C4E5E 100%); color: #fff;
         padding: 22px 28px; border-radius: 8px; margin-bottom: 18px;}
.banner h1 {margin: 0; font-size: 1.75rem; font-weight: 600; color: #fff;}
.banner p {margin: 4px 0 0; opacity: .85; font-size: .95rem;}
div[data-testid="stMetric"] {border-left: 3px solid #1C8C8C; padding: 4px 0 4px 12px;
                             background: rgba(128,128,128,.07); border-radius: 4px;}
.theory code {font-size: .9em;}
</style>
<div class="banner">
  <h1>Atelier de filtrage spatial</h1>
  <p>Traitement d’image et vision par ordinateur · Lissage (moyenne, gaussien) et détection de contours (Laplacien, Sobel)</p>
</div>
"""


def configure_page() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout="wide",
    )
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
