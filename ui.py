import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from config import BORDER
from processing import (
    LAP4,
    LAP8,
    SOBEL_X,
    SOBEL_Y,
    add_noise,
    conv_manual,
    gaussian_kernel,
    load_image,
    mean_kernel,
    to_gray,
    to_u8,
)


def sidebar_params() -> dict:
    with st.sidebar:
        st.header("Image")
        uploaded = st.file_uploader(
            "Importer une image",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        )
        st.caption("Sans fichier, une image de test est utilisée.")

        st.header("Dégradation")
        noise_kind = st.selectbox(
            "Type de bruit",
            ["Aucun", "Gaussien", "Sel et poivre"],
        )
        noise_amt = 0.0
        if noise_kind == "Gaussien":
            noise_amt = st.slider("Écart-type du bruit", 0, 80, 20)
        elif noise_kind == "Sel et poivre":
            noise_amt = st.slider("Pixels corrompus (%)", 0, 30, 5)

        st.header("Filtre")
        family = st.radio(
            "Famille",
            ["Passe-bas (lissage)", "Passe-haut (contours)"],
        )
        if family.startswith("Passe-bas"):
            fname = st.selectbox("Filtre", ["Moyenne", "Gaussien"])
        else:
            fname = st.selectbox(
                "Filtre",
                ["Laplacien 4-voisins", "Laplacien 8-voisins", "Sobel"],
            )

        ksize = 3
        sigma = 1.0
        mode = ""
        gain = 1.5
        alpha = 0.7
        thr = 0
        use_color = True
        if fname in ("Moyenne", "Gaussien"):
            ksize = st.select_slider(
                "Taille du noyau",
                options=[3, 5, 7, 9, 11, 15, 21],
                value=5,
            )
            if fname == "Gaussien":
                sigma = st.slider("σ (écart-type)", 0.5, 8.0, 1.5, 0.1)
            use_color = st.toggle("Conserver la couleur", value=True)
        elif fname.startswith("Laplacien"):
            mode = st.radio(
                "Sortie",
                ["Contours |∇²f|", "Rehaussement f − α·∇²f"],
            )
            if mode.startswith("Rehaussement"):
                alpha = st.slider("Intensité α", 0.1, 2.0, 0.7, 0.1)
            else:
                gain = st.slider("Gain d’affichage", 0.5, 8.0, 2.0, 0.5)
        else:
            mode = st.radio(
                "Sortie",
                ["Module |∇f|", "Gx (contours verticaux)", "Gy (contours horizontaux)"],
            )
            gain = st.slider("Gain d’affichage", 0.25, 5.0, 1.0, 0.25)
            thr = st.slider("Seuil de binarisation (0 = aucun)", 0, 255, 0, 5)

    return {
        "uploaded": uploaded,
        "noise_kind": noise_kind,
        "noise_amt": noise_amt,
        "fname": fname,
        "ksize": ksize,
        "sigma": sigma,
        "mode": mode,
        "gain": gain,
        "alpha": alpha,
        "thr": thr,
        "use_color": use_color,
    }


def show(img: np.ndarray) -> None:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
    st.image(rgb, use_container_width=True)


def apply_filter(params: dict):
    original = load_image(params["uploaded"])
    noisy = add_noise(original, params["noise_kind"], params["noise_amt"])
    fname = params["fname"]
    is_lowpass = fname in ("Moyenne", "Gaussien")

    src = noisy if (is_lowpass and params["use_color"]) else to_gray(noisy)
    ref = original if (is_lowpass and params["use_color"]) else to_gray(original)
    src32 = src.astype(np.float32)
    smoothing_like = is_lowpass
    kernels = []

    started = time.perf_counter()
    if fname == "Moyenne":
        k = mean_kernel(params["ksize"])
        kernels = [(f"Moyenne {params['ksize']}×{params['ksize']}", k)]
        out = cv2.blur(src, (params["ksize"], params["ksize"]), borderType=BORDER)
    elif fname == "Gaussien":
        k = gaussian_kernel(params["ksize"], params["sigma"])
        kernels = [
            (
                f"Gaussien {params['ksize']}×{params['ksize']}, σ={params['sigma']:.1f}",
                k,
            )
        ]
        out = cv2.GaussianBlur(
            src,
            (params["ksize"], params["ksize"]),
            params["sigma"],
            borderType=BORDER,
        )
    elif fname.startswith("Laplacien"):
        k = LAP4 if "4" in fname else LAP8
        kernels = [(fname, k)]
        lap = cv2.filter2D(src32, cv2.CV_32F, k, borderType=BORDER)
        if params["mode"].startswith("Contours"):
            out = to_u8(np.abs(lap) * params["gain"])
        else:
            out = to_u8(src32 - params["alpha"] * lap)
            smoothing_like = True
    else:
        kernels = [("Gx", SOBEL_X), ("Gy", SOBEL_Y)]
        gx = cv2.Sobel(src32, cv2.CV_32F, 1, 0, ksize=3, borderType=BORDER)
        gy = cv2.Sobel(src32, cv2.CV_32F, 0, 1, ksize=3, borderType=BORDER)
        if params["mode"].startswith("Module"):
            mag = cv2.magnitude(gx, gy)
        elif params["mode"].startswith("Gx"):
            mag = np.abs(gx)
        else:
            mag = np.abs(gy)
        out = to_u8(mag * params["gain"])
        if params["thr"] > 0:
            out = np.where(out > params["thr"], 255, 0).astype(np.uint8)

    elapsed_ms = (time.perf_counter() - started) * 1000
    return original, noisy, src, ref, out, kernels, smoothing_like, elapsed_ms


def render_main_tab(params, noisy, src, ref, out, kernels, smoothing_like, elapsed_ms) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader(
            "Entrée"
            + (" (bruitée)" if params["noise_kind"] != "Aucun" and params["noise_amt"] else "")
        )
        show(src)
    with c2:
        st.subheader(f"Résultat · {params['fname']}")
        show(out)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Temps OpenCV", f"{elapsed_ms:.1f} ms")
    m2.metric("Moyenne de la sortie", f"{float(out.mean()):.1f}")
    m3.metric("Écart-type de la sortie", f"{float(out.std()):.1f}")
    if smoothing_like and out.shape == ref.shape:
        mse = float(np.mean((out.astype(np.float32) - ref.astype(np.float32)) ** 2))
        psnr = "∞" if mse == 0 else f"{10 * np.log10(255**2 / mse):.1f} dB"
        m4.metric("PSNR vs originale", psnr)
    else:
        m4.metric("Pixels de contour", f"{100 * float((to_gray(out) > 64).mean()):.1f} %")

    ok, png = cv2.imencode(".png", out)
    if ok:
        st.download_button(
            "Télécharger le résultat (PNG)",
            png.tobytes(),
            "resultat.png",
            "image/png",
        )

    st.divider()
    k1, k2 = st.columns([3, 2])
    with k1:
        st.subheader("Noyau de convolution")
        fig, axes = plt.subplots(1, len(kernels), figsize=(4.2 * len(kernels), 3.6))
        axes = np.atleast_1d(axes)
        for ax, (name, k) in zip(axes, kernels):
            lim = float(np.abs(k).max())
            ax.imshow(k, cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_title(name, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            if k.shape[0] <= 7:
                for (j, i), value in np.ndenumerate(k):
                    text = f"{value:.0f}" if float(value).is_integer() else f"{value:.3f}"
                    ax.text(
                        i,
                        j,
                        text,
                        ha="center",
                        va="center",
                        fontsize=8 if k.shape[0] > 5 else 10,
                    )
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
    with k2:
        st.subheader("Histogramme du résultat")
        gray = to_gray(out)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        ax.fill_between(range(256), np.sqrt(hist), color="#1C8C8C", alpha=.85, linewidth=0)
        ax.set_xlim(0, 255)
        ax.set_xlabel("Niveau de gris")
        ax.set_ylabel("√ effectif")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)


def render_validation_tab(noisy, kernels) -> None:
    st.subheader("Implémentation manuelle contre OpenCV")
    st.write(
        "La convolution est recalculée avec NumPy (boucles sur les décalages du noyau, "
        "bords répliqués) puis comparée à `cv2.filter2D`. "
    )
    gray_src = to_gray(noisy)
    name, k = kernels[0]
    started = time.perf_counter()
    manual = conv_manual(gray_src, k)
    numpy_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    opencv = cv2.filter2D(
        gray_src.astype(np.float32),
        cv2.CV_32F,
        k,
        borderType=BORDER,
    )
    opencv_ms = (time.perf_counter() - started) * 1000
    diff = np.abs(manual - opencv)

    a, b, c, d = st.columns(4)
    a.metric("Noyau testé", name)
    b.metric("Écart max", f"{diff.max():.2e}")
    c.metric("NumPy manuel", f"{numpy_ms:.1f} ms")
    d.metric(
        "cv2.filter2D",
        f"{opencv_ms:.2f} ms",
        f"×{numpy_ms / max(opencv_ms, 1e-6):.0f} plus rapide",
        delta_color="off",
    )
    x1, x2, x3 = st.columns(3)
    is_edge_kernel = "Laplacien" in name or name in ("Gx", "Gy")
    x1.caption("NumPy")
    x1.image(
        to_u8(np.abs(manual) if is_edge_kernel else manual),
        use_container_width=True,
    )
    x2.caption("OpenCV")
    x2.image(
        to_u8(np.abs(opencv) if is_edge_kernel else opencv),
        use_container_width=True,
    )
    x3.caption("Différence (×1000)")
    x3.image(to_u8(diff * 1000), use_container_width=True)


def render_frequency_tab(src, out) -> None:
    st.subheader("Spectre de Fourier (échelle logarithmique)")
    st.write(
        "Un filtre passe-bas supprime les hautes fréquences (bords du spectre). "
        "Un filtre passe-haut supprime le centre."
    )

    def spectrum(img):
        frequencies = np.fft.fftshift(
            np.fft.fft2(to_gray(img).astype(np.float32))
        )
        values = np.log1p(np.abs(frequencies))
        return to_u8(
            255 * (values - values.min()) / (values.max() - values.min() + 1e-9)
        )

    s1, s2 = st.columns(2)
    s1.caption("Entrée")
    s1.image(spectrum(src), use_container_width=True)
    s2.caption("Résultat")
    s2.image(spectrum(out), use_container_width=True)


def render_theory_tab() -> None:
    st.markdown(
        """
<div class="theory">

**Convolution spatiale.** Pour un noyau $w$ de taille $(2a+1)\\times(2b+1)$ :
$g(x,y)=\\sum_{i=-a}^{a}\\sum_{j=-b}^{b} w(i,j)\\,f(x+i,\\,y+j)$

**Filtre moyenneur** : $w=\\frac{1}{n^2}\\mathbf{1}$. Réduit le bruit, floute les contours.

**Filtre gaussien** : $G(x,y)=\\frac{1}{Z}e^{-\\frac{x^2+y^2}{2\\sigma^2}}$. Lissage isotrope, meilleur compromis bruit / netteté. Taille conseillée du noyau : environ $6\\sigma$.

**Laplacien** : $\\nabla^2 f = \\frac{\\partial^2 f}{\\partial x^2}+\\frac{\\partial^2 f}{\\partial y^2}$. Dérivée seconde, isotrope, très sensible au bruit : on lisse d’abord. Rehaussement : $g=f-\\alpha\\nabla^2 f$.

**Sobel** : dérivée première associée à un lissage perpendiculaire. $|\\nabla f|=\\sqrt{G_x^2+G_y^2}$, direction $\\theta=\\arctan(G_y/G_x)$.

**Bords** : les pixels hors image sont obtenus par réplication (`cv2.BORDER_REPLICATE`).

</div>
""",
        unsafe_allow_html=True,
    )


def run_app() -> None:
    params = sidebar_params()
    original, noisy, src, ref, out, kernels, smoothing_like, elapsed_ms = apply_filter(
        params
    )
    tab_main, tab_check, tab_freq, tab_theory = st.tabs(
        [
            "Filtrage",
            "Validation OpenCV / NumPy",
            "Analyse fréquentielle",
            "Théorie",
        ]
    )

    with tab_main:
        render_main_tab(
            params,
            noisy,
            src,
            ref,
            out,
            kernels,
            smoothing_like,
            elapsed_ms,
        )
    with tab_check:
        render_validation_tab(noisy, kernels)
    with tab_freq:
        render_frequency_tab(src, out)
    with tab_theory:
        render_theory_tab()
