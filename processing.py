import cv2
import numpy as np
import streamlit as st

from config import BORDER


LAP4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
LAP8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], np.float32)
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
SOBEL_Y = SOBEL_X.T.copy()


@st.cache_data
def sample_image() -> np.ndarray:
    """Image synthétique BGR (formes, textures et contours nets)."""
    img = np.zeros((360, 540, 3), np.uint8)
    for x in range(540):
        img[:, x] = (
            int(60 + 120 * x / 540),
            int(110 + 60 * x / 540),
            int(190 - 90 * x / 540),
        )
    cv2.circle(img, (150, 130), 80, (245, 245, 245), -1)
    cv2.rectangle(img, (300, 50), (480, 160), (30, 30, 30), -1)
    cv2.fillPoly(
        img,
        [np.array([[100, 330], [210, 210], [320, 330]])],
        (60, 160, 230),
    )
    for i in range(8):
        cv2.line(img, (360 + i * 18, 210), (360 + i * 18, 330), (255, 255, 255), 3)
    cv2.putText(
        img,
        "VISION",
        (310, 120),
        cv2.FONT_HERSHEY_DUPLEX,
        1.5,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.line(img, (0, 359), (539, 200), (10, 10, 10), 1, cv2.LINE_AA)
    return img


def load_image(uploaded) -> np.ndarray:
    if uploaded is None:
        return sample_image()
    data = np.frombuffer(uploaded.getvalue(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        st.error("Fichier illisible : importez une image PNG, JPG, BMP ou TIFF.")
        return sample_image()
    scale = 900 / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def add_noise(img: np.ndarray, kind: str, amount: float, seed: int = 42) -> np.ndarray:
    if kind == "Aucun" or amount == 0:
        return img
    rng = np.random.default_rng(seed)
    out = img.astype(np.float32)
    if kind == "Gaussien":
        out += rng.normal(0, amount, img.shape).astype(np.float32)
    else:
        mask = rng.random(img.shape[:2])
        out[mask < amount / 200] = 0
        out[mask > 1 - amount / 200] = 255
    return np.clip(out, 0, 255).astype(np.uint8)


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def to_u8(a: np.ndarray) -> np.ndarray:
    return np.clip(a, 0, 255).astype(np.uint8)


def mean_kernel(n: int) -> np.ndarray:
    return np.full((n, n), 1.0 / (n * n), np.float32)


def gaussian_kernel(n: int, sigma: float) -> np.ndarray:
    g = cv2.getGaussianKernel(n, sigma)
    return (g @ g.T).astype(np.float32)


def conv_manual(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Convolution 2D implémentée avec NumPy (bords répliqués)."""
    f = img.astype(np.float32)
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    pad = ((ph, ph), (pw, pw)) + ((0, 0),) * (f.ndim - 2)
    p = np.pad(f, pad, mode="edge")
    h, w = f.shape[:2]
    out = np.zeros_like(f)
    for j in range(kh):
        for i in range(kw):
            out += k[j, i] * p[j:j + h, i:i + w]
    return out
