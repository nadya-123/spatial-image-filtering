# Atelier de filtrage spatial

Application Streamlit de traitement d'images avec OpenCV et NumPy. Elle permet
d'importer une image ou d'utiliser une image de démonstration, d'ajouter du
bruit, puis d'appliquer des filtres de lissage ou de détection de contours.

## Fonctionnalités

- Filtres moyenneur et gaussien, en niveaux de gris ou en couleur.
- Filtres Laplacien et Sobel, avec réglage de la sortie.
- Comparaison d'une convolution NumPy avec `cv2.filter2D`.
- Affichage d'indicateurs, d'histogrammes et du spectre de Fourier.
- Téléchargement du résultat au format PNG.

## Prérequis

Python et `pip` doivent être installés.

## Installation

Créez et activez un environnement virtuel, puis installez les dépendances.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Lancement

Depuis la racine du projet :

```powershell
streamlit run app.py
```

## Tests

Les tests utilisent `unittest` (inclus avec Python) :

```powershell
python -m unittest discover -s tests -v
```

## Structure

- `app.py` : point d'entrée Streamlit.
- `config.py` : configuration de la page et styles.
- `processing.py` : chargement d'images, bruit, noyaux et convolution.
- `ui.py` : interface, visualisations et filtres.
- `requirements.txt` : dépendances de l'application.
- `tests/` : tests des fonctions de traitement.
