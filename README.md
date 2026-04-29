---
title: Wastenet
emoji: ♻️
colorFrom: green
colorTo: blue
sdk: docker
pinned: false
---

<div align="center">

# ♻️ SortedWaste

**Classification automatique de déchets par réseau de neurones convolutif**

[![Live Demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-yellow)](https://huggingface.co/spaces/Foulix/wastenet)
![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3-ee4c2c?logo=pytorch)
![React](https://img.shields.io/badge/React-19-61dafb?logo=react)
![Docker](https://img.shields.io/badge/Docker-ready-2496ed?logo=docker)

</div>

---

## Présentation

SortedWaste est une application web complète de tri des déchets par IA. Elle classe automatiquement une image de déchet parmi 6 catégories et indique si l'objet est recyclable, avec une visualisation GradCAM des zones déterminantes pour la décision.

Le modèle **WasteNet** est un CNN entraîné from scratch sur ~12 000 images, atteignant **82.7% de précision** sur 6 classes.

---

## Fonctionnalités

| | Fonctionnalité |
|---|---|
| 🔍 | **Classification** — 6 classes, score de confiance, recyclable ou non |
| 🌡️ | **GradCAM** — carte de chaleur des zones influentes |
| 📊 | **Statistiques** — rapport de classification, précision/rappel/F1 par classe |
| 🕓 | **Historique** — journal des prédictions avec vignettes |
| 📤 | **Export** — téléchargement CSV ou PDF de l'historique |
| ⚡ | **Batch** — analyse de plusieurs images en une fois |
| 🏋️ | **Entraînement intégré** — lancer un entraînement depuis l'interface |
| 📦 | **Upload dataset** — remplacer le dataset via un ZIP |

---

## Performances du modèle

| Classe | Précision | Rappel | F1 |
|--------|-----------|--------|-----|
| Cardboard | 0.904 | 0.883 | 0.894 |
| Glass | 0.817 | 0.871 | 0.843 |
| Metal | 0.837 | 0.732 | 0.781 |
| Paper | 0.883 | 0.830 | 0.856 |
| Plastic | 0.780 | 0.813 | 0.796 |
| Trash | 0.703 | 0.723 | 0.713 |
| **Global** | **0.829** | **0.827** | **0.828** |

---

## Stack technique

| Côté | Technologies |
|------|-------------|
| Backend | Python 3.11, Flask, PyTorch 2.3 (CPU), torchvision, scikit-learn, Pillow |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS, Recharts |
| Modèle | WasteNet — CNN custom (3 couches conv + 2 FC, 150×150px) |
| Déploiement | Docker, Hugging Face Spaces |

---

## Lancement rapide

### Hugging Face Spaces

L'application est déployée et accessible directement :
👉 **[huggingface.co/spaces/Foulix/wastenet](https://huggingface.co/spaces/Foulix/wastenet)**

### Docker (local)

```bash
git clone https://github.com/shertyx/Wastenet.git
cd Wastenet
docker compose up --build
```

Accessible sur [http://localhost:7860](http://localhost:7860). Les dossiers `models/`, `data/` et `results/` sont montés en volume et persistent entre les redémarrages.

### Manuel (local)

**Backend**
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
python -m backend.app
```

**Frontend** (dans un second terminal)
```bash
cd frontend
npm install
npm run dev
```

| Service | URL |
|---------|-----|
| Frontend | http://localhost:5173 |
| API Flask | http://localhost:5000 |

> **Windows** : double-cliquer sur `start.bat` pour ouvrir les deux terminaux automatiquement.

---

## Entraînement

### Via l'interface web

Aller dans l'onglet **Setup**, uploader un dataset ZIP, puis cliquer sur **Lancer**.

### Via la CLI

```bash
python pipeline/train.py     # Entraîne et sauvegarde dans models/
python pipeline/evaluate.py  # Génère rapport + matrice de confusion
```

### Format du dataset

```
dataset.zip
└── <dossier racine optionnel>/
    ├── cardboard/   (≥ 50 images)
    ├── glass/
    ├── metal/
    ├── paper/
    ├── plastic/
    └── trash/
```

Formats acceptés : `.jpg`, `.jpeg`, `.png`

---

## Structure du projet

```
Wastenet/
├── backend/          # API Flask
│   ├── app.py        # Routes REST
│   ├── model.py      # WasteNet + Classifier
│   ├── sorter.py     # Logique recyclable/non-recyclable
│   ├── trainer.py    # Entraînement en arrière-plan
│   └── history.py    # Persistance de l'historique
├── frontend/         # Interface React + TypeScript
│   └── src/
│       ├── pages/    # Analyze, Stats, History, Setup
│       └── components/
├── pipeline/         # Scripts standalone
│   ├── train.py
│   ├── evaluate.py
│   └── run_pipeline.py
├── models/           # Poids entraînés (wastenet.pth, class_to_idx.pth)
├── results/          # Rapport d'évaluation
├── tests/            # Tests pytest
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## API REST

| Méthode | Endpoint | Description |
|---------|----------|-------------|
| POST | `/api/predict` | Classifie une image (fichier ou chemin) |
| POST | `/api/gradcam` | Retourne la carte GradCAM |
| GET | `/api/stats` | Rapport de classification |
| GET | `/api/history` | Historique des prédictions |
| DELETE | `/api/history` | Efface l'historique |
| GET | `/api/confusion-matrix` | Image de la matrice de confusion |
| GET | `/api/augmentation-preview` | Prévisualisation des augmentations |
| GET | `/api/training-history` | Courbes loss/accuracy |
| GET | `/api/model/status` | Statut du modèle |
| POST | `/api/train` | Lance l'entraînement |
| GET | `/api/train/status` | Progression de l'entraînement |
| POST | `/api/dataset/upload` | Remplace le dataset via ZIP |
| GET | `/api/dataset-images` | Liste les images du dataset |

---

## Tests

```bash
pytest tests/
```

---

## Classes reconnues

| Classe | Recyclable |
|--------|-----------|
| Cardboard | ✅ |
| Glass | ✅ |
| Metal | ✅ |
| Paper | ✅ |
| Plastic | ✅ |
| Trash | ❌ |
