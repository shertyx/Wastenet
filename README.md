# Sorted Waste — Tri intelligent des déchets par IA

Application web de classification automatique de déchets par réseau de neurones convolutif (CNN), avec interface React et API Flask.

---

## Fonctionnalités

- **Classification d'image** : détecte la catégorie d'un déchet parmi 6 classes (carton, verre, métal, papier, plastique, ordures)
- **Tri automatique** : indique si le déchet est recyclable ou non
- **GradCAM** : visualisation des zones de l'image qui ont influencé la prédiction
- **Entraînement intégré** : lancer un entraînement depuis l'interface sans ligne de commande
- **Upload de dataset** : remplacer les données d'entraînement via un fichier ZIP
- **Prévisualisation des augmentations** : affiche les transformations appliquées pendant l'entraînement
- **Historique des prédictions** : journal des images classifiées avec vignettes et scores
- **Statistiques du modèle** : rapport de classification et matrice de confusion
- **Export CSV / PDF** : export de l'historique des prédictions

---

## Stack technique

| Côté | Technologie |
|------|-------------|
| Backend | Python, Flask, PyTorch, torchvision, scikit-learn, Pillow |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS, Recharts |
| Modèle | WasteNet — CNN custom (3 couches conv + 2 FC) |

---

## Structure du projet

```
sorted waste/
├── backend/          # API Flask
│   ├── app.py        # Routes REST
│   ├── model.py      # WasteNet + Classifier
│   ├── sorter.py     # Logique recyclable/non recyclable
│   ├── trainer.py    # Entraînement en arrière-plan
│   └── history.py    # Persistance de l'historique
├── frontend/         # Interface React
│   └── src/
│       ├── pages/    # Analyze, Stats, History, Setup
│       └── components/
├── pipeline/         # Scripts standalone
│   ├── train.py      # Entraînement depuis la CLI
│   ├── evaluate.py   # Évaluation + matrice de confusion
│   └── run_pipeline.py
├── models/           # Poids entraînés (wastenet.pth)
├── data/
│   ├── clean/        # Dataset nettoyé (6 sous-dossiers)
│   └── unclean/      # Dataset brut original
├── results/          # Splits train/val, métriques, graphes
├── tests/            # Tests pytest
├── requirements.txt
└── start.bat         # Lancement rapide (Windows)
```

---

## Installation

### Prérequis

- Python 3.10+
- Node.js 18+
- (Optionnel) GPU CUDA pour l'entraînement

### Backend

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

pip install -r requirements.txt
```

### Frontend

```bash
cd frontend
npm install
```

---

## Démarrage

### Méthode rapide (Windows)

Double-cliquer sur `start.bat` — ouvre le backend Flask et le serveur Vite dans deux terminaux séparés.

### Méthode manuelle

```bash
# Terminal 1 — backend
python -m backend.app

# Terminal 2 — frontend
cd frontend
npm run dev
```

| Service | URL |
|---------|-----|
| Frontend | http://localhost:5173 |
| API Flask | http://localhost:5000 |

---

## Entraînement du modèle

### Via l'interface

Aller dans l'onglet **Setup**, uploader un dataset ZIP structuré comme suit, puis lancer l'entraînement.

### Via la CLI

```bash
python pipeline/train.py     # Entraîne et sauvegarde dans models/
python pipeline/evaluate.py  # Génère le rapport + la matrice de confusion
```

### Format du dataset attendu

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

Formats d'image acceptés : `.jpg`, `.jpeg`, `.png`

---

## API REST

| Méthode | Endpoint | Description |
|---------|----------|-------------|
| POST | `/api/predict` | Classifie une image (fichier ou chemin) |
| POST | `/api/gradcam` | Retourne l'image GradCAM |
| GET | `/api/stats` | Rapport de classification |
| GET | `/api/history` | Historique des prédictions |
| DELETE | `/api/history` | Efface l'historique |
| GET | `/api/confusion-matrix` | Image de la matrice de confusion |
| GET | `/api/augmentation-preview` | Prévisualisation des augmentations |
| GET | `/api/training-history` | Courbes loss/accuracy par époque |
| GET | `/api/model/status` | Indique si un modèle est disponible |
| POST | `/api/train` | Lance l'entraînement en arrière-plan |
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
| cardboard | Oui |
| glass | Oui |
| metal | Oui |
| paper | Oui |
| plastic | Oui |
| trash | Non |
