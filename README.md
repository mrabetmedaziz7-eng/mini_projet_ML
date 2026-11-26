# Mini-projet : Classifieur de Sentiment Multi-source (E-commerce Customer Voice)

Système unifié d'analyse de sentiment d'avis clients e-commerce selon une **architecture en cascade** : les entrées hétérogènes (**Texte**, **Image** via OCR `pytesseract`, **Audio** via transcription ASR `openai-whisper`) sont ramenées à du texte brut puis classées (`positif`, `negatif` ou `neutre`) par un modèle textuel unique exposé via **FastAPI** et accompagné d'une mini-application web de test.

---

## 1. Architecture Technique

```text
Texte       ──────► POST /predict/text  ──► Modèle texte (TF-IDF + Régression Logistique) ──┐
Image       ──────► POST /predict/image ──► OCR (pytesseract + Pillow) ──► Modèle texte   ──┼──► Réponse JSON unifiée :
Audio       ──────► POST /predict/audio ──► ASR (openai-whisper)       ──► Modèle texte   ──┤    {
Automatique ──────► POST /predict       ──► Détection auto du type     ──► Pipeline adapté┘      "source": "...",
                                                                                                  "texte_extrait": "...",
                                                                                                  "sentiment_predit": "...",
                                                                                                  "confiance": 0.89
                                                                                                }
```

---

## 2. Structure du Projet

```text
projetML/
├── dataset_sentiment_ecommerce/   # Jeu de données de référence (textes, images, audios)
│   ├── textes.csv                 # 24 avis textuels annotés (positif, negatif, neutre)
│   ├── images.csv                 # 9 références d'images annotées (I01.png - I09.png)
│   ├── audios.csv                 # 9 références audio annotées (A01.wav - A09.wav)
│   ├── images/                    # Captures d'écran PNG
│   └── audios/                    # Enregistrements vocaux MP3
├── models/                        # Artefacts entraînés sérialisés
│   ├── model.pkl                  # Modèle LogisticRegression entraîné
│   └── vectorizer.pkl             # Vectoriseur TfidfVectorizer entraîné
├── web/                           # Mini-application web statique HTML/CSS/JS
│   ├── index.html
│   ├── style.css
│   └── app.js
├── screenshots/                   # Captures d'écran de démonstration (Web App & Swagger)
├── preprocess.py                  # Nettoyage minimal du texte (partagé train / inférence)
├── nlp.py                         # Chargement des .pkl et prédiction de sentiment
├── ocr.py                         # Pipeline Image : Pillow + pytesseract -> modèle texte
├── asr.py                         # Pipeline Audio : ffmpeg + openai-whisper -> modèle texte
├── schemas.py                     # Schémas Pydantic (requêtes, validation fichiers, réponse JSON)
├── train.py                       # Script d'entraînement, évaluation et persistance des modèles
├── main.py                        # Application FastAPI (routes REST + /health + interface web)
├── test_api.py                    # Suite de tests unitaires et d'intégration pytest / httpx
├── requirements.txt               # Dépendances Python du projet
├── .gitignore                     # Exclusion de .venv, caches et fichiers locaux
└── README.md                      # Documentation technique
```

---

## 3. Installation

### Prérequis système
1. **Python 3.10+** (testé avec Python 3.13.3).
2. **Tesseract OCR** avec le pack de langue française (`fra`) :
   - Windows : installer Tesseract OCR (ex. `C:\Program Files\Tesseract-OCR` ou `%LOCALAPPDATA%\Programs\Tesseract-OCR`) avec les données `fra.traineddata` dans `tessdata/`. Le module `ocr.py` détecte automatiquement l'exécutable dans le `PATH`, les emplacements Windows standards, ou via la variable d'environnement `TESSERACT_CMD`.
   - Linux/macOS : `sudo apt install tesseract-ocr tesseract-ocr-fra` / `brew install tesseract tesseract-lang`.
3. **FFmpeg** : fourni automatiquement par le paquet `imageio-ffmpeg` inclus dans `requirements.txt` (ou via `ffmpeg` sur le `PATH`).

### Installation des dépendances Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note sur PyTorch CPU** : sur Windows, si vous souhaitez éviter le téléchargement des paquets CUDA lors de l'installation de `openai-whisper`, installez d'abord PyTorch CPU (`pip install torch --index-url https://download.pytorch.org/whl/cpu`) puis `pip install -r requirements.txt`.

---

## 4. Entraînement et Évaluation du Modèle

Lancer l'entraînement sur `dataset_sentiment_ecommerce/textes.csv` et la génération des artefacts `models/model.pkl` et `models/vectorizer.pkl` :

```powershell
python train.py
```

Pour lancer en plus l'évaluation complète en cascade sur les dossiers `images/` (OCR) et `audios/` (ASR) :

```powershell
python train.py --eval-multimodal
```

### Choix techniques et résultats observés

1. **Nettoyage minimal (`preprocess.py`)** : passage en minuscules sans accents (normalisation Unicode `NFKD`), suppression de la ponctuation et filtrage des mots-outils grammaticaux (`FRENCH_STOPWORDS`, incluant les pronoms et auxiliaires comme `suis`, `ai`, etc.), tout en **conservant les termes de négation et d'intensité** (`ne`, `pas`, `plus`, `sans`, `très`, `aucun`, etc.) indispensables pour distinguer un avis neutre d'un avis négatif.
2. **Vectorisation (`TfidfVectorizer`)** : utilisation de n-grammes de caractères bornés aux mots (`analyzer="char_wb"`, `ngram_range=(2, 4)`, `sublinear_tf=True`). Sur un petit corpus français (24 avis), cette approche capture les racines morphologiques (`livr-`, `recommand-`, `rembours-`, `confor-`) et reste robuste aux variations d'accord ainsi qu'aux légères erreurs de transcription OCR/ASR.
3. **Classifieur (`LogisticRegression` vs `SVM`)** : comparaison en validation croisée stratifiée 4-fold (sans fuite de données via `Pipeline`) entre `LogisticRegression(C=5.0)` et `CalibratedClassifierCV(LinearSVC(C=1.0))` ; la régression logistique est retenue pour ses meilleures performances sur le jeu de référence et ses probabilités directes (`predict_proba`) pour le champ `"confiance"`.
4. **OCR (`ocr.py`) & ASR (`asr.py`)** : `pytesseract` (`lang="fra"`) sur images vérifiées via `Pillow`, et `openai-whisper` (modèle `base`, `language="fr"`) décodant `.wav`, `.mp3`, `.ogg`, `.flac` et `.m4a` en PCM mono 16 kHz via `imageio-ffmpeg`. Note : dans le dataset fourni, `audios.csv` référence les fichiers en `.wav` alors que `audios/` contient les fichiers `.mp3` ; le pipeline accepte les deux formats.
5. **Validation Pydantic & Robustesse (`schemas.py`, `main.py`)** : contrôle strict des champs JSON (`TextPredictRequest`), des extensions autorisées, des types MIME et de la taille maximale (`FileUploadValidation` : 10 Mo pour les images, 25 Mo pour les audios) avec lecture bornée, retour `422 Unprocessable Entity` en cas d'entrée invalide, route `GET /health` de supervision, et réponse `503 Service Unavailable` générique si OCR/ASR/modèle est indisponible.

#### Résultats obtenus (`python train.py --eval-multimodal`)

| Évaluation | Jeu / Protocole | Exactitude (Accuracy) | F1-macro | Détails |
| --- | --- | --- | --- | --- |
| Texte (`textes.csv`) | Split stratifié 75% / 25% (6 tests) | 50.00 % | 0.400 | LogReg |
| Texte (`textes.csv`) | Validation croisée 4-fold Pipeline (24 avis) | 29.17 % | 0.293 | `LogisticRegression` (vs 20.83 % / 0.194 pour `LinearSVC` calibré) |
| Cascade Image (OCR -> Modèle) | 9 captures (`images/I01.png`–`I09.png`) | **88.89 %** (8/9) | **0.886** | Texte réf : 100.00 %, erreurs propagées OCR : `1/9` |
| Cascade Audio (ASR -> Modèle) | 9 enregistrements (`audios/A01.mp3`–`A09.mp3`) | **88.89 %** (8/9) | **0.886** | WER moyen Whisper : `0.058`, erreurs propagées ASR : `0/9` |

> Remarque : `textes.csv` ne contenant que 24 phrases courtes variées (8 par classe), le recouvrement lexical entre plis de 18 phrases reste limité en validation croisée. Entraîné sur l'ensemble des 24 avis de `textes.csv`, le classifieur généralise à **88.89 %** sur chacun des deux canaux hors-échantillon (images OCR et audios ASR).

---

## 5. Lancement de l'API et de la Mini-Application Web

### 1. Démarrer l'API REST FastAPI

```powershell
uvicorn main:app --reload
```

L'API écoute par défaut sur `http://127.0.0.1:8000`.

### 2. Utiliser la mini-application web de test (Option B) et Swagger (Option A)

- **Mini-application web (servie directement par FastAPI)** : ouvrir `http://127.0.0.1:8000/` dans un navigateur.
- **Ou en serveur statique indépendant** (dans un second terminal) :
  ```powershell
  python -m http.server 8080 --directory web
  ```
  Puis ouvrir `http://127.0.0.1:8080/` (le script `web/app.js` cible automatiquement `http://127.0.0.1:8000` avec CORS activé).
- **Documentation interactive Swagger / ReDoc** :
  - Swagger UI : `http://127.0.0.1:8000/docs`
  - ReDoc : `http://127.0.0.1:8000/redoc`

---

## 6. Démonstration et Endpoints REST

### Routes disponibles
- `GET /health` : état de santé de l'API (modèles chargés, disponibilité OCR, modèle Whisper)
- `POST /predict/text` : corps JSON `{"texte": "..."}`
- `POST /predict/image` : fichier image `multipart/form-data` (champ `file`)
- `POST /predict/audio` : fichier audio `.wav` / `.mp3` / `.ogg` / `.flac` / `.m4a` `multipart/form-data` (champ `file`)
- `POST /predict` : détection automatique du type (JSON `{"texte": "..."}` ou `multipart/form-data` avec champ `texte` ou fichier `file` image/audio)

### Exemples d'appels

```powershell
# 1. Prédiction Texte
curl.exe -X POST "http://127.0.0.1:8000/predict/text" `
  -H "Content-Type: application/json" `
  -d "{\"texte\": \"Excellente qualité, livraison rapide !\"}"

# 2. Prédiction Image (OCR)
curl.exe -X POST "http://127.0.0.1:8000/predict/image" `
  -F "file=@dataset_sentiment_ecommerce/images/I02.png"

# 3. Prédiction Audio (ASR)
curl.exe -X POST "http://127.0.0.1:8000/predict/audio" `
  -F "file=@dataset_sentiment_ecommerce/audios/A01.mp3"

# 4. Route unifiée avec détection automatique
curl.exe -X POST "http://127.0.0.1:8000/predict" `
  -F "file=@dataset_sentiment_ecommerce/images/I01.png"
```

### Captures d'écran

**Mini-application web — Analyse d'un avis texte (`POST /predict/text`) :**

![Mini-application web en mode Texte](screenshots/webapp_texte.png)

**Mini-application web — Analyse d'une image par OCR avec détection automatique (`POST /predict`) :**

![Mini-application web en mode Image OCR](screenshots/webapp_image_ocr.png)

**Documentation interactive Swagger (`/docs`) :**

![Documentation interactive Swagger](screenshots/swagger_docs.png)

---

## 7. Tests Automatisés (`pytest`)

Exécuter l'ensemble des tests unitaires et d'intégration (utilisant `FastAPI TestClient` / `httpx`) :

```powershell
pytest -v
```

La suite `test_api.py` couvre **20 cas de test** :
- Tests unitaires : prétraitement (`clean_text`), inférence (`predict_sentiment`), extraction OCR (`extract_text_from_image`), transcription ASR sur `.wav` (`transcribe_audio`), schémas Pydantic (`TextPredictRequest`, `FileUploadValidation`).
- Tests d'intégration `200 OK` : interface `/`, `/docs`, `/health`, `POST /predict/text`, `POST /predict/image`, `POST /predict/audio` (`.wav` et `.mp3`), `POST /predict` (texte JSON, texte formulaire, image, audio).
- Tests d'erreurs `422` et `503` : texte vide/manquant/type invalide, extensions interdites, types MIME incompatibles, fichiers vides ou corrompus, image sans texte, requêtes vides ou `Content-Type` non supporté (`422`), et indisponibilité simulée des services OCR/ASR (`503`).
