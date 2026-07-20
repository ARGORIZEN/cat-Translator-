# 🐱 Cat Vocalization Translator

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

A CNN-based audio classifier that maps cat meows to human-readable context labels. Built as a learning project to practice audio signal processing, CNN architectures, and proper ML evaluation methodology.

> **Note:** Cats don't have grammar or a shared vocabulary — there is no "translation" in the linguistic sense. This project is an *audio classification pipeline*: sound → mel-spectrogram → predicted category → mapped sentence. Similar in spirit to [MeowTalk](https://www.meowtalk.app/), but scoped to what's achievable with a small public dataset and a CNN.

---

## 🌐 Live Demo

<!-- TODO: Replace with your actual Streamlit Cloud URL after deployment -->
> 🚀 **[Try the live demo →](https://share.streamlit.io)** *(deploy to Streamlit Cloud to activate)*

---

## 📊 Dataset

**CatMeows** — 440 audio files of cat vocalizations from 21 cats (2 breeds), recorded in 3 contexts:

| Context | Code | Description |
|---------|------|-------------|
| Food | `F` | Waiting for food |
| Isolation | `I` | Isolated in an unfamiliar environment |
| Brushing | `B` | Being brushed/groomed |

- **Format:** Mono PCM `.wav`, ~1–3 seconds, 8000 Hz sample rate
- **Source:** [Kaggle mirror](https://www.kaggle.com/datasets/steubk/catmeows)
- **Citation:** Ntalampiras, S., et al. (2019)

> ⚠️ **License:** This dataset is provided for scientific research and non-commercial purposes only. This project is a portfolio/learning project and is not intended for commercial use.

---

## 🏗️ Architecture

```
Input: Mel-Spectrogram (128 × T × 1)
    ↓
Conv2D(16) → BatchNorm → MaxPool(2×2)
    ↓
Conv2D(32) → BatchNorm → MaxPool(2×2) → Dropout(0.3)
    ↓
Conv2D(64) → BatchNorm → MaxPool(2×2) → Dropout(0.4)
    ↓
GlobalAveragePooling2D
    ↓
Dense(32) → Dropout(0.3)
    ↓
Dense(3, softmax) → [Food | Isolation | Brushing]
```

**Key design choices:**
- **AdaptiveAvgPool2d** (PyTorch equivalent of GlobalAveragePooling2D) instead of Flatten — keeps parameter count low, critical for a 440-sample dataset
- **SpecAugment** + audio-domain augmentation (noise injection, time shift) to combat overfitting
- **Stratified 5-fold cross-validation** for honest performance estimation
- **PyTorch** used instead of TensorFlow for broader Python version compatibility

---

## 🚀 Setup

### Prerequisites
- Python 3.10+
- (Optional) CUDA-enabled GPU for faster training

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd cat-translator

# Create virtual environment
python -m venv cattranslator-env

# Activate it
# Windows:
cattranslator-env\Scripts\activate
# macOS/Linux:
source cattranslator-env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Download the Dataset

```bash
# Option 1: Kaggle CLI (requires API token in ~/.kaggle/kaggle.json)
pip install kaggle
kaggle datasets download -d steubk/catmeows
# Extract into data/catmeows/

# Option 2: Manual download from https://www.kaggle.com/datasets/steubk/catmeows
# Place .wav files in data/catmeows/
```

---

## 🏋️ Training

```bash
python src/train.py --data_dir data/catmeows
```

**Options:**
| Flag | Default | Description |
|------|---------|-------------|
| `--data_dir` | `data/catmeows` | Path to .wav files |
| `--folds` | `5` | Number of CV folds |
| `--epochs` | `60` | Max training epochs per fold |
| `--batch_size` | `16` | Batch size |
| `--augment_factor` | `2` | Augmented copies per sample |
| `--patience` | `8` | Early stopping patience |
| `--output_dir` | `models` | Where to save best model |

**Output:**
- `models/best_model.pth` — Best fold model (PyTorch checkpoint)
- `models/confusion_matrix.png` — Confusion matrix heatmap
- Per-fold accuracy and classification report printed to stdout

---

## 📈 Results

Results from stratified 5-fold cross-validation:

> *Train the model to populate this section with your actual results.*

Expected range: ~55–75% cross-validated accuracy (with 440 clips and 3 classes, this is a genuinely hard problem).

---

## 🎙️ Demo App

```bash
streamlit run app/streamlit_app.py
```

Upload a `.wav` file of a cat meowing and get:
- A human-readable "translation"
- Confidence score with visual indicator
- Per-class probability breakdown
- Audio playback
- Try pre-loaded sample audio from each category

---

## 🌐 Deploy to Streamlit Cloud (Free)

1. **Push to GitHub** — Make sure your repo is public and includes `models/best_model.pth`
2. **Go to** [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub
3. **Create a new app:**
   - Repository: `your-username/cat-translator`
   - Branch: `main`
   - Main file path: `app/streamlit_app.py`
4. **Click Deploy** — Streamlit will auto-install from `requirements.txt` and `packages.txt`

> **Tip:** The `packages.txt` file installs `libsndfile1` (needed for audio processing on Linux). The `requirements.txt` uses CPU-only PyTorch to keep the deployment fast and lightweight (~200 MB vs ~2 GB).

---

## 📁 Project Structure

```
cat-translator/
├── .streamlit/
│   └── config.toml            # Streamlit theme (dark mode)
├── app/
│   ├── streamlit_app.py       # Premium Streamlit demo interface
│   └── samples/               # Sample audio for quick demo
│       ├── sample_food.wav
│       ├── sample_isolation.wav
│       └── sample_brushing.wav
├── data/
│   └── catmeows/              # raw .wav files (440 clips)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # audio loading, features, augmentation
│   ├── model.py               # CNN architecture
│   ├── train.py               # stratified k-fold training
│   └── evaluate.py            # confusion matrix, metrics
├── models/
│   ├── best_model.pth         # trained model (after training)
│   └── confusion_matrix.png   # evaluation plot (after training)
├── .gitignore
├── packages.txt               # system deps for Streamlit Cloud
├── requirements.txt
└── README.md
```

---

## ⚠️ Known Limitations

- **Small dataset** — Only 440 clips from 21 cats; the model may not generalise well to cats outside this cohort
- **3 broad classes** — Real cat vocalizations are far more nuanced than Food/Isolation/Brushing
- **No body language** — Audio alone misses crucial context; this is not a substitute for observing your cat
- **Dataset bias** — Only 2 breeds represented; breed-specific vocalization patterns may not transfer

---

## 🔮 Future Work (v2 Roadmap)

- **Transfer learning:** Use a pretrained audio model (e.g., YAMNet) as a feature extractor
- **More classes:** Incorporate the "extra" folder as a 4th class
- **Per-cat personalisation:** Fine-tune per individual cat
- **Real-time inference:** Stream from microphone instead of file upload
- **Cross-dataset evaluation:** Test on a different cat audio dataset

---

## 📚 References

- Ntalampiras, S., et al. (2019). *Cat vocalization dataset for context classification.*
- [MeowTalk](https://www.meowtalk.app/) — Commercial prior art
- [librosa](https://librosa.org/) — Audio analysis library
- [PyTorch](https://pytorch.org/) — Deep learning framework
