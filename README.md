# ASL Fingerspelling Translator (Option B)

Real-time American Sign Language (ASL) fingerspelling translator using MediaPipe hand landmarks and an MLP classifier. Recognizes the full ASL alphabet (A–Z) and digits (0–9) via webcam with live sentence formation.

---

## Demo

Sign letters in front of your webcam → letters appear on screen → sentence builds automatically.

---

## Datasets

| Dataset | Link | Size |
|---|---|---|
| ASL Alphabet | https://www.kaggle.com/datasets/grassknoted/asl-alphabet | ~1 GB |
| ASL Digits | https://www.kaggle.com/datasets/lexset/synthetic-asl-numbers | ~200 MB |

> Dataset files are NOT included in this repository. Download and place them as described below.

---

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/your_username/asl-fingerspelling-translator.git
cd asl-fingerspelling-translator
```

### 2. Create and activate conda environment
```bash
conda create -n asl_translator python=3.10 -y
conda activate asl_translator
```

### 3. Install PyTorch (match your CUDA version)
```bash
# CUDA 12.8 (RTX 5070 Ti / most modern GPUs)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# CPU only (for inference on any laptop)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install remaining packages
```bash
pip install -r requirements.txt
```

---

## Download Datasets

### Option A — Kaggle CLI (recommended)
```bash
# Place kaggle.json in ~/.kaggle/
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Download
kaggle datasets download -d grassknoted/asl-alphabet
kaggle datasets download -d lexset/synthetic-asl-numbers

# Extract
unzip asl-alphabet.zip -d asl_alphabet
unzip synthetic-asl-numbers.zip -d asl_digits
```

### Option B — Manual download
Download from the links above and extract to:
```
asl-fingerspelling-translator/
├── asl_alphabet/
│   └── asl_alphabet_train/
│       └── asl_alphabet_train/
│           ├── A/
│           ├── B/
│           └── ...
└── asl_digits/
    └── train/
        ├── 0/
        ├── 1/
        └── ...
```

---

## Run

### Step 1 — Extract landmarks
```bash
python extract_landmarks.py
```
Output: `landmarks_data.pkl`, `class_distribution.png`
Time: ~30–45 minutes

### Step 2 — Train model
```bash
python train_model.py
```
Output: `static_model.pkl`, `label_encoder.pkl`, `scaler.pkl`, `training_curves.png`, `confusion_matrix.png`
Time: ~5–10 minutes

### Step 3 — Run live translator
```bash
python live_inference.py
```

> For inference on another machine, copy `static_model.pkl`, `label_encoder.pkl`, `scaler.pkl` and run `live_inference.py`. No GPU needed.

---

## Controls

| Key | Action |
|---|---|
| `SPACE` | Add space to sentence |
| `B` | Backspace (remove last character) |
| `C` | Clear entire sentence |
| `Q` | Quit |

---

## Expected Output

| Metric | Value |
|---|---|
| Alphabet accuracy | 93–97% |
| Digits accuracy | 93–97% |
| Inference speed | 25–30 FPS |
| Model size | ~5 MB |

---

## Windows Users

Same steps apply. Use Anaconda Prompt instead of terminal.
Webcam index: if index 0 doesn't work, edit `live_inference.py`:
```python
cap = cv2.VideoCapture(1)  # try 1 or 2
```

---

## File Structure

```
asl-fingerspelling-translator/
├── extract_landmarks.py     # Landmark extraction from datasets
├── train_model.py           # MLP training script
├── live_inference.py        # Live webcam translator
├── requirements.txt         # Package versions
├── README.md                # This file
├── static_model.pkl         # Trained model (generated)
├── label_encoder.pkl        # Label encoder (generated)
├── scaler.pkl               # Feature scaler (generated)
├── landmarks_data.pkl       # Extracted landmarks (generated)
├── training_curves.png      # Training plots (generated)
└── confusion_matrix.png     # Confusion matrix (generated)
```

---

## Part of

This is **Option B** of a three-part ASL translator series:
- **Option B** — Fingerspelling (this repo)
- **Option A** — Word-level recognition (WLASL)
- **Option D** — Hybrid (B + A combined)
