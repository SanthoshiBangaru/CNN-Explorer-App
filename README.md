# 🧠 CNN Explorer

A professional Streamlit app for training and analysing CNNs — no coding required.

---

## ✨ Features

| Tab | What you get |
|-----|-------------|
| 📊 Dataset | Class distribution, sample images, dataset stats |
| 🏗️ Architecture | Layer table, parameter count, model summary |
| 📈 Training | Live loss/accuracy curves per epoch |
| 📋 Report | Confusion matrix, per-class accuracy, downloadable report |
| 🔍 Predict | Single-image predictor with confidence bar chart |

---

## 🚀 Quick Start (fixes the `mutex lock failed` crash)

The crash is caused by a Python/macOS threading conflict.  
**The fix is to use a virtual environment.**

```bash
# 1. Clone / unzip the project
cd cnn_app

# 2. Create a virtual environment (Python 3.10 recommended)
python3.10 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Run
streamlit run app.py
```

> **macOS tip:** If you still see the crash, also run:
> ```bash
> export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
> streamlit run app.py
> ```

---

## 📦 Project Structure

```
cnn_app/
├── app.py            # Main Streamlit application
├── styles.css        # Dark-theme custom styles
├── requirements.txt  # Python dependencies
├── README.md         # This file
└── data/             # Place custom datasets here (future use)
```

---

## 🎛️ Configuration (sidebar)

| Setting | Default | Range |
|---------|---------|-------|
| Dataset | MNIST | MNIST / CIFAR-10 |
| Conv layers | 2 | 1 – 4 |
| Base filters | 32 | 16 / 32 / 64 / 128 |
| Dropout | 0.30 | 0.0 – 0.6 |
| Epochs | 5 | 1 – 20 |
| Batch size | 64 | 32 / 64 / 128 / 256 |
| Val split | 0.20 | 0.10 – 0.30 |

---

## 🐛 Troubleshooting

| Error | Fix |
|-------|-----|
| `mutex lock failed` | Use a venv (see Quick Start above) |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` inside venv |
| Slow first run | TF downloads MNIST/CIFAR-10 once (~170 MB), cached after |
| CIFAR-10 OOM | Reduce batch size or Conv layers |

---

## 📋 Requirements

- Python **3.9 – 3.11**
- ~2 GB disk (TF + datasets)
- ~4 GB RAM recommended
