# Gender & Age Detection

> Detect faces in real-time and predict gender + age group using deep learning and OpenCV.

---

## Overview

This project uses pretrained deep learning models to detect human faces in images or a live webcam feed and predict:
- **Gender** — Male or Female
- **Age Group** — Child, Teen, Young Adult, Adult, or Senior

Built with OpenCV's DNN module and the Levi & Hassner (2015) Caffe models, it annotates every detected face with a coloured bounding box, predicted label, and confidence score.

---

## Features

- ✅ Automatic model download on first run
- ✅ Works on images, batch folders, and live webcam
- ✅ Confidence scores displayed for every prediction
- ✅ Colour-coded bounding boxes by gender
- ✅ Saves annotated output images automatically
- ✅ Fallback to Haar Cascade if DNN face model is unavailable
- ✅ Jupyter Notebook friendly

---

## Output Example

```
Face @ (120, 80, 200, 220) | Gender: Female (94%) | Age: Young Adult (25-32) (81%)
```
Annotated image is saved as `photo_predicted.jpg` alongside a comparison chart.

---

## Project Structure

```
gender_age_detection/
│
├── gender_age_detection_complete.py   ← Single-file complete script
├── gender_age_detection.ipynb         ← Jupyter Notebook walkthrough
├── train.py                           ← Train your own model (CLI)
├── predict.py                         ← Run inference (CLI)
├── requirements.txt                   ← All dependencies
│
├── models/
│   └── cnn_model.py                   ← MobileNetV2 dual-head architecture
│
├── utils/
│   ├── face_detector.py               ← Face detection module
│   ├── data_pipeline.py               ← Dataset loading & augmentation
│   └── visualizer.py                  ← Drawing & chart utilities
│
└── pretrained_models/                 ← Auto-downloaded model files
    ├── deploy.prototxt
    ├── res10_300x300_ssd_iter_140000.caffemodel
    ├── deploy_gender.prototxt
    ├── gender_net.caffemodel
    ├── deploy_age.prototxt
    └── age_net.caffemodel
```

---

## Installation

**Step 1 — Clone or download the project**
```bash
git clone https://github.com/yourname/gender-age-detection.git
cd gender-age-detection
```

**Step 2 — Install dependencies**
```bash
pip install opencv-python numpy matplotlib requests
```

> For training your own model, also install:
> ```bash
> pip install tensorflow scikit-learn pandas seaborn tqdm
> ```

---

## Quick Start

### Option A — Single file (easiest)

1. Open `gender_age_detection_complete.py`
2. Scroll to the **CONFIG** section at the bottom
3. Set your mode and image path:

```python
MODE = "image"
IMAGE_PATH = r"C:\Users\You\Pictures\photo.jpg"   # Windows
# IMAGE_PATH = "/home/you/pictures/photo.jpg"     # Mac / Linux
# IMAGE_PATH = "/content/photo.jpg"               # Google Colab
```

4. Run the script:
```bash
python gender_age_detection_complete.py
```

---

### Option B — Command line

```bash
# Predict on a single image
python predict.py --input photo.jpg

# Batch process a folder
python predict.py --input ./photos --batch

# Live webcam (press q to quit)
python predict.py --webcam
```

---

### Option C — Jupyter Notebook

Open `gender_age_detection.ipynb` and run cells top to bottom. Each section is explained with markdown and inline code.

---

## 🎛️ Modes

| Mode | Description | How to set |
|------|-------------|------------|
| `demo` | Runs on a synthetic test image — no photo needed | `MODE = "demo"` |
| `image` | Predict on your own image file | `MODE = "image"` |
| `webcam` | Real-time live detection from camera | `MODE = "webcam"` |

---

## Age Groups

| Label | Age Range |
|-------|-----------|
| Child | 0 – 12 |
| Teen | 13 – 19 |
| Young Adult | 20 – 35 |
| Adult | 36 – 55 |
| Senior | 56 + |

---

## Model Architecture

```
Input Image (224 × 224 × 3)
        │
  MobileNetV2 Backbone (ImageNet pretrained)
        │
  GlobalAveragePooling → Dense(512) → Dropout
        │                    │
  Gender Head            Age Head
  Dense(1, sigmoid)      Dense(5, softmax)
  Male / Female          5 Age Groups
```

**Loss function:**
```
Total Loss = 1.0 × Binary Crossentropy (gender)
           + 1.5 × Sparse Categorical Crossentropy (age)
```

---

## Training Your Own Model

```bash
# Quick smoke-test (no images required)
python train.py --mode synthetic --epochs 3

# Train on UTKFace dataset
python train.py --mode utkface --data_dir data/UTKFace --epochs 30

# Fine-tune after initial training
python train.py --mode utkface --data_dir data/UTKFace --epochs 15 --unfreeze
```

> Download UTKFace from: https://susanqq.github.io/UTKFace/

---

## Output Files

| File | Description |
|------|-------------|
| `photo_predicted.jpg` | Annotated image with bounding boxes and labels |
| `photo_chart.png` | Side-by-side original vs predicted comparison |
| `outputs/training_history.png` | Loss and accuracy curves |
| `outputs/confusion_matrices.png` | Gender and age confusion matrices |
| `outputs/test_metrics.json` | Numeric evaluation results |

---

## Known Limitations

- Predicts **perceived visual** gender — not self-reported identity
- Accuracy drops on occluded faces, masks, extreme lighting, or low resolution
- Age predictions are coarse group ranges — boundary ages (e.g. 19 vs 20) are ambiguous
- Performance may vary across demographic groups due to dataset bias in UTKFace

---

## 🛠️ Troubleshooting

| Error | Fix |
|-------|-----|
| `NameError: __file__` | Running in Jupyter — already fixed in latest version |
| `UnicodeEscapeError` | Use `r"C:\path"` or `"C:/path"` on Windows |
| `Image not found` | Check spelling, extension, and full path |
| `sys.exit() crash` | Replace `sys.exit(1)` with `else:` block in `main()` |
| No faces detected | Try a clearer, well-lit frontal face photo |

---

## References

- Levi, G. & Hassner, T. (2015). *Age and Gender Classification Using Convolutional Neural Networks*. CVPR Workshops.
- Zhang, Z. et al. (2017). *UTKFace Dataset*.
- Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.

---

## License

This project is for educational purposes. Pretrained model weights belong to their respective authors.

---

<p align="center">Made with ❤️ using Python · OpenCV · TensorFlow</p>
