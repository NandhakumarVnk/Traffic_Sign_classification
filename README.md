# Traffic Sign Classification & Real-Time Recognition (TensorFlow)

An end-to-end **automated road-sign classification and real-time detection system** built with **Python, TensorFlow/Keras, OpenCV, NumPy, Pandas, and scikit-learn**. Designed for intelligent transportation and autonomous driving applications, the pipeline converts YOLOv11 bounding-box annotations into standardized sign crops, trains a regularized multi-block Convolutional Neural Network (CNN), evaluates generalization on an unseen test set, and runs **full-screen real-time webcam/video inference with dynamic bounding boxes**.

---

## 🎯 Key Highlights

| Metric / Feature | Result |
| :--- | :--- |
| **Best Validation Accuracy** | **99.16%** (`val_loss: 0.1294`) |
| **Held-Out Test Accuracy** | **96.77%** (60 / 62 correct across 13 classes) |
| **Macro / Weighted F1-Score** | **97.15%** / **96.80%** |
| **CPU Inference Latency** | **4.26 ms / image** (batch eval) · **~34–59 ms / frame** (dynamic scene detection) |
| **Model Size** | **306,925 parameters** (`1.17 MB` trainable footprint) |
| **Real-Time Camera Mode** | **Full-screen OpenCV HUD** + **dynamic HSV/contour bounding boxes** + temporal smoothing |

---

## 🧠 System Architecture

<p align="center">
  <img src="outputs/system_architecture.png" alt="Traffic Sign Classification System Architecture" width="100%"/>
</p>

### How the System Works (In Simple Terms)
1. **Data Acquistion:** Collects labeled street photos containing 13 everyday traffic sign categories, separated into training, validation, and unseen test sets.
2. **Image Preprocessing:** Automatically locates and crops each traffic sign from the road scene, standardizes its size and color format, and ensures every sign category is fairly represented.
3. **CNN Model Training:** Trains a Convolutional Neural Network (CNN) to recognize visual patterns—such as sign shapes (octagons, triangles, circles), borders, symbols, and colors—while practicing on realistic variations like slight tilts and lighting changes.
4. **Trained Classifier:** Saves the best-performing classifier so it can make fast, accurate predictions on standard hardware.
5. **Evaluation & Live Detection:**
   - **Quality Report:** Measures reliability on completely unseen road signs using accuracy scores, a confusion matrix, and sample prediction previews.
   - **Live Camera Recognition:** Scans live webcam or video feeds in **full-screen mode**, finds traffic signs dynamically anywhere in the frame, and draws a live bounding box with the sign name and confidence score.

---

## 📊 Dataset & Class Distribution

Built from `traffic road signs.v4i.yolov11` covering **13 road-sign classes**:
`Ahead Only`, `Animal Crossing`, `Dead End`, `Give Way`, `No Entry`, `No Horn`, `Parking`, `RoadWork`, `Roundabout`, `SpeedBreaker`, `SpeedLimit 50`, `StopSign`, and `TrafficLight`.

- **Train:** `484` cropped sign instances (all 13 classes)
- **Validation:** `119` cropped sign instances (scene-level stratified split of `train + valid`, zero scene leakage)
- **Test:** `62` strictly unseen sign instances from `test/` (all 13 classes)

<p align="center">
  <img src="outputs/dataset_distribution.png" alt="Traffic Sign Dataset Class Distribution" width="85%"/>
</p>

---

## 📈 Training & Evaluation Visualizations

### 1. Training & Validation Accuracy / Loss Curves
Training and validation accuracy climb steadily together without overfitting, reaching **99.16%** validation accuracy.

<p align="center">
  <img src="outputs/training_curves.png" alt="Training and Validation Accuracy and Loss Curves" width="90%"/>
</p>

### 2. Held-Out Test Set Confusion Matrix (`96.77% Accuracy`)
<p align="center">
  <img src="outputs/confusion_matrix.png" alt="Test Set Confusion Matrix" width="75%"/>
</p>

### 3. Sample Test Predictions Grid
<p align="center">
  <img src="outputs/test_predictions.png" alt="Sample Test Predictions Grid" width="90%"/>
</p>

### 4. Dynamic Sign Localization & Real-Time Recognition
Instead of a fixed center box, `src/predict_realtime.py` uses saturated HSV traffic-sign color proposals, contour solidity/aspect filtering, NMS, and batched TensorFlow inference to draw **dynamic bounding boxes** directly over detected signs in **full-screen** camera mode:

<p align="center">
  <img src="outputs/sample_dynamic_detection.png" alt="Dynamic Sign Detection Preview" width="48%"/>
</p>

---

## 📋 Per-Class Test Performance (`62` Unseen Samples)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Ahead Only | 1.0000 | 0.8571 | 0.9231 | 7 |
| Animal Crossing | 1.0000 | 1.0000 | 1.0000 | 5 |
| Dead End | 1.0000 | 1.0000 | 1.0000 | 4 |
| Give Way | 1.0000 | 1.0000 | 1.0000 | 3 |
| No Entry | 0.8000 | 1.0000 | 0.8889 | 4 |
| No Horn | 1.0000 | 1.0000 | 1.0000 | 4 |
| Parking | 1.0000 | 1.0000 | 1.0000 | 7 |
| RoadWork | 1.0000 | 1.0000 | 1.0000 | 5 |
| Roundabout | 1.0000 | 1.0000 | 1.0000 | 3 |
| SpeedBreaker | 1.0000 | 0.8333 | 0.9091 | 6 |
| SpeedLimit 50 | 1.0000 | 1.0000 | 1.0000 | 5 |
| StopSign | 0.8333 | 1.0000 | 0.9091 | 5 |
| TrafficLight | 1.0000 | 1.0000 | 1.0000 | 4 |
| **Overall Accuracy / Macro Avg** | **0.9718** | **0.9762** | **0.9715** | **62** |

---

## 📁 Repository Structure

```text
Traffic_Sign_classification/
├── app.py                              # Unified CLI entry point
├── requirements.txt                    # Python dependencies
├── README.md                           # Project overview & visual report
├── traffic road signs.v4i.yolov11/     # Raw YOLOv11 dataset (13 classes)
├── src/
│   ├── __init__.py
│   ├── config.py                       # Paths, hyperparameters & Keras cache setup
│   ├── preprocess.py                   # YOLOv11 crop extraction, RGB resize, [0,1] norm & stratified split
│   ├── model.py                        # TrafficSignCNN & MobileNetV2 builders
│   ├── train.py                        # Augmentation, class weighting, callbacks & curve plots
│   ├── evaluate.py                     # Test evaluation, latency benchmark & confusion matrix
│   └── predict_realtime.py             # Dynamic bounding-box detector & full-screen OpenCV HUD
├── models/
│   ├── traffic_sign_cnn.keras          # Trained TensorFlow model (96.77% test accuracy)
│   └── class_names.json                # Ordered 13-class label mapping
├── outputs/
│   ├── system_architecture.png         # Monochrome end-to-end system architecture diagram
│   ├── dataset_distribution.png        # Class distribution across train/val/test
│   ├── training_curves.png             # Accuracy & loss curves
│   ├── confusion_matrix.png            # Test set confusion matrix
│   ├── test_predictions.png            # 4x4 visual predictions grid
│   ├── sample_dynamic_detection.png    # Dynamic bounding-box detection demo
│   ├── training_history.csv            # Epoch-level training metrics
│   ├── classification_report.txt       # Per-class precision/recall/F1 report
│   └── evaluation_summary.json         # Structured evaluation metrics
└── tests/
    └── test_pipeline.py                # Automated end-to-end verification tests
```

---

## 🚀 Setup & Quickstart

### 1. Environment Setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Full Pipeline (Preprocess → Train → Evaluate)
```powershell
python app.py all --epochs 80
```

### 3. Run Individual Stages
```powershell
python app.py preprocess
python app.py train --epochs 80 --batch-size 32
python app.py evaluate --split test
```

### 4. Real-Time Camera & Image Inference
```powershell
# Full-screen live webcam detection with dynamic sign bounding boxes
# Controls: [F] Toggle Fullscreen/Windowed  |  [D] Toggle Candidate Proposals  |  [Q / Esc] Quit
python app.py predict --camera 0 --threshold 0.85

# Start in windowed mode instead of full-screen
python app.py predict --camera 0 --windowed

# Detect dynamic sign boxes on a full scene image and save preview
python app.py predict --image "traffic road signs.v4i.yolov11\test\images\11_PNG.rf.212949d2a8b63558db9f4b21c685ec4b.jpg" --detect --save-annotated outputs\preview.png

# Classify a cropped sign image
python app.py predict --image "data\processed\test\StopSign\test_StopSign_1_jpg.rf.a4ed9df86b8f3c675aab6cc1c371a939_b0.png"
```

### 5. Run Automated Verification Tests
```powershell
python -m unittest discover -s tests -v
```
