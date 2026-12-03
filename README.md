# Real-Time Facial Emotion Recognition (FER-2013)

7-class facial emotion recognition with a real-time app for phone IP cameras, webcams, images and video. Compares a custom CNN with ResNet-18 transfer learning and exports both to ONNX for CPU inference.

## Results (FER-2013 test, 3,589 images)

| Model | Params | Accuracy | Macro-F1 | CPU latency (ONNX) | Model-only FPS |
|---|---|---|---|---|---|
| M1 custom CNN | 4.8M | 0.709 | 0.695 | 5.0 ms | 201 |
| M2 ResNet-18 (transfer) | 11.2M | 0.713 | 0.704 | 5.2 ms | 193 |

Training curves, confusion matrices, per-class F1 and misclassified samples are in `results/`; the full write-up is `report.pdf`.

## Pipeline

- Data: FER-2013 (28,697 train / 3,589 val / 3,589 test), class-imbalance handling, augmentation.
- Training: model selection on validation Macro-F1 (`src/train.py`, `notebooks/train.ipynb`).
- Deployment: YuNet face detection, alignment, ONNX Runtime inference, temporal smoothing and a confidence threshold (`src/app.py`).

## Layout

```
src/        data, model, train, predict, detector, app, analysis, benchmark
notebooks/  train.ipynb, demo.ipynb
results/    figures and metrics
weights/    YuNet face detector + model metadata (trained weights in Releases)
config.yaml
```

## Run

```bash
pip install -r requirements.txt
# download cnn.onnx / transfer.onnx (and .pt) from Releases into weights/
python src/app.py --source 192.168.1.31:8080 --model cnn
python src/app.py --source test.jpg --model transfer
python src/app.py --source 0 --model cnn
```

Dataset: https://www.kaggle.com/datasets/deadskull7/fer2013 (place at `data/fer2013.csv`).
