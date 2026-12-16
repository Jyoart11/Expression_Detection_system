# Facial Expression Recognition with YOLO26

<p align="center">
  <a href="https://expression-detection-9hsd.onrender.com">
    <img src="https://img.shields.io/badge/🚀_Try_the_Live_Demo-expression--detection--9hsd.onrender.com-46E3B7?style=for-the-badge&logo=render&logoColor=white" alt="Try the live demo">
  </a>
</p>

> **👉 [Live demo: https://expression-detection-9hsd.onrender.com](https://expression-detection-9hsd.onrender.com)**
> Open the link, take a webcam photo or upload a picture, and the app detects the face and predicts its expression.
> *It runs on Render's free tier, so the first load after a period with no visitors can take about 30–60 seconds while the server wakes up.*

<p align="center">
  <a href="https://expression-detection-9hsd.onrender.com">
    <img src="assets/demo_screenshot.png" alt="Screenshot of the live demo: a photo of a smiling woman is detected as Happy at 92%, with a colour-coded score bar for each of the 8 expressions" width="900">
  </a>
  <br>
  <sub>The live web app. Each expression has its own colour, used in the key, the score bars and the face box. Demo photo: <a href="https://commons.wikimedia.org/wiki/File:Smiling_woman_with_a_phone_(Unsplash).jpg">Wikimedia Commons</a>, CC0.</sub>
</p>

An end-to-end computer vision pipeline that recognises **8 facial expressions** (Anger, Contempt, Disgust, Fear, Happy, Neutral, Sad, Surprise). It covers dataset validation, transfer learning, held-out evaluation and **real-time webcam inference**. The model is a **YOLO26n** detector fine-tuned on a 25k-image AffectNet export.

![Python](https://img.shields.io/badge/Python-3.12-blue) ![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4-purple) ![PyTorch](https://img.shields.io/badge/PyTorch-2.14-orange) ![License](https://img.shields.io/badge/code-MIT-green)

## Highlights

- **Full lifecycle:** data checks → smoke test → resumable training → test-set evaluation → live demo
- **Honest evaluation:** reports top-1 accuracy alongside mAP, because mAP flatters a whole-image task (see [Findings](#key-findings))
- **Trained on a CPU-only laptop:** 7 epochs at 320 px. The [write-up](docs/YOLO26_Expression_Recognition_Demo.pdf) explains each compute trade-off
- **Ready to run:** trained weights are in [`weights/best.pt`](weights/best.pt) (5.4 MB)
- **[Deployed web app](https://expression-detection-9hsd.onrender.com):** a two-stage pipeline (YuNet face detector, then expression model) exported to ONNX. It runs without PyTorch in about 300 MB of RAM on a free Render instance

## Results

Best checkpoint: epoch 6. Results on the **held-out test split** of 2,725 images, which played no part in training or checkpoint selection:

| Metric | Value |
|---|---|
| mAP@50 | **0.519** |
| Precision / Recall | 0.486 / 0.582 |
| Top-1 accuracy | **25.3%** (chance: 12.5%) |
| Inference (CPU, 320 px) | ~94 ms / image |

| Class | Precision | Recall | mAP@50 |
|---|---|---|---|
| Fear | 0.66 | 0.71 | 0.71 |
| Anger | 0.57 | 0.63 | 0.63 |
| Contempt | 0.55 | 0.61 | 0.62 |
| Surprise | 0.53 | 0.62 | 0.58 |
| Sad | 0.48 | 0.65 | 0.53 |
| Disgust | 0.51 | 0.56 | 0.51 |
| Happy | 0.35 | 0.42 | 0.35 |
| Neutral | 0.24 | 0.47 | 0.22 |

### Training curves

![Training curves](assets/training_curves.png)

Validation mAP@50 rose from 0.31 to 0.50 over 6 epochs. Training loss is still falling, so the model is undertrained rather than at its limit.

### Confusion matrix (test split)

![Confusion matrix](assets/confusion_matrix_normalized.png)

## Key findings

1. **The task is really classification.** The dataset check ([`scripts/check_dataset.py`](scripts/check_dataset.py)) showed that every label is a box covering the whole image (`0.5 0.5 1 1`), because the faces are pre-cropped. A YOLO classifier (`yolo26n-cls`), or a face detector followed by an expression classifier, fits this data better.
2. **mAP overstates quality here.** mAP rewards ranking the correct class anywhere in the score list, so it reads 0.52 while top-1 accuracy is 25%. For classification-style problems I report accuracy and the confusion matrix.
3. **Compute was the bottleneck.** On CPU each epoch took about 5 hours at 320 px with batch size 2. A GPU, full 512 px resolution and more epochs are the clearest next step.

## Project structure

```
├── app.py                    # Gradio web demo (face detection + ONNX expression model)
├── render.yaml               # Render deployment blueprint
├── requirements-app.txt      # lightweight web-app dependencies (no PyTorch)
├── data.yaml                 # dataset config (8 classes)
├── scripts/
│   ├── check_dataset.py      # label/image pairing, class balance, box geometry
│   ├── train.py              # fine-tune YOLO26n (smoke test, main run, resume)
│   ├── evaluate.py           # test-split mAP + top-1 accuracy from confusion matrix
│   ├── webcam_demo.py        # real-time inference (webcam / video / image)
│   └── plot_results.py       # training curves from results.csv
├── weights/                  # best.pt (trained, epoch 6), best.onnx (export), YuNet face detector
├── results/                  # metrics CSVs, run configs, evaluation plots
├── assets/                   # figures used in this README
└── docs/                     # technical walkthrough (PDF)
```

## Quick start

```bash
git clone https://github.com/Jyoart11/Expression_Detection_system.git
cd Expression_Detection_system
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# live webcam demo with the trained weights (no dataset needed)
python scripts/webcam_demo.py
```

### Run the web app locally

A hosted version is live at **https://expression-detection-9hsd.onrender.com**. To run it on your own machine:

```bash
pip install -r requirements-app.txt
python app.py          # open http://127.0.0.1:7860
```

To deploy your own copy, go to Render and choose **New → Blueprint**, then select this repo. [`render.yaml`](render.yaml) configures the rest.

### Reproduce training

1. Download the **AffectNet Expression Detection** dataset in YOLO format, for example from [Roboflow Universe](https://universe.roboflow.com/). Put the `train/`, `valid/` and `test/` folders in the repo root.
2. Run:

```bash
python scripts/check_dataset.py                       # verify the data
python scripts/train.py --epochs 1 --name smoke_test  # 1-epoch sanity run
python scripts/train.py --epochs 10 --patience 5      # main run (CPU settings)
python scripts/evaluate.py --weights runs/affectnet_yolo26n/weights/best.pt
python scripts/plot_results.py
```

On a GPU, use `--device 0 --imgsz 512 --batch 32` for much faster training at full resolution.

## Training setup

| Setting | Value |
|---|---|
| Base model | YOLO26n, COCO-pretrained (transfer learning) |
| Data | 25,014 images at 512×512: 16,971 train / 5,318 val / 2,725 test |
| Image size / batch | 320 px / 2 |
| Optimizer | AdamW (auto), lr0 ≈ 8.3e-4, 3 warm-up epochs |
| Augmentation | Ultralytics defaults (HSV jitter, horizontal flip, mosaic) |
| Early stopping | patience 5 |
| Hardware | Intel Core Ultra 5 laptop, CPU only |

## Next steps

- [ ] Train on a GPU at 512 px for 30+ epochs
- [ ] Benchmark `yolo26n-cls` on the same splits
- [ ] Two-stage pipeline (face detector, then expression classifier) for multi-face video
- [ ] Export to ONNX and measure deployment latency

## Dataset and licence

The code in this repository is MIT-licensed. The **AffectNet** images are **not included**: AffectNet is distributed for non-commercial research use only and cannot be redistributed. The model weights are shared for demonstration and research purposes.

> A. Mollahosseini, B. Hasani, M. H. Mahoor, "AffectNet: A Database for Facial Expression, Valence, and Arousal Computing in the Wild," *IEEE Transactions on Affective Computing*, 2017.
