"""Gradio web demo: facial expression recognition with YOLO26.

Two-stage pipeline:
  1. YuNet (OpenCV) finds faces in the frame.
  2. Each face is cropped with a margin (the model was trained on pre-cropped
     faces) and classified by the fine-tuned YOLO26n model, exported to ONNX.

Runs on onnxruntime (no PyTorch), so it fits in a 512 MB free-tier container.

Run locally:   pip install -r requirements-app.txt && python app.py
Deployed on:   Render (see render.yaml)
"""
import os
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
EXPRESSION_WEIGHTS = ROOT / "weights" / "best.onnx"
FACE_WEIGHTS = ROOT / "weights" / "face_detection_yunet_2023mar.onnx"
IMGSZ = 320
MAX_FACES = 5
NAMES = ["Anger", "Contempt", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
EMOJI = {"Anger": "😠", "Contempt": "😒", "Disgust": "🤢", "Fear": "😨",
         "Happy": "😄", "Neutral": "😐", "Sad": "😢", "Surprise": "😲"}

session = ort.InferenceSession(str(EXPRESSION_WEIGHTS), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
face_detector = cv2.FaceDetectorYN.create(str(FACE_WEIGHTS), "", (320, 320), 0.7)


def detect_faces(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Return square face boxes (x1, y1, x2, y2), expanded to match the training crops."""
    h, w = bgr.shape[:2]
    face_detector.setInputSize((w, h))
    _, faces = face_detector.detect(bgr)
    if faces is None:
        return []
    boxes = []
    for x, y, fw, fh in sorted(faces[:, :4], key=lambda f: -f[2] * f[3])[:MAX_FACES]:
        cx, cy, side = x + fw / 2, y + fh / 2, max(fw, fh) * 1.5
        x1, y1 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
        x2, y2 = int(min(cx + side / 2, w)), int(min(cy + side / 2, h))
        boxes.append((x1, y1, x2, y2))
    return boxes


def classify_face(face_bgr: np.ndarray) -> dict[str, float]:
    """Per-class scores for one face crop, normalised to sum to 1."""
    rgb = cv2.cvtColor(cv2.resize(face_bgr, (IMGSZ, IMGSZ)), cv2.COLOR_BGR2RGB)
    blob = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    output = session.run(None, {input_name: blob})[0][0]  # (4 + num_classes, anchors)
    class_scores = output[4:].max(axis=1)                # best anchor per class
    class_scores = class_scores / (class_scores.sum() or 1.0)
    return dict(zip(NAMES, class_scores.tolist()))


def predict(image_rgb: np.ndarray | None):
    if image_rgb is None:
        return None, None, "Take a webcam photo or upload an image."

    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    boxes = detect_faces(bgr)
    note = f"Found {len(boxes)} face(s)."
    if not boxes:  # treat the whole image as a pre-cropped face
        h, w = bgr.shape[:2]
        boxes = [(0, 0, w, h)]
        note = "No face detected, so the whole image was classified. Works best with a clear, front-facing face."

    annotated = image_rgb.copy()
    thickness = max(2, image_rgb.shape[1] // 300)
    first_scores = None
    for x1, y1, x2, y2 in boxes:
        scores = classify_face(bgr[y1:y2, x1:x2])
        first_scores = first_scores or scores
        label = max(scores, key=scores.get)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 120), thickness)
        cv2.putText(annotated, f"{label} {scores[label]:.0%}", (x1 + 4, max(y1 - 8, 24)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 + thickness * 0.2, (0, 200, 120), thickness)

    top = max(first_scores, key=first_scores.get)
    label_output = {f"{EMOJI[k]} {k}": v for k, v in first_scores.items()}
    return annotated, label_output, f"{note} Top prediction for the largest face: **{top}**."


DESCRIPTION = """
Recognises **8 facial expressions** with a **YOLO26n** model fine-tuned on 25k AffectNet images.
Take a photo with your webcam or upload one. Faces are found with OpenCV YuNet, then each face is classified.

⚠️ This is a portfolio demo trained for 6 epochs on a CPU laptop. Test-set top-1 accuracy is about **25%**
(chance is 12.5%), so expect mistakes. Exaggerated expressions such as surprise or fear work best.
Images are processed in memory and never stored.

[Code and write-up on GitHub](https://github.com/Jyoart11/Expression_Detection_system)
"""

with gr.Blocks(title="Facial Expression Recognition · YOLO26") as demo:
    gr.Markdown("# 😄 Facial Expression Recognition with YOLO26")
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        with gr.Column():
            inp = gr.Image(sources=["webcam", "upload"], type="numpy", label="Your photo")
            btn = gr.Button("Detect expression", variant="primary")
        with gr.Column():
            out_img = gr.Image(label="Result")
            out_label = gr.Label(num_top_classes=4, label="Expression scores")
            out_note = gr.Markdown()
    btn.click(predict, inputs=inp, outputs=[out_img, out_label, out_note])
    inp.upload(predict, inputs=inp, outputs=[out_img, out_label, out_note])


if __name__ == "__main__":
    demo.launch(
        server_name=os.getenv("HOST", "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
    )
