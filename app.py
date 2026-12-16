"""Gradio web demo: facial expression recognition with YOLO26.

Two-stage pipeline:
  1. YuNet (OpenCV) finds faces in the frame.
  2. Each face is cropped with a margin (the model was trained on pre-cropped
     faces) and classified by the fine-tuned YOLO26n model, exported to ONNX.

Runs on onnxruntime (no PyTorch), so it fits in a 512 MB free-tier container.

Run locally:   pip install -r requirements-app.txt && python app.py
Deployed on:   Render (see render.yaml)
"""
import html
import os
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
EXPRESSION_WEIGHTS = ROOT / "weights" / "best.onnx"
FACE_WEIGHTS = ROOT / "weights" / "face_detection_yunet_2023mar.onnx"
GITHUB_URL = "https://github.com/Jyoart11/Expression_Detection_system"
IMGSZ = 320
MAX_FACES = 5
NAMES = ["Anger", "Contempt", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# One colour per emotion: (base for bars/boxes, deep shade for text on tints)
EMOTION_COLORS = {
    "Anger":    ("#E5484D", "#A61E24"),
    "Contempt": ("#A144AF", "#74297F"),
    "Disgust":  ("#5C9E31", "#3B6A1C"),
    "Fear":     ("#0F9D8F", "#0A6A61"),
    "Happy":    ("#F2B705", "#7F5A00"),
    "Neutral":  ("#7B8494", "#454C59"),
    "Sad":      ("#3B73E6", "#1D4CB0"),
    "Surprise": ("#F2711C", "#A3460A"),
}

session = ort.InferenceSession(str(EXPRESSION_WEIGHTS), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
face_detector = cv2.FaceDetectorYN.create(str(FACE_WEIGHTS), "", (320, 320), 0.7)


# --------------------------------------------------------------------------- model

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


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    return tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))


def draw_face(img: np.ndarray, box: tuple[int, int, int, int], label: str, score: float) -> None:
    """Draw the face box and a filled label tag in the emotion's colour (img is RGB)."""
    x1, y1, x2, y2 = box
    color = hex_to_rgb(EMOTION_COLORS[label][0])
    long_side = max(img.shape[:2])
    t = max(2, long_side // 250)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, t, cv2.LINE_AA)
    text = f"{label} {score:.0%}"
    scale = max(0.55, long_side / 1100)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 1)
    pad = int(th * 0.5)
    top = y1 - th - 2 * pad if y1 - th - 2 * pad > 0 else y1
    cv2.rectangle(img, (x1, top), (x1 + tw + 2 * pad, top + th + 2 * pad), color, -1)
    text_color = (20, 22, 26) if label == "Happy" else (255, 255, 255)
    cv2.putText(img, text, (x1 + pad, top + th + pad - 1), cv2.FONT_HERSHEY_DUPLEX,
                scale, text_color, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- views

def spectrum_html() -> str:
    segments = "".join(
        f'<li style="--emo:{base}"><span class="swatch"></span>{name}</li>'
        for name, (base, _) in EMOTION_COLORS.items()
    )
    return f"""
<header class="masthead">
  <div class="masthead-row">
    <div>
      <h1>Facial Expression Recognition</h1>
      <p class="lede">Take a photo or upload one. The app finds each face and reads which of eight
      expressions it shows, using a YOLO26n model fine-tuned on 25,000 AffectNet faces.</p>
    </div>
    <a class="repo-link" href="{GITHUB_URL}" target="_blank" rel="noopener">
      <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path fill="currentColor" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
      Code &amp; write-up
    </a>
  </div>
  <ul class="spectrum" aria-label="Emotion colour key">{segments}</ul>
</header>"""


def empty_result_html(message: str = "Your result will appear here.") -> str:
    dots = "".join(f'<span style="--emo:{b}"></span>' for b, _ in EMOTION_COLORS.values())
    return f"""
<div class="result result-empty">
  <div class="dots" aria-hidden="true">{dots}</div>
  <p class="empty-title">{html.escape(message)}</p>
  <p class="empty-hint">Look straight at the camera in good light. Clear, exaggerated expressions such as
  surprise or happiness read best.</p>
</div>"""


def result_html(scores: dict[str, float], face_count: int, detected: bool) -> str:
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    top, top_score = ranked[0]
    base, deep = EMOTION_COLORS[top]
    if detected:
        meta = "Largest face" if face_count > 1 else "1 face found"
        if face_count > 1:
            meta += f" of {face_count} found"
    else:
        meta = "No face found, so the whole image was read"
    rows = "".join(
        f"""<li style="--emo:{EMOTION_COLORS[name][0]};--w:{max(score, 0.004) * 100:.1f}%">
              <span class="bar-name">{name}</span>
              <span class="bar-track"><span class="bar-fill"></span></span>
              <span class="bar-value">{score * 100:.0f}%</span>
            </li>"""
        for name, score in ranked
    )
    return f"""
<div class="result" style="--emo:{base};--emo-deep:{deep}">
  <div class="verdict">
    <span class="verdict-swatch" aria-hidden="true"></span>
    <div>
      <p class="verdict-meta">{meta}</p>
      <p class="verdict-name">{top}</p>
    </div>
    <p class="verdict-score"><span>{top_score * 100:.0f}</span>%</p>
  </div>
  <ul class="bars" aria-label="Score for each expression">{rows}</ul>
</div>"""


FACTS_HTML = """
<footer class="facts">
  <dl>
    <div><dt>Test accuracy</dt><dd>25.3% top-1 <small>(chance 12.5%)</small></dd></div>
    <div><dt>Test mAP@50</dt><dd>0.519</dd></div>
    <div><dt>Model</dt><dd>YOLO26n, 2.4M params, ONNX</dd></div>
    <div><dt>Face detector</dt><dd>OpenCV YuNet</dd></div>
  </dl>
  <p>A portfolio project trained for 6 epochs on a CPU laptop, so expect mistakes.
  Photos are processed in memory and never stored.</p>
</footer>"""


# --------------------------------------------------------------------------- handler

def predict(image_rgb: np.ndarray | None):
    if image_rgb is None:
        return gr.update(value=None, visible=False), empty_result_html("Take a photo or upload one first.")

    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    boxes = detect_faces(bgr)
    detected = bool(boxes)
    if not detected:  # treat the whole image as a pre-cropped face
        h, w = bgr.shape[:2]
        boxes = [(0, 0, w, h)]

    annotated = image_rgb.copy()
    first_scores = None
    for box in boxes:
        x1, y1, x2, y2 = box
        scores = classify_face(bgr[y1:y2, x1:x2])
        first_scores = first_scores or scores
        label = max(scores, key=scores.get)
        if detected:
            draw_face(annotated, box, label, scores[label])

    return gr.update(value=annotated, visible=True), result_html(first_scores, len(boxes), detected)


# --------------------------------------------------------------------------- theme

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    font=["ui-sans-serif", "system-ui", "Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif"],
).set(
    body_background_fill="#F3F4F7",
    body_text_color="#15171C",
    block_background_fill="#FFFFFF",
    block_border_width="0px",
    block_shadow="0 1px 2px rgba(21,23,28,.05), 0 8px 24px -12px rgba(21,23,28,.18)",
    block_label_background_fill="#FFFFFF",
    block_label_text_color="#565C66",
    block_title_text_color="#15171C",
    button_primary_background_fill="#15171C",
    button_primary_background_fill_hover="#2B2F38",
    button_primary_text_color="#FFFFFF",
    button_large_radius="12px",
    button_large_text_weight="600",
)

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; padding: 32px 24px 48px !important; }
footer:not(.facts) { display: none !important; }
::selection { background: #FBE7A1; color: #15171C; }
:focus-visible { outline: 3px solid #3B73E6 !important; outline-offset: 2px; }
html { scrollbar-color: #C5CAD3 transparent; }

/* masthead */
.masthead { padding: 0 0 6px; }
.masthead-row { display: flex; gap: 24px; align-items: flex-start; justify-content: space-between; }
.masthead h1 { font-size: clamp(1.9rem, 3.4vw, 2.6rem); line-height: 1.1; letter-spacing: -0.025em;
  font-weight: 750; margin: 0 0 10px; color: #15171C; text-wrap: balance; }
.masthead .lede { margin: 0; max-width: 62ch; color: #4E5561; font-size: 1.02rem; line-height: 1.55; }
.repo-link { flex: none; display: inline-flex; align-items: center; gap: 8px; padding: 9px 14px;
  border-radius: 10px; border: 1px solid #D5D9E0; background: #fff; color: #15171C !important;
  font-weight: 600; font-size: .92rem; text-decoration: none !important;
  transition: border-color .2s, box-shadow .2s; }
.repo-link:hover { border-color: #15171C; box-shadow: 0 4px 14px -6px rgba(21,23,28,.35); }
.spectrum { list-style: none; display: grid; grid-template-columns: repeat(8, 1fr); gap: 6px;
  margin: 26px 0 0; padding: 0; }
.spectrum li { font-size: .8rem; font-weight: 600; color: #3A404B; margin: 0; }
.spectrum .swatch { display: block; height: 10px; border-radius: 99px; background: var(--emo); margin-bottom: 7px; }

/* columns as panels */
#workspace { gap: 20px !important; }
#workspace > .column { background: #fff !important; border-radius: 18px !important; padding: 20px !important;
  gap: 14px !important; box-shadow: 0 1px 2px rgba(21,23,28,.05), 0 12px 32px -16px rgba(21,23,28,.24) !important; }
#workspace .block { box-shadow: none !important; }
.gradio-container .html-container { padding: 0 !important; }
.panel-title { font-size: 1.05rem; font-weight: 700; margin: 2px 2px 4px; color: #15171C; }
.panel-note { font-size: .88rem; color: #5A616D; margin: 2px 2px 0; line-height: 1.5; }

/* result */
.result { border-radius: 14px; padding: 18px 18px 14px;
  background: color-mix(in srgb, var(--emo, #7B8494) 12%, #fff); }
.verdict { display: grid; grid-template-columns: auto 1fr auto; gap: 14px; align-items: center; }
.verdict-swatch { width: 44px; height: 44px; border-radius: 12px; background: var(--emo);
  box-shadow: 0 6px 16px -6px var(--emo); }
.verdict-meta { margin: 0; font-size: .85rem; color: color-mix(in srgb, var(--emo-deep) 70%, #15171C); }
.verdict-name { margin: 0; font-size: 2.1rem; line-height: 1.05; font-weight: 800;
  letter-spacing: -0.03em; color: var(--emo-deep); }
.verdict-score { margin: 0; font-weight: 700; color: var(--emo-deep); font-size: 1.1rem;
  font-variant-numeric: tabular-nums; }
.verdict-score span { font-size: 2.1rem; letter-spacing: -0.03em; }
.bars { list-style: none; margin: 16px 0 0; padding: 14px 0 0; display: grid; gap: 9px;
  border-top: 1px solid color-mix(in srgb, var(--emo) 25%, #fff); }
.bars li { display: grid; grid-template-columns: 78px 1fr 44px; gap: 12px; align-items: center; margin: 0; }
.bar-name { font-size: .88rem; font-weight: 600; color: #2A2F38; }
.bar-track { height: 10px; border-radius: 99px; background: rgba(21,23,28,.08); overflow: hidden; }
.bar-fill { display: block; height: 100%; width: var(--w); border-radius: 99px; background: var(--emo);
  transform-origin: left; animation: grow .9s cubic-bezier(.16,1,.3,1) both; }
.bars li:nth-child(2) .bar-fill { animation-delay: .04s } .bars li:nth-child(3) .bar-fill { animation-delay: .08s }
.bars li:nth-child(4) .bar-fill { animation-delay: .12s } .bars li:nth-child(n+5) .bar-fill { animation-delay: .16s }
.bar-value { text-align: right; font-size: .88rem; font-variant-numeric: tabular-nums; color: #3A404B; }
@keyframes grow { from { transform: scaleX(.02); } to { transform: scaleX(1); } }
@media (prefers-reduced-motion: reduce) { .bar-fill { animation: none; } }

.result-empty { background: #F6F7F9; text-align: center; padding: 34px 22px; }
.dots { display: inline-flex; gap: 6px; margin-bottom: 14px; }
.dots span { width: 12px; height: 12px; border-radius: 99px; background: var(--emo); }
.empty-title { margin: 0 0 6px; font-weight: 700; font-size: 1.05rem; color: #15171C; }
.empty-hint { margin: 0 auto; max-width: 42ch; font-size: .9rem; color: #5A616D; line-height: 1.5; }

/* facts */
.facts { padding: 10px 0 0; }
.facts dl { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 0 0 12px;
  padding: 16px 0; border-top: 1px solid #DDE1E7; border-bottom: 1px solid #DDE1E7; }
.facts dt { font-size: .8rem; color: #5A616D; margin-bottom: 3px; }
.facts dd { margin: 0; font-weight: 650; font-size: .98rem; color: #15171C; font-variant-numeric: tabular-nums; }
.facts dd small { font-weight: 500; color: #5A616D; }
.facts p { margin: 0; font-size: .86rem; color: #5A616D; }

@media (max-width: 760px) {
  .gradio-container { padding: 20px 14px 32px !important; }
  .masthead-row { flex-direction: column; gap: 14px; }
  .spectrum { grid-template-columns: repeat(4, 1fr); row-gap: 12px; }
  .facts dl { grid-template-columns: repeat(2, 1fr); }
  .verdict-name, .verdict-score span { font-size: 1.7rem; }
}
"""

with gr.Blocks(title="Facial Expression Recognition · YOLO26") as demo:
    gr.HTML(spectrum_html())
    with gr.Row(equal_height=False, elem_id="workspace"):
        with gr.Column(scale=1):
            gr.HTML('<p class="panel-title">Your photo</p>')
            inp = gr.Image(sources=["webcam", "upload"], type="numpy", show_label=False, height=380)
            btn = gr.Button("Detect expression", variant="primary", size="lg")
            gr.HTML('<p class="panel-note">Allow camera access when the browser asks, or switch to '
                    'upload. One clear, front-facing face works best.</p>')
        with gr.Column(scale=1):
            gr.HTML('<p class="panel-title">Result</p>')
            out_html = gr.HTML(empty_result_html())
            out_img = gr.Image(show_label=False, height=320, interactive=False, visible=False)
    gr.HTML(FACTS_HTML)

    btn.click(predict, inputs=inp, outputs=[out_img, out_html])
    inp.upload(predict, inputs=inp, outputs=[out_img, out_html])


if __name__ == "__main__":
    demo.launch(
        server_name=os.getenv("HOST", "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
        theme=THEME,
        css=CSS,
    )
