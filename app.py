"""Local Flask web app for interactive soil type classification."""

from __future__ import annotations

import io
import json
import os

from flask import Flask, jsonify, render_template_string, request
from flask_cors import CORS
from PIL import Image

from predict import DEFAULT_MODEL_PATH, SoilClassifier

app = Flask(__name__)
CORS(app)

_classifier: SoilClassifier | None = None
_report: dict | None = None

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Soil Type Classifier</title>
  <style>
    :root {
      --bg: #f6f3ee;
      --card: #ffffff;
      --ink: #241e19;
      --muted: #6c6258;
      --border: #e2dad0;
      --accent: #3d6b4f;
      --accent-dark: #2c513a;
      --warn-bg: #fff8e6;
      --warn-border: #e6c675;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.5;
    }
    .container {
      max-width: 960px;
      margin: 0 auto;
      padding: 28px 20px 48px;
    }
    header {
      margin-bottom: 24px;
    }
    header h1 {
      margin: 0 0 6px;
      font-size: 1.85rem;
      letter-spacing: -0.02em;
    }
    header p {
      margin: 0;
      color: var(--muted);
    }
    .meta-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 12px;
      font-size: 0.85rem;
    }
    .chip {
      background: var(--card);
      border: 1px solid var(--border);
      padding: 4px 10px;
      border-radius: 999px;
      color: var(--muted);
    }
    .grid {
      display: grid;
      grid-template-columns: 1fr 1.15fr;
      gap: 20px;
      align-items: start;
    }
    @media (max-width: 780px) {
      .grid { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px;
      box-shadow: 0 2px 10px rgba(36, 30, 25, 0.04);
    }
    .dropzone {
      border: 2px dashed #c9bfb2;
      border-radius: 12px;
      padding: 24px 16px;
      text-align: center;
      cursor: pointer;
      transition: border-color 0.15s ease, background 0.15s ease;
      background: #faf8f5;
    }
    .dropzone.dragover {
      border-color: var(--accent);
      background: #eff5f1;
    }
    .dropzone input { display: none; }
    .preview-wrap {
      margin-top: 14px;
      display: none;
      text-align: center;
    }
    .preview-wrap img {
      max-width: 100%;
      max-height: 280px;
      border-radius: 10px;
      border: 1px solid var(--border);
      object-fit: cover;
    }
    button.primary {
      margin-top: 14px;
      width: 100%;
      padding: 12px 16px;
      font-size: 0.98rem;
      font-weight: 600;
      border: none;
      border-radius: 10px;
      background: var(--accent);
      color: #fff;
      cursor: pointer;
      transition: background 0.15s ease;
    }
    button.primary:hover:not(:disabled) { background: var(--accent-dark); }
    button.primary:disabled { opacity: 0.55; cursor: not-allowed; }
    .error {
      margin-top: 12px;
      color: #9b2c2c;
      font-size: 0.9rem;
    }
    .empty-state {
      color: var(--muted);
      padding: 36px 12px;
      text-align: center;
    }
    .pred-header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      margin-bottom: 10px;
    }
    .pred-title {
      font-size: 1.55rem;
      font-weight: 700;
      margin: 0;
    }
    .conf-badge {
      font-weight: 700;
      font-size: 1rem;
      padding: 4px 10px;
      border-radius: 8px;
      background: #edf4ef;
      color: var(--accent-dark);
      white-space: nowrap;
    }
    .warn-box {
      background: var(--warn-bg);
      border: 1px solid var(--warn-border);
      border-radius: 8px;
      padding: 8px 12px;
      font-size: 0.88rem;
      margin-bottom: 14px;
    }
    .bars { margin: 14px 0 18px; }
    .bar-row {
      display: grid;
      grid-template-columns: 120px 1fr 52px;
      align-items: center;
      gap: 10px;
      margin-bottom: 8px;
      font-size: 0.88rem;
    }
    .bar-track {
      height: 10px;
      border-radius: 999px;
      background: #efeae2;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      border-radius: 999px;
      transition: width 0.35s ease;
    }
    .info-grid {
      border-top: 1px solid var(--border);
      padding-top: 14px;
      font-size: 0.9rem;
    }
    .info-grid p { margin: 6px 0; }
    .crops {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 8px;
    }
    .crop-tag {
      background: #f3efe8;
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 2px 10px;
      font-size: 0.82rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Soil Type Classifier</h1>
      <p>Upload a close-up photo of soil to predict its type across 6 classes.</p>
      <div class="meta-strip">
        <span class="chip">Model: {{ model_name }}</span>
        {% if cv_acc %}
        <span class="chip">CV Accuracy: {{ cv_acc }}</span>
        <span class="chip">CV Macro-F1: {{ cv_f1 }}</span>
        {% endif %}
        <span class="chip">Classes: 6</span>
      </div>
    </header>

    <div class="grid">
      <section class="card">
        <div id="dropzone" class="dropzone">
          <input id="fileInput" type="file" accept="image/*" />
          <p style="margin:0 0 4px;font-weight:600;">Drop a soil image here or click to browse</p>
          <p style="margin:0;color:var(--muted);font-size:0.85rem;">PNG, JPG, WebP, or BMP</p>
        </div>
        <div id="previewWrap" class="preview-wrap">
          <img id="previewImg" alt="Soil preview" />
        </div>
        <button id="predictBtn" class="primary" disabled>Classify Soil</button>
        <div id="errorMsg" class="error"></div>
      </section>

      <section class="card" id="resultCard">
        <div class="empty-state">
          Upload an image and click <strong>Classify Soil</strong> to see the prediction, probability breakdown, and soil characteristics.
        </div>
      </section>
    </div>
  </div>

  <script>
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const previewWrap = document.getElementById("previewWrap");
    const previewImg = document.getElementById("previewImg");
    const predictBtn = document.getElementById("predictBtn");
    const errorMsg = document.getElementById("errorMsg");
    const resultCard = document.getElementById("resultCard");
    let selectedFile = null;

    function selectFile(file) {
      if (!file || !file.type.startsWith("image/")) {
        errorMsg.textContent = "Please choose a valid image file.";
        return;
      }
      errorMsg.textContent = "";
      selectedFile = file;
      previewImg.src = URL.createObjectURL(file);
      previewWrap.style.display = "block";
      predictBtn.disabled = false;
    }

    dropzone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", (e) => selectFile(e.target.files[0]));
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      selectFile(e.dataTransfer.files[0]);
    });

    predictBtn.addEventListener("click", async () => {
      if (!selectedFile) return;
      predictBtn.disabled = true;
      predictBtn.textContent = "Classifying...";
      errorMsg.textContent = "";
      const formData = new FormData();
      formData.append("image", selectedFile);

      try {
        const res = await fetch("/predict", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Prediction failed.");
        renderResult(data);
      } catch (err) {
        errorMsg.textContent = err.message;
      } finally {
        predictBtn.disabled = false;
        predictBtn.textContent = "Classify Soil";
      }
    });

    function escapeHtml(text) {
      const div = document.createElement("div");
      div.textContent = text;
      return div.innerHTML;
    }

    function renderResult(data) {
      const info = data.soil_info || {};
      const warn = data.low_confidence
        ? `<div class="warn-box">Low confidence prediction — double-check image lighting/framing or compare the top candidates below.</div>`
        : "";
      const bars = (data.probabilities || []).map((p) => `
        <div class="bar-row">
          <span>${escapeHtml(p.display_name)}</span>
          <div class="bar-track">
            <div class="bar-fill" style="width:${(p.probability * 100).toFixed(1)}%;background:${escapeHtml(p.hex_accent || '#3d6b4f')}"></div>
          </div>
          <span style="text-align:right;font-variant-numeric:tabular-nums;">${(p.probability * 100).toFixed(1)}%</span>
        </div>
      `).join("");
      const crops = (info.suitable_crops || []).map((c) => `<span class="crop-tag">${escapeHtml(c)}</span>`).join("");
      resultCard.innerHTML = `
        <div class="pred-header">
          <h2 class="pred-title" style="color:${escapeHtml(info.hex_accent || '#241e19')}">${escapeHtml(data.display_name)}</h2>
          <span class="conf-badge">${(data.confidence * 100).toFixed(1)}%</span>
        </div>
        ${warn}
        <p style="margin:0 0 10px;color:var(--muted);font-size:0.92rem;">${escapeHtml(info.summary || "")}</p>
        <div class="bars">${bars}</div>
        <div class="info-grid">
          <p><strong>Color:</strong> ${escapeHtml(info.color || "N/A")}</p>
          <p><strong>Texture:</strong> ${escapeHtml(info.texture || "N/A")}</p>
          <p><strong>Drainage:</strong> ${escapeHtml(info.drainage || "N/A")}</p>
          <p><strong>Fertility:</strong> ${escapeHtml(info.fertility || "N/A")}</p>
          ${crops ? `<p style="margin-bottom:4px;"><strong>Suitable crops:</strong></p><div class="crops">${crops}</div>` : ""}
        </div>
      `;
    }
  </script>
</body>
</html>
"""


def get_classifier() -> SoilClassifier:
    global _classifier
    if _classifier is None:
        _classifier = SoilClassifier(DEFAULT_MODEL_PATH)
    return _classifier


def get_report() -> dict:
    global _report
    if _report is None:
        report_path = os.path.join(os.path.dirname(DEFAULT_MODEL_PATH), "training_report.json")
        if os.path.exists(report_path):
            with open(report_path, "r", encoding="utf-8") as f:
                _report = json.load(f)
        else:
            _report = {}
    return _report


@app.get("/")
def index():
    clf = get_classifier()
    rep = get_report()
    best = rep.get("best_model", {})
    cv_acc = f"{best['accuracy_mean'] * 100:.1f}%" if "accuracy_mean" in best else None
    cv_f1 = f"{best['macro_f1_mean'] * 100:.1f}%" if "macro_f1_mean" in best else None
    return render_template_string(HTML_TEMPLATE, model_name=clf.model_name, cv_acc=cv_acc, cv_f1=cv_f1)


@app.get("/health")
def health():
    clf = get_classifier()
    return jsonify({"status": "ok", "model": clf.model_name, "classes": clf.class_names})


@app.post("/predict")
def predict_endpoint():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided under form field 'image'."}), 400
    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400
    try:
        raw = file.read()
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            result = get_classifier().predict(img, top_k=6)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": f"Could not process image: {exc}"}), 400


if __name__ == "__main__":
    print("Loading soil classifier model...")
    get_classifier()
    print("Starting server at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
