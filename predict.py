"""CLI and reusable predictor for soil type classification."""

from __future__ import annotations

import argparse
import json
import os
import sys

import joblib
import numpy as np
from PIL import Image

from soil_features import (
    SUPPORTED_EXTENSIONS,
    DeepEmbeddingExtractor,
    extract_handcrafted_batch,
    load_rgb_image,
)
from soil_info import get_soil_info

DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "soil_classifier.joblib")


class SoilClassifier:
    """Loads the trained model artifact and predicts soil type from an image."""

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Trained model not found at '{model_path}'. Run `python train.py` first."
            )
        self.model_path = model_path
        self.artifact = joblib.load(model_path)
        self.pipeline = self.artifact["pipeline"]
        self.class_names: list[str] = self.artifact["class_names"]
        self.backbones: list[str] = self.artifact["backbones"]
        self.include_handcrafted: bool = self.artifact["include_handcrafted"]
        self.tta: str = self.artifact.get("tta", "tta4")
        self.model_name: str = self.artifact.get("model_name", "Soil Classifier")
        self.extractor = DeepEmbeddingExtractor(self.backbones) if self.backbones else None

    def _featurize(self, images: list[Image.Image]) -> np.ndarray:
        parts = []
        if self.extractor is not None:
            for bb in self.backbones:
                parts.append(self.extractor.extract_single_backbone(images, bb, tta=self.tta, batch_size=32))
        if self.include_handcrafted:
            parts.append(extract_handcrafted_batch(images))
        return np.hstack(parts).astype(np.float32)

    def predict_batch(
        self,
        sources: list[str | os.PathLike | Image.Image],
        top_k: int = 3,
        low_confidence_threshold: float = 0.45,
    ) -> list[dict]:
        images = [load_rgb_image(src) for src in sources]
        X = self._featurize(images)
        probs_batch = self.pipeline.predict_proba(X)

        results: list[dict] = []
        for src, probs in zip(sources, probs_batch):
            order = np.argsort(probs)[::-1]
            top_idx = int(order[0])
            top_label = self.class_names[top_idx]
            confidence = float(probs[top_idx])
            all_probs = [
                {
                    "label": self.class_names[int(i)],
                    "display_name": get_soil_info(self.class_names[int(i)])["display_name"],
                    "probability": round(float(probs[int(i)]), 4),
                    "hex_accent": get_soil_info(self.class_names[int(i)])["hex_accent"],
                }
                for i in order
            ]
            results.append(
                {
                    "source": str(src) if isinstance(src, (str, os.PathLike)) else "<uploaded image>",
                    "predicted_class": top_label,
                    "display_name": get_soil_info(top_label)["display_name"],
                    "confidence": round(confidence, 4),
                    "low_confidence": confidence < low_confidence_threshold,
                    "top_k": all_probs[: max(1, top_k)],
                    "probabilities": all_probs,
                    "soil_info": get_soil_info(top_label),
                    "model_name": self.model_name,
                }
            )
        return results

    def predict(
        self,
        source: str | os.PathLike | Image.Image,
        top_k: int = 3,
        low_confidence_threshold: float = 0.45,
    ) -> dict:
        return self.predict_batch([source], top_k=top_k, low_confidence_threshold=low_confidence_threshold)[0]


def _collect_paths(inputs: list[str]) -> list[str]:
    paths: list[str] = []
    for item in inputs:
        if os.path.isdir(item):
            for fn in sorted(os.listdir(item)):
                if os.path.splitext(fn)[1].lower() in SUPPORTED_EXTENSIONS:
                    paths.append(os.path.join(item, fn))
        elif os.path.isfile(item):
            paths.append(item)
        else:
            print(f"Warning: path not found, skipping: {item}", file=sys.stderr)
    return paths


def _print_result(res: dict) -> None:
    print("=" * 62)
    print(f"Image      : {res['source']}")
    print(f"Prediction : {res['display_name']} ({res['predicted_class']})")
    print(f"Confidence : {res['confidence'] * 100:.1f}%")
    if res["low_confidence"]:
        print("Note       : Low confidence — verify photo lighting/framing or compare top classes.")
    print("-" * 62)
    print("Top predictions:")
    for item in res["top_k"]:
        bar_len = int(round(item["probability"] * 24))
        bar = "#" * bar_len + "-" * (24 - bar_len)
        print(f"  {item['display_name']:15s} [{bar}] {item['probability'] * 100:5.1f}%")
    info = res["soil_info"]
    print("-" * 62)
    print(f"Texture    : {info['texture']}")
    print(f"Drainage   : {info['drainage']}")
    print(f"Fertility  : {info['fertility']}")
    if info.get("suitable_crops"):
        print(f"Crops      : {', '.join(info['suitable_crops'])}")
    print(f"Summary    : {info['summary']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict soil type from one or more soil images.")
    parser.add_argument("inputs", nargs="+", help="Image file path(s) or a folder containing images.")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to trained model .joblib artifact.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions to display.")
    parser.add_argument("--json", action="store_true", help="Output predictions as JSON.")
    args = parser.parse_args()

    paths = _collect_paths(args.inputs)
    if not paths:
        print("No valid image files provided.", file=sys.stderr)
        sys.exit(1)

    classifier = SoilClassifier(args.model)
    results = classifier.predict_batch(paths, top_k=args.top_k)

    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    else:
        for res in results:
            _print_result(res)
        print("=" * 62)


if __name__ == "__main__":
    main()
