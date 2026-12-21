"""Shared image loading, deduplication, handcrafted soil features, and deep embeddings."""

from __future__ import annotations

import collections
import hashlib
import os
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import sobel, laplace

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class SampleRecord:
    path: str
    rel_path: str
    label: str
    sha256: str
    dhash: np.ndarray
    width: int
    height: int
    group_id: int = -1


def load_rgb_image(source: str | os.PathLike | Image.Image) -> Image.Image:
    """Load an image as RGB, handling EXIF rotation and alpha compositing."""
    if isinstance(source, Image.Image):
        im = source.copy()
    else:
        with Image.open(source) as opened:
            im = ImageOps.exif_transpose(opened)
            im.load()

    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    if im.mode != "RGB":
        return im.convert("RGB")
    return im


def compute_dhash(img: Image.Image, hash_size: int = 8) -> np.ndarray:
    """Compute a 64-bit difference hash (boolean array) for near-duplicate grouping."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    return (arr[:, 1:] > arr[:, :-1]).flatten()


def _filename_matches_class(filename: str, class_name: str) -> bool:
    """Heuristic tie-breaker for cross-class exact duplicates (e.g. alluvial 5.png in Sandy soil)."""
    fn = os.path.splitext(filename)[0].lower()
    cls = class_name.lower().replace("soils", "").replace("soil", "").strip()
    tokens = [t for t in cls.split() if t]
    return bool(tokens) and all(t in fn for t in tokens)


def load_and_deduplicate_dataset(
    data_dir: str,
    near_dup_threshold: int = 6,
) -> tuple[list[SampleRecord], list[dict]]:
    """Scan class folders, remove exact SHA-256 duplicates, and group near-duplicates.

    Returns (kept_records, audit_log) where each record has a `group_id` suitable for
    StratifiedGroupKFold so resized/recompressed copies never leak across train/val.
    """
    raw_by_sha: dict[str, list[SampleRecord]] = collections.defaultdict(list)
    audit_log: list[dict] = []

    for cls in sorted(os.listdir(data_dir)):
        cdir = os.path.join(data_dir, cls)
        if not os.path.isdir(cdir):
            continue
        for fn in sorted(os.listdir(cdir)):
            ext = os.path.splitext(fn)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            full_path = os.path.join(cdir, fn)
            if not os.path.isfile(full_path):
                continue
            with open(full_path, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()[:16]
            img = load_rgb_image(full_path)
            rel_path = os.path.relpath(full_path, data_dir).replace("\\", "/")
            raw_by_sha[sha].append(
                SampleRecord(
                    path=full_path,
                    rel_path=rel_path,
                    label=cls,
                    sha256=sha,
                    dhash=compute_dhash(img),
                    width=img.width,
                    height=img.height,
                )
            )

    kept: list[SampleRecord] = []
    for sha, candidates in sorted(raw_by_sha.items(), key=lambda kv: kv[1][0].rel_path):
        if len(candidates) == 1:
            kept.append(candidates[0])
            continue
        # Prefer the candidate whose filename matches its folder name; otherwise sorted rel_path.
        ranked = sorted(
            candidates,
            key=lambda r: (
                0 if _filename_matches_class(os.path.basename(r.path), r.label) else 1,
                r.rel_path,
            ),
        )
        winner = ranked[0]
        kept.append(winner)
        dropped = ranked[1:]
        cross_class = any(d.label != winner.label for d in dropped)
        audit_log.append(
            {
                "type": "exact_duplicate_cross_class" if cross_class else "exact_duplicate",
                "sha256": sha,
                "kept": winner.rel_path,
                "dropped": [d.rel_path for d in dropped],
            }
        )

    # Sort deterministically before union-find grouping.
    kept.sort(key=lambda r: (r.label, r.rel_path))
    n = len(kept)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            dist = int(np.sum(kept[i].dhash != kept[j].dhash))
            if dist <= near_dup_threshold:
                union(i, j)
                audit_log.append(
                    {
                        "type": "near_duplicate_grouped",
                        "dhash_distance": dist,
                        "pair": [kept[i].rel_path, kept[j].rel_path],
                    }
                )

    root_to_gid: dict[int, int] = {}
    for i, rec in enumerate(kept):
        rt = find(i)
        if rt not in root_to_gid:
            root_to_gid[rt] = len(root_to_gid)
        rec.group_id = root_to_gid[rt]

    return kept, audit_log


# ---------------------------------------------------------------------------
# Handcrafted soil color & texture features (NumPy + Pillow + SciPy)
# ---------------------------------------------------------------------------

def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert float32 sRGB array in [0, 1] (H, W, 3) to CIE Lab (D65)."""
    # Linearize sRGB
    mask = rgb > 0.04045
    lin = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    # sRGB to XYZ (D65)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = lin @ m.T
    # Normalize by D65 white point
    ref = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    xyz = xyz / ref
    delta = 6.0 / 29.0
    f = np.where(xyz > delta**3, np.cbrt(np.maximum(xyz, 0.0)), xyz / (3.0 * delta**2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Convert float32 RGB in [0, 1] (H, W, 3) to HSV in [0, 1]."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    diff = cmax - cmin

    h = np.zeros_like(cmax)
    nz = diff > 1e-6
    mask_r = nz & (cmax == r)
    mask_g = nz & (cmax == g)
    mask_b = nz & (cmax == b)
    h[mask_r] = ((g[mask_r] - b[mask_r]) / diff[mask_r]) % 6.0
    h[mask_g] = ((b[mask_g] - r[mask_g]) / diff[mask_g]) + 2.0
    h[mask_b] = ((r[mask_b] - g[mask_b]) / diff[mask_b]) + 4.0
    h /= 6.0

    s = np.where(cmax > 1e-6, diff / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return np.stack([h, s, v], axis=-1)


def _lbp_histogram(gray: np.ndarray, bins: int = 16) -> np.ndarray:
    """Compute a fast vectorized 8-neighbor Local Binary Pattern histogram."""
    # Crop 1px border so all 8 neighbors exist.
    c = gray[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    lbp = np.zeros_like(c, dtype=np.uint8)
    h, w = c.shape
    for bit, (dy, dx) in enumerate(offsets):
        nb = gray[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        lbp |= ((nb >= c).astype(np.uint8) << bit)
    hist, _ = np.histogram(lbp, bins=bins, range=(0, 256), density=True)
    return hist.astype(np.float32)


def _channel_stats(arr: np.ndarray) -> list[float]:
    flat = arr.reshape(-1)
    q10, q25, q50, q75, q90 = np.percentile(flat, [10, 25, 50, 75, 90])
    return [float(flat.mean()), float(flat.std()), float(q10), float(q25), float(q50), float(q75), float(q90)]


def extract_handcrafted_features(img: Image.Image, size: int = 256) -> np.ndarray:
    """Extract soil-relevant color, chromaticity, and multi-scale texture features."""
    resized = img.resize((size, size), Image.Resampling.BICUBIC)
    rgb = np.asarray(resized, dtype=np.float32) / 255.0
    hsv = _rgb_to_hsv(rgb)
    lab = _rgb_to_lab(rgb)

    feats: list[float] = []

    # 1. Color space statistics (RGB, HSV, CIE Lab) -> 9 * 7 = 63
    for space in (rgb, hsv, lab):
        for ch in range(3):
            feats.extend(_channel_stats(space[..., ch]))

    # 2. Soil chromaticity & iron/redness indices (strong signal for laterite/sand/loam)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    total = np.maximum(r + g + b, 1e-4)
    redness = (r - g) / np.maximum(r + g, 1e-4)
    yellowness = ((r + g) * 0.5 - b) / np.maximum((r + g) * 0.5 + b, 1e-4)
    r_chr, g_chr, b_chr = r / total, g / total, b / total
    for idx in (r_chr, g_chr, b_chr, redness, yellowness):
        feats.extend([float(idx.mean()), float(idx.std()), float(np.median(idx))])

    # 3. Compact Lab & HSV histograms (illumination-aware distribution)
    for ch, (lo, hi, nb) in enumerate([(0.0, 100.0, 8), (-80.0, 80.0, 10), (-80.0, 80.0, 10)]):
        hist, _ = np.histogram(lab[..., ch], bins=nb, range=(lo, hi), density=True)
        feats.extend(hist.astype(np.float32).tolist())
    # Saturation & Value histograms
    h_sat, _ = np.histogram(hsv[..., 1], bins=8, range=(0.0, 1.0), density=True)
    h_val, _ = np.histogram(hsv[..., 2], bins=8, range=(0.0, 1.0), density=True)
    feats.extend(h_sat.astype(np.float32).tolist())
    feats.extend(h_val.astype(np.float32).tolist())

    # 4. Center crop color delta (helps focus on soil sample vs edge background)
    m = size // 5
    center_lab = lab[m:-m, m:-m]
    for ch in range(3):
        feats.append(float(center_lab[..., ch].mean()))
        feats.append(float(center_lab[..., ch].std()))

    # 5. Multi-scale texture features (grain size, clumping, cracking, coarseness)
    for sc in (256, 128, 64):
        g_img = img.convert("L").resize((sc, sc), Image.Resampling.BICUBIC)
        g_arr = np.asarray(g_img, dtype=np.float32) / 255.0
        gx = sobel(g_arr, axis=1)
        gy = sobel(g_arr, axis=0)
        gmag = np.hypot(gx, gy)
        lap = np.abs(laplace(g_arr))
        feats.extend([
            float(gmag.mean()),
            float(gmag.std()),
            float(np.percentile(gmag, 75)),
            float(np.percentile(gmag, 90)),
            float(lap.mean()),
            float(lap.std()),
            float(np.percentile(lap, 90)),
        ])
        feats.extend(_lbp_histogram(g_arr, bins=16).tolist())

    return np.asarray(feats, dtype=np.float32)


def extract_handcrafted_batch(images: Sequence[Image.Image]) -> np.ndarray:
    return np.vstack([extract_handcrafted_features(im) for im in images]).astype(np.float32)


# ---------------------------------------------------------------------------
# Pretrained deep vision embedding extractor (torchvision)
# ---------------------------------------------------------------------------

SUPPORTED_BACKBONES = (
    "convnext_tiny",
    "resnet50",
    "efficientnet_b0",
    "mobilenet_v3_large",
)


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def _build_backbone(name: str):
    """Instantiate a frozen ImageNet-pretrained feature extractor and its transform."""
    import torch.nn as nn
    from torchvision import models

    if name == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Identity()
    elif name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        model = models.resnet50(weights=weights)
        model.fc = nn.Identity()
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = models.efficientnet_b0(weights=weights)
        model.classifier = nn.Identity()
    elif name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[3] = nn.Identity()
    else:
        raise ValueError(f"Unsupported backbone: {name}. Choose from {SUPPORTED_BACKBONES}")

    model.eval()
    return model, weights.transforms()


def _tta_views(img: Image.Image, mode: str = "tta4") -> list[Image.Image]:
    """Generate deterministic views for robust soil texture representation."""
    if mode == "none":
        return [img]
    w, h = img.size
    cw, ch = int(w * 0.8), int(h * 0.8)
    left, top = (w - cw) // 2, (h - ch) // 2
    crop = img.crop((left, top, left + cw, top + ch))
    views = [
        img,
        ImageOps.mirror(img),
        crop,
        ImageOps.mirror(crop),
    ]
    if mode == "tta8":
        views.extend([
            ImageOps.flip(img),
            img.rotate(90, expand=True),
            img.rotate(180, expand=True),
            img.rotate(270, expand=True),
        ])
    return views


class DeepEmbeddingExtractor:
    """Caches pretrained torchvision backbones for fast CPU/GPU embedding extraction."""

    def __init__(self, backbones: Iterable[str], device: str | None = None):
        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.backbones = tuple(backbones)
        self._models: dict[str, tuple] = {}
        for name in self.backbones:
            model, transform = _build_backbone(name)
            model.to(self.device)
            self._models[name] = (model, transform)

    def extract_single_backbone(
        self,
        images: Sequence[Image.Image],
        backbone: str,
        tta: str = "tta4",
        batch_size: int = 32,
    ) -> np.ndarray:
        """Extract L2-normalized mean-pooled TTA embeddings for one backbone."""
        import torch

        model, transform = self._models[backbone]
        n = len(images)
        per_image_views = [_tta_views(im, mode=tta) for im in images]
        n_views = len(per_image_views[0])

        flat_tensors = []
        for views in per_image_views:
            for v in views:
                flat_tensors.append(transform(v))

        feats_list = []
        with torch.inference_mode():
            for start in range(0, len(flat_tensors), batch_size):
                batch = torch.stack(flat_tensors[start : start + batch_size]).to(self.device)
                out = model(batch)
                if out.ndim > 2:
                    out = out.flatten(1)
                feats_list.append(out.cpu().numpy().astype(np.float32))

        all_feats = np.vstack(feats_list)
        all_feats = _l2_normalize(all_feats)
        all_feats = all_feats.reshape(n, n_views, -1).mean(axis=1)
        return _l2_normalize(all_feats).astype(np.float32)

    def extract_concat(
        self,
        images: Sequence[Image.Image],
        tta: str = "tta4",
        batch_size: int = 32,
        include_handcrafted: bool = False,
        handcrafted_scaler=None,
    ) -> np.ndarray:
        """Extract features across configured backbones (used at inference time)."""
        parts = [
            self.extract_single_backbone(images, name, tta=tta, batch_size=batch_size)
            for name in self.backbones
        ]
        if include_handcrafted:
            hc = extract_handcrafted_batch(images)
            if handcrafted_scaler is not None:
                hc = handcrafted_scaler.transform(hc)
            parts.append(hc.astype(np.float32))
        return np.hstack(parts).astype(np.float32)
