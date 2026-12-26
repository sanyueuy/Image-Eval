"""Pairwise image measurements. Models are optional and always loaded locally."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def corr(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape or not a.size or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Expected equally sized, finite signals")
    x, y = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return (
        float(np.clip((x * y).sum() / denom, -1, 1))
        if denom > 0 and np.ptp(a) > 0 and np.ptp(b) > 0
        else None
    )


def structure(a, b):
    def similarity(x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or len(x) > 4096:
            raise ValueError("Expected up to 4096 patch tokens")
        n = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)
        return n @ n.T

    return corr(similarity(a), similarity(b))


def landmarks(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (
        a.shape != b.shape
        or a.ndim != 2
        or a.shape[1] != 3
        or not all(((z >= 0) & (z <= 1)).all() for z in (a, b))
    ):
        raise ValueError("Expected matched rows [x,y,confidence] in [0,1]")
    pairs = (a[:, 2] >= 0.3) & (b[:, 2] >= 0.3)
    d = np.linalg.norm((a - b)[pairs, :2], axis=1)
    return {"common_points": len(d), "mean_distance": float(d.mean()) if len(d) else None}


def reduced(img, shape):
    return np.asarray(img.convert("RGB").resize(shape, Image.Resampling.LANCZOS), np.float32) / 255


def compare(a, b):
    w, h = a.size
    shape = (max(16, round(256 * w / max(w, h))), max(16, round(256 * h / max(w, h))))
    x, y = reduced(a, shape), reduced(b, shape)

    def features(img):
        light = img @ np.array([0.2126, 0.7152, 0.0722])
        dy, dx = np.gradient(light)
        edges = np.hypot(dx, dy)
        # A shallow color/texture descriptor independent of flattened pixel order.
        z = np.column_stack((img.reshape(-1, 3), dx.ravel(), dy.ravel(), edges.ravel()))
        return edges, z.T @ z / len(z)

    e, g = features(x)
    f, k = features(y)

    def hist(z):
        return np.histogramdd(z.reshape(-1, 3), bins=8, range=((0, 1),) * 3)[0] / (z.size / 3)

    return {
        "edge_correlation": corr(e, f),
        "color_overlap": float(np.minimum(hist(x), hist(y)).sum()),
        "texture_gram_distance": float(np.linalg.norm(g - k)),
        "rgb_mae": float(np.abs(x - y).mean()),
        "different_aspect": a.width * b.height != b.width * a.height,
    }


def vision(a, b, *, dino=None, depth=None, clip=None, prompt=None):
    import torch
    from transformers import (
        AutoImageProcessor,
        AutoModel,
        AutoModelForDepthEstimation,
        CLIPModel,
        CLIPProcessor,
    )

    opts = {"local_files_only": True}
    weights = {**opts, "use_safetensors": True}
    images = [a.convert("RGB"), b.convert("RGB")]
    result = {}
    if bool(clip) != bool(prompt):
        raise ValueError("Specify --clip and --prompt together")
    with torch.inference_mode():
        if dino:
            processor = AutoImageProcessor.from_pretrained(dino, **opts)
            model = AutoModel.from_pretrained(dino, **weights).eval()
            if model.config.model_type != "dinov2":
                raise ValueError("Use a standard DINOv2 directory without registers")
            tokens = model(**processor(images=images, return_tensors="pt")).last_hidden_state[:, 1:]
            result["dino_structure"] = structure(*tokens.float().numpy())
            del model
        if depth:
            processor = AutoImageProcessor.from_pretrained(depth, **opts)
            model = AutoModelForDepthEstimation.from_pretrained(depth, **weights).eval()
            maps = model(
                **processor(images=[images[0], images[1].resize(a.size)], return_tensors="pt")
            ).predicted_depth
            result["depth_correlation"] = corr(*maps.float().numpy())
            del model
        if clip:
            processor = CLIPProcessor.from_pretrained(clip, **opts)
            model = CLIPModel.from_pretrained(clip, **weights).eval()
            batch = processor(
                text=[prompt],
                images=images,
                return_tensors="pt",
                truncation=True,
                max_length=model.config.text_config.max_position_embeddings,
            )
            out = model(**batch)
            scores = (out.image_embeds @ out.text_embeds.T).flatten().tolist()
            result["clip_cosine"] = {"reference": scores[0], "candidate": scores[1]}
    return result


class ImageEval:
    CATEGORY = "LoRA-XRay"
    FUNCTION = "measure"
    RETURN_TYPES = ("IMAGE", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("difference", "color_overlap", "texture_distance", "metrics_json")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"reference": ("IMAGE",), "candidate": ("IMAGE",)}}

    def measure(self, reference, candidate):
        import torch

        def rgb(t):
            if t.ndim != 4 or t.size(0) != 1 or t.size(-1) != 3 or not torch.isfinite(t).all():
                raise ValueError("Use one finite RGB image per input")
            return Image.fromarray(
                (t[0].detach().cpu().float().clamp(0, 1) * 255).round().byte().numpy()
            )

        a, b = rgb(reference), rgb(candidate)
        values = compare(a, b)
        diff = (
            (
                reference.cpu().float()
                - torch.nn.functional.interpolate(
                    candidate.cpu().float().movedim(-1, 1),
                    size=reference.shape[1:3],
                    mode="bilinear",
                    align_corners=False,
                ).movedim(1, -1)
            )
            .abs()
            .clamp(0, 1)
        )
        return (
            diff,
            values["color_overlap"],
            values["texture_gram_distance"],
            json.dumps(values, allow_nan=False),
        )


def load(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    for flag in ("dino", "depth", "clip"):
        p.add_argument("--" + flag, type=Path)
    p.add_argument("--prompt")
    p.add_argument(
        "--pose", type=Path, help="JSON with reference and candidate normalized landmarks"
    )
    args = p.parse_args()
    a, b = load(args.reference), load(args.candidate)
    result = compare(a, b)
    if args.pose:
        points = json.loads(args.pose.read_text())
        result["pose"] = landmarks(points["reference"], points["candidate"])
    if args.dino or args.depth or args.clip or args.prompt:
        result.update(
            vision(a, b, dino=args.dino, depth=args.depth, clip=args.clip, prompt=args.prompt)
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
