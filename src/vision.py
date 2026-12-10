"""Cache one normalized CLIP vision vector per artwork."""

import argparse
import os
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from PIL import Image

CLIP_REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"
CLIP_FILE = "vision_model_int8.onnx"
CLIP_URL = f"https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/{CLIP_REVISION}/onnx/{CLIP_FILE}?download=true"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def image_tensor(path):
    """Apply CLIP's shortest edge resize and center crop."""
    with Image.open(path) as source:
        rgb = source.convert("RGB")
        width, height = rgb.size
        scale = 224 / min(width, height)
        resized = rgb.resize((max(224, int(width * scale)), max(224, int(height * scale))), Image.Resampling.BICUBIC)
        left = (resized.width - 224) // 2
        top = (resized.height - 224) // 2
        cropped = resized.crop((left, top, left + 224, top + 224))
        pixels = np.asarray(cropped, dtype=np.float32) / 255
    return ((pixels - MEAN) / STD).transpose(2, 0, 1)


def get_encoder(model_file, threads):
    import onnxruntime as ort

    if not model_file.is_file():
        model_file.parent.mkdir(parents=True, exist_ok=True)
        pending = model_file.with_suffix(".pending")
        urlretrieve(CLIP_URL, pending)
        pending.replace(model_file)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_file), sess_options=options, providers=["CPUExecutionProvider"])


def encode(dataset, cache, model_file, batch_size=16, threads=4):
    paths = sorted(p.relative_to(dataset / "images").as_posix()
                   for p in (dataset / "images").rglob("*")
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not paths:
        raise ValueError(f"No artwork images found under {dataset / 'images'}")
    old = {}
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            if saved["revision"].item() != CLIP_REVISION:
                raise ValueError("Image cache was built with a different encoder revision.")
            old.update(zip(saved["paths"].tolist(), saved["vectors"]))
    missing = sorted(set(paths) - old.keys())
    if not missing:
        print(f"Image cache ready: {len(paths)} vectors", flush=True)
        return cache

    cache.parent.mkdir(parents=True, exist_ok=True)
    encoder = get_encoder(model_file, threads)
    image_input = encoder.get_inputs()[0].name
    output = next((item.name for item in encoder.get_outputs() if item.name == "image_embeds"), encoder.get_outputs()[0].name)
    for start in range(0, len(missing), batch_size):
        batch = missing[start:start + batch_size]
        tensors = np.stack([image_tensor(dataset / "images" / name) for name in batch])
        vectors = encoder.run([output], {image_input: tensors})[0]
        if vectors.ndim != 2:
            raise ValueError(f"Expected one vector per image, got {vectors.shape}")
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        old.update(zip(batch, vectors))
        if start % (batch_size * 8) == 0 or start + len(batch) == len(missing):
            done = sorted(old)
            pending = cache.with_suffix(".pending.npz")
            np.savez_compressed(pending, paths=np.array(done), vectors=np.stack([old[p] for p in done]), revision=CLIP_REVISION)
            pending.replace(cache)
            print(f"Cached CLIP embeddings: {len(done)}/{len(paths)}", flush=True)
    return cache


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    encode(args.dataset, args.cache, args.model, threads=args.threads)
