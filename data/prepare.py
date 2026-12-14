"""Prepare local MATLAB tensors from separately obtained dataset files."""
import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat, savemat


def read_image(path, mode, hw):
    with Image.open(path) as image:
        pixels = image.convert(mode).resize(hw[::-1], Image.Resampling.LANCZOS)
        return np.asarray(pixels, dtype=np.float64) / 255


def natural_key(path):
    return [int(value) for value in re.findall(r"\d+", path.name)]


def from_images(dataset, source):
    if dataset == "ORL":
        folders = sorted((p for p in source.glob("s*") if p.is_dir()), key=natural_key)
        samples = [(i, f) for i, folder in enumerate(folders, 1)
                   for f in sorted(folder.glob("*.pgm"), key=natural_key)]
        mode, hw = "L", (32, 32)
    elif dataset == "GT":
        folders = sorted(p for p in source.iterdir() if p.is_dir())
        samples = [(natural_key(folder)[0], f) for folder in folders
                   for f in sorted(folder.glob("*.jpg"))[:15]]
        mode, hw = "RGB", (48, 48)
    else:
        folders = [p for group in sorted(source.iterdir()) if group.is_dir()
                   for p in sorted(group.iterdir()) if p.is_dir()]
        sets = [sorted(p.glob("*"), key=natural_key) for p in folders]
        sets = [files[:20] for files in sets if len(files) >= 20][:72]
        samples = [(i, f) for i, files in enumerate(sets, 1) for f in files]
        mode, hw = "RGB", (50, 45)
    if not samples:
        raise ValueError(f"No images found in {source} for {dataset}")
    return np.stack([read_image(f, mode, hw) for _, f in samples], axis=-1), np.array([i for i, _ in samples])


def from_mat(dataset, source):
    mat = loadmat(source)
    raw = np.asarray(mat["fea"], dtype=float)
    labels = np.asarray(mat["gnd"]).reshape(-1)
    if raw.shape != (len(labels), 1024):
        raise ValueError("Expected a matrix of samples by 1024 features.")
    if dataset == "Yale":
        raw = raw / 255
    return raw.T.reshape((32, 32, len(labels)), order="F"), labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("Yale", "ORL", "GT", "Faces94", "COIL20"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    expectations = {"Yale": (15, 11), "ORL": (40, 10), "GT": (50, 15),
                    "Faces94": (72, 20), "COIL20": (20, 72)}
    if args.dataset in ("Yale", "COIL20"):
        tensor, labels = from_mat(args.dataset, args.source)
    else:
        tensor, labels = from_images(args.dataset, args.source)
    count, per_class = expectations[args.dataset]
    _, observed = np.unique(labels, return_counts=True)
    if len(observed) != count or np.any(observed != per_class):
        raise ValueError(f"Expected {count} classes with {per_class} samples per class; got {observed}.")
    if not np.all(np.isfinite(tensor)) or tensor.min() < 0 or tensor.max() > 1:
        raise ValueError("Expected finite pixels scaled to [0,1].")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    savemat(args.output, {"fea": tensor, "gnd": labels.reshape(-1, 1)}, do_compression=True)


if __name__ == "__main__":
    main()

