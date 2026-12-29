"""Ekspor champion P9 untuk benchmark pada CPU atau GPU NVIDIA."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion", type=Path, default=Path("champion"))
    parser.add_argument("--device", default="cpu", help="cpu atau nomor GPU NVIDIA")
    args = parser.parse_args()
    metadata = json.loads((args.champion / "champion.json").read_text(encoding="utf-8"))
    weights = args.champion / "best.pt"
    formats = ("onnx", "openvino")
    if args.device != "cpu":
        if not torch.cuda.is_available():
            parser.error("CUDA belum tersedia. Periksa nvidia-smi sebelum ekspor GPU.")
        gpu_weights = args.champion / "gpu" / "best.pt"
        gpu_weights.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(weights, gpu_weights)
        weights = gpu_weights
        # TensorRT menulis ONNX perantara. Ekspor ONNX FP32 setelah engine siap.
        formats = ("engine", "onnx")

    for model_format in formats:
        YOLO(str(weights)).export(
            format=model_format, imgsz=metadata["imgsz"], batch=1,
            device=args.device, dynamic=False, half=model_format == "engine",
        )


if __name__ == "__main__":
    main()
