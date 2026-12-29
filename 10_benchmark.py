"""Pertemuan 10-11: validasi akurasi dan ukur kecepatan satu atau beberapa model (jalankan di Jetson atau laptop).

Untuk setiap model: mAP di data val (batch 1), AP per kelas, lalu latency dan FPS dengan cara yang sama
seperti pertemuan 9 (10 pemanasan, 50 gambar, batch 1). Hasil ditambahkan ke file JSON, yang nanti
dicatat ke MLflow dengan 10_catat_konversi.py di laptop.

Pemakaian dari folder P10:
  python 10_benchmark.py --data state/dataset.yaml --imgsz 416 --device cpu \
      --model E4-pytorch:champion/best.pt E4-onnx:champion/best.onnx
"""
import argparse
import json
import math
import platform
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO
from ultralytics.data.utils import IMG_FORMATS

p = argparse.ArgumentParser()
p.add_argument("--model", nargs="+", required=True, help="nama:path, misal E1-onnx:best.onnx")
p.add_argument("--data", required=True)
p.add_argument("--imgsz", type=int, required=True, help="harus sama dengan imgsz champion")
p.add_argument("--device", default="cpu")
p.add_argument("--perangkat", default=None, help="nama perangkat dan mode daya, untuk tag")
p.add_argument("--hasil", default="hasil_konversi.json")
p.add_argument("--n", type=int, default=50)
args = p.parse_args()
gpu = args.device != "cpu"
if gpu and not torch.cuda.is_available():
    p.error("CUDA belum tersedia. Periksa nvidia-smi sebelum benchmark GPU.")
if args.n < 10:
    p.error("--n minimal 10 untuk pemanasan")


def folder_val(data_yaml):
    d = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    base = Path(d.get("path") or Path(data_yaml).parent)
    v = d["val"][0] if isinstance(d["val"], list) else d["val"]
    return base / v


def jenis(path, nama_run):
    n = Path(path).name.lower().rstrip("/\\")
    for akhir, nama in [("_openvino_model", "openvino"), ("_ncnn_model", "ncnn"), ("_saved_model", "tf")]:
        if n.endswith(akhir):
            return nama + ("-int8" if "int8" in n else "")
    if n.endswith(".engine"):
        return "tensorrt-fp16" if "fp16" in nama_run.lower() else "tensorrt"
    return (Path(path).suffix.lstrip(".") or "?") + ("-int8" if "int8" in n else "")


def ukuran_mb(path):
    q = Path(path)
    b = sum(f.stat().st_size for f in q.rglob("*") if f.is_file()) if q.is_dir() else q.stat().st_size
    return round(b / 1e6, 2)


def ukur(model, gambar, pemanasan=10, require_cuda_onnx=False):
    for g in gambar[:pemanasan]:
        model.predict(str(g), imgsz=args.imgsz, device=args.device, batch=1, rect=False, verbose=False)
    if require_cuda_onnx:
        providers = model.predictor.model.backend.session.get_providers()
        if "CUDAExecutionProvider" not in providers:
            raise SystemExit("ONNX Runtime tidak memakai CUDAExecutionProvider.")
    w = []
    for g in gambar:
        t0 = time.perf_counter()
        model.predict(str(g), imgsz=args.imgsz, device=args.device, batch=1, rect=False, verbose=False)
        if gpu:
            torch.cuda.synchronize(model.predictor.device)
        w.append((time.perf_counter() - t0) * 1000)
    w.sort()
    rata = sum(w) / len(w)
    return rata, w[math.ceil(0.95 * len(w)) - 1], 1000 / rata


semua_gambar = sorted(
    x for x in folder_val(args.data).rglob("*")
    if x.is_file() and x.suffix.lower().lstrip(".") in IMG_FORMATS
)
gambar = semua_gambar[:args.n]
if len(gambar) < args.n:
    p.error(f"Butuh {args.n} gambar val, ditemukan {len(gambar)}. Periksa data.yaml.")

f = Path(args.hasil)
hasil = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
for item in args.model:
    nama, path = item.split(":", 1)
    if not Path(path).exists():
        p.error(f"Model tidak ditemukan: {path}")
    print(f"\n[{nama}] {path}")
    m = YOLO(path, task="detect")
    v = m.val(
        data=args.data, imgsz=args.imgsz, batch=1, device=args.device,
        rect=False, workers=0, plots=False, verbose=False,
        project="state/validation", name=nama, exist_ok=True,
    )
    per_kelas = {v.names[int(c)]: round(float(ap), 4) for c, ap in zip(v.box.ap_class_index, v.box.ap)}
    lat, p95, fps = ukur(
        YOLO(path, task="detect"), gambar,
        require_cuda_onnx=gpu and Path(path).suffix.lower() == ".onnx",
    )
    r = {
        "nama": nama, "file": path, "format": jenis(path, nama), "imgsz": args.imgsz,
        "val_mAP50": round(float(v.box.map50), 4), "val_mAP50_95": round(float(v.box.map), 4),
        "val_precision": round(float(v.box.mp), 4), "val_recall": round(float(v.box.mr), 4),
        "latency_ms": round(lat, 2), "latency_p95_ms": round(p95, 2), "fps": round(fps, 1),
        "ap_per_kelas": per_kelas, "perangkat": args.perangkat or f"{platform.node()} ({args.device})",
        "ukuran_mb": ukuran_mb(path),
        "batch": 1, "warmup": 10, "jumlah_gambar_fps": len(gambar),
        "jumlah_gambar_val": len(semua_gambar),
    }
    hasil = [h for h in hasil if h["nama"] != nama] + [r]
    print(f"  mAP50-95 {r['val_mAP50_95']} | FPS {r['fps']} | latency {r['latency_ms']} ms | {r['ukuran_mb']} MB")

f.write_text(json.dumps(hasil, indent=2), encoding="utf-8")
print(f"\nTersimpan di {f}. Jalankan 10_catat_konversi.py untuk mencatat hasilnya.")
