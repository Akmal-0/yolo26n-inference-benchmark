# YOLO26n inference benchmark on RTX 4050

This project measures YOLO26n object detection performance across PyTorch, ONNX Runtime CUDA, and TensorRT FP16 on an NVIDIA GeForce RTX 4050 Laptop GPU. All three variants use the same `E4_epochs50` checkpoint selected in the [preceding MLflow experiment](https://github.com/Akmal-0/MLOps-experiment-tracking).

## Results

| Runtime | Validation mAP50–95 | FPS | Mean latency (ms) | p95 latency (ms) | Model size (MB) |
|---|---:|---:|---:|---:|---:|
| PyTorch FP32 | 0.9503 | 117.6 | 8.50 | 9.36 | 5.42 |
| ONNX Runtime CUDA FP32 | 0.9498 | 156.3 | 6.40 | 6.74 | 9.76 |
| TensorRT FP16 | 0.9499 | **237.3** | **4.21** | **4.58** | 7.37 |

TensorRT FP16 delivered **2.02× the throughput of PyTorch** with a **0.04 percentage point decrease** in mAP50–95. It met the course's relative throughput threshold of **189.84 FPS**, set at 80% of the fastest run on the same device.

[Full report (PDF, Indonesian)](docs/laporan/4222401044_Athaillah%20Akmal_Laporan%20Pertemuan%2010_RET503.pdf) · [Per-class AP](docs/laporan/README.md) · [MLflow comparison](docs/laporan/mlflow-compare-gpu.png) · [Raw results](hasil_konversi_gpu.json)

## Benchmark protocol

- **Accuracy:** 888 validation images, 416 × 416 input, batch size 1.
- **Throughput:** 10 warm-up predictions followed by 50 timed predictions on the same images for each runtime.
- **Timing:** Mean and p95 latency include image loading, pre-processing, inference, post-processing, and CUDA synchronization.
- **Traceability:** All three benchmark runs use the same `parent_run` tag in MLflow. The [checkpoint metadata](champion/champion.json) records the source run ID and dataset fingerprint.

The benchmark used Python 3.12.3, NVIDIA driver 595.112.07, CUDA 13.2, ONNX Runtime GPU 1.32.0, and TensorRT 10.16.1.11.

## Reproduce the GPU benchmark

Run the commands from the repository root. You need an accessible CUDA device and the original P9 workspace with `mlflow.db`, the checkpoint artifact under `mlruns/`, and the validation dataset under `dataset_bbox_split/`. Set `--pj1` to your local workspace path.

```bash
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install -r requirements-gpu.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'

if [ ! -f state/mlflow.db ]; then
  python 10_siapkan_mlflow.py --pj1 ../MLOps/PJ1
fi

export YOLO_CONFIG_DIR="$PWD/state/ultralytics"
export MPLCONFIGDIR="$PWD/state/matplotlib"

python 10_ambil_champion.py --nim 4222401044
python 10_ekspor.py --device 0
python 10_benchmark.py --data state/dataset.yaml --imgsz 416 --device 0 \
  --perangkat "NVIDIA GeForce RTX 4050 Laptop GPU" \
  --hasil state/hasil_konversi_gpu.json \
  --model E4-gpu-pytorch:champion/gpu/best.pt \
          E4-gpu-onnx:champion/gpu/best.onnx \
          E4-gpu-trt-fp16:champion/gpu/best.engine
python 10_catat_konversi.py --nim 4222401044 --hasil state/hasil_konversi_gpu.json
python -m mlflow ui --backend-store-uri sqlite:///state/mlflow.db
```

Open [MLflow](http://127.0.0.1:5000) in **Model training** mode and compare the three GPU runs in `pj1-4222401044`. Reproduced results and the local MLflow database are written to `state/`. Model binaries, datasets, and local runtime files are excluded from Git. For CPU runs, `requirements.txt` provides ONNX Runtime and OpenVINO dependencies.

---

RET503 Computer Vision and Deep Learning · Lab 10 · Athaillah Akmal (4222401044) · Politeknik Negeri Batam
