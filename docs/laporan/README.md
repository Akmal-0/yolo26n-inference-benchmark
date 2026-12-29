# Pertemuan 10 · Konversi Model dan Benchmark

**Athaillah Akmal** · 4222401044\
**RET503 · Computer Vision and Deep Learning**\
Teknologi Rekayasa Robotika, Politeknik Negeri Batam

## Sumber model dan metode

Bobot YOLO26n `best.pt` diambil dari champion `E4_epochs50` pada eksperimen `pj1-4222401044`, run ID `4cef726fc9a04eac868ae63d1de40ca7`. Dataset memiliki sidik jari label `B22C2E4BD1EE`.

Ketiga format diuji pada **NVIDIA GeForce RTX 4050 Laptop GPU** dengan driver 595.112.07 dan CUDA 13.2. Evaluasi akurasi memakai seluruh 888 gambar validasi, input 416 × 416, dan batch 1. Kecepatan diukur pada 50 gambar validasi yang sama setelah 10 prediksi pemanasan per format. Latency mencakup pembacaan gambar, pipeline prediksi, dan sinkronisasi CUDA. FPS dihitung dari 1.000 dibagi latency rata-rata dalam milidetik. Kolom ukuran menggunakan MB desimal.

## Hasil benchmark

| Perangkat | Format | val mAP50–95 | FPS | Latency rata-rata (ms) | p95 (ms) | Ukuran (MB) |
|---|---|---:|---:|---:|---:|---:|
| RTX 4050 Laptop GPU | PyTorch FP32 | 0,9503 | 117,6 | 8,50 | 9,36 | 5,42 |
| RTX 4050 Laptop GPU | ONNX FP32 · CUDA | 0,9498 | 156,3 | 6,40 | 6,74 | 9,76 |
| RTX 4050 Laptop GPU | TensorRT FP16 | 0,9499 | **237,3** | **4,21** | **4,58** | 7,37 |

Ketiga format menghasilkan val mAP50 sebesar 0,9997. ONNX Runtime 1.32.0 memakai `CUDAExecutionProvider`. Engine FP16 dibangun di GPU yang sama dengan TensorRT 10.16.1.11.

| Kelas | AP50–95 PyTorch | AP50–95 ONNX | AP50–95 TensorRT |
|---|---:|---:|---:|
| `blue_earth_block` | 0,9655 | 0,9641 | 0,9638 |
| `red_earth_block` | 0,9082 | 0,9082 | 0,9099 |
| `sky_block` | 0,9772 | 0,9772 | 0,9761 |

## Evaluasi target FPS PJ1

Dengan menerapkan aturan relatif PJ1 pada ketiga run GPU, ambangnya adalah 80% × 237,3 = **189,84 FPS**. TensorRT FP16 memenuhi ambang pada 237,3 FPS. PyTorch (117,6 FPS) dan ONNX CUDA (156,3 FPS) berada di bawah ambang. TensorRT menghasilkan **2,02 kali** FPS PyTorch, dengan penurunan val mAP50–95 sebesar **0,0004** atau 0,04 poin persentase. Hasil ini mendukung pemilihan TensorRT FP16 untuk inferensi pada RTX 4050 yang diuji.

## Compare MLflow

![Perbandingan PyTorch, ONNX CUDA, dan TensorRT FP16 di MLflow](mlflow-compare-gpu.png)

Ketiga run tercatat pada eksperimen `pj1-4222401044` dengan tag `parent_run` yang mengarah ke champion P9.

[Data benchmark GPU](../../hasil_konversi_gpu.json) · [Metadata champion](../../champion/champion.json)
