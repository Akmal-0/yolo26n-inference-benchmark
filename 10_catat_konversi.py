"""Catat benchmark P10 sebagai run turunan champion dalam eksperimen PJ1."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow
from mlflow import MlflowClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nim", required=True)
    parser.add_argument("--tracking-uri", default="sqlite:///state/mlflow.db")
    parser.add_argument("--hasil", type=Path, default=Path("hasil_konversi.json"))
    parser.add_argument("--champion", type=Path, default=Path("champion/champion.json"))
    parser.add_argument("--mode-daya", default="-")
    args = parser.parse_args()
    champion = json.loads(args.champion.read_text(encoding="utf-8"))
    results = json.loads(args.hasil.read_text(encoding="utf-8"))

    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()
    parent = client.get_run(champion["run_id"])
    experiment = client.get_experiment_by_name(f"pj1-{args.nim}")
    if experiment is None or parent.info.experiment_id != experiment.experiment_id:
        parser.error("Run champion tidak ditemukan di eksperimen PJ1 yang dipilih.")

    recorded = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.parent_run = '{parent.info.run_id}' AND tags.pertemuan = '10'",
    )
    for result in results:
        name = result["nama"]
        tags = {
            "parent_run": parent.info.run_id, "champion": champion["nama"],
            "pertemuan": "10", "perangkat_fps": result["perangkat"],
            "mode_daya": args.mode_daya,
            "dataset_sidik_jari": champion.get("dataset_sidik_jari") or "-",
        }
        already_logged = any(
            run.info.status == "FINISHED" and run.info.run_name == name
            and all(run.data.tags.get(key) == value for key, value in tags.items())
            and mlflow.artifacts.load_dict(f"runs:/{run.info.run_id}/benchmark/hasil.json") == result
            for run in recorded
        )
        if already_logged:
            print(f"{name}: benchmark ini sudah tercatat")
            continue

        metrics = {key: result[key] for key in (
            "val_mAP50", "val_mAP50_95", "val_precision", "val_recall",
            "latency_ms", "latency_p95_ms", "fps", "ukuran_mb",
        )}
        metrics.update({f"AP50_95_{key.replace(' ', '_')}": ap
                        for key, ap in result["ap_per_kelas"].items()})
        if champion.get("pytorch_val_mAP50_95") is not None:
            metrics["selisih_mAP50_95_vs_champion"] = (
                result["val_mAP50_95"] - champion["pytorch_val_mAP50_95"]
            )

        with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=name, tags=tags) as run:
            mlflow.log_params({
                "format": result["format"], "imgsz": result["imgsz"],
                "file": Path(result["file"]).name, "batch": result["batch"],
                "warmup": result["warmup"], "jumlah_gambar_fps": result["jumlah_gambar_fps"],
            })
            mlflow.log_metrics(metrics)
            mlflow.log_dict(result, "benchmark/hasil.json")
            print(f"{name}: {run.info.run_id}")


if __name__ == "__main__":
    main()
