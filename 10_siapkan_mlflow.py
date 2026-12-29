"""Salin SQLite P9 dan sesuaikan URI artefaknya untuk praktikum P10."""

import argparse
import sqlite3
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pj1", type=Path, default=Path("../MLOps/PJ1"))
    parser.add_argument("--state", type=Path, default=Path("state"))
    args = parser.parse_args()
    source = args.pj1.resolve()
    database = source / "mlflow.db"
    if not database.is_file():
        parser.error(f"Database P9 tidak ditemukan: {database}")

    dataset = source / "dataset_bbox_split"
    data = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8"))
    data["path"] = str(dataset)

    state = args.state.resolve()
    state.mkdir(parents=True, exist_ok=True)
    output = state / "mlflow.db"
    if output.exists():
        parser.error(f"Database P10 sudah ada: {output}")

    artifact_root = state / "artifacts"
    artifact_root.mkdir(exist_ok=True)
    with sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True) as original:
        with sqlite3.connect(output) as copied:
            original.backup(copied)
            runs = copied.execute("SELECT run_uuid, experiment_id FROM runs").fetchall()
            for run_id, experiment_id in runs:
                artifacts = source / "mlruns" / str(experiment_id) / run_id / "artifacts"
                if artifacts.is_dir():
                    copied.execute(
                        "UPDATE runs SET artifact_uri = ? WHERE run_uuid = ?",
                        (artifacts.as_uri(), run_id),
                    )

            experiments = copied.execute("SELECT experiment_id FROM experiments").fetchall()
            for (experiment_id,) in experiments:
                copied.execute(
                    "UPDATE experiments SET artifact_location = ? WHERE experiment_id = ?",
                    ((artifact_root / str(experiment_id)).as_uri(), experiment_id),
                )
    (state / "dataset.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    print(f"Salinan MLflow P10: {output}")


if __name__ == "__main__":
    main()
