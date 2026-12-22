import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import mlflow
from mlflow.entities import ViewType
from mlflow.tracking import MlflowClient


ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
OUTPUT_DIR = os.path.join(ROOT, "output")
ARTIFACT_DIR = os.path.join(ROOT, "artifacts")
MLFLOW_DB = os.path.join(ROOT, "mlflow.db")


def run(command):
    print("$", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def download_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    for month in ("01", "02", "03"):
        filename = f"green_tripdata_2023-{month}.parquet"
        target = os.path.join(DATA_DIR, filename)
        if not os.path.exists(target):
            url = (
                "https://d37ci6vzurychx.cloudfront.net/trip-data/"
                f"green_tripdata_2023-{month}.parquet"
            )
            print(f"Downloading {filename}", flush=True)
            urllib.request.urlretrieve(url, target)


def wait_for_server():
    url = "http://127.0.0.1:5000/health"
    for _ in range(60):
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise RuntimeError("MLflow server did not become ready")


def main():
    print(f"MLflow version: {mlflow.__version__}")

    download_data()
    run([
        sys.executable,
        "homework/preprocess_data.py",
        "--raw_data_path",
        DATA_DIR,
        "--dest_path",
        OUTPUT_DIR,
    ])
    output_files = sorted(os.listdir(OUTPUT_DIR))
    print(f"Output files ({len(output_files)}): {output_files}")

    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mlflow",
            "server",
            "--backend-store-uri",
            f"sqlite:///{MLFLOW_DB}",
            "--default-artifact-root",
            Path(ARTIFACT_DIR).as_uri(),
            "--host",
            "127.0.0.1",
            "--port",
            "5000",
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        wait_for_server()
        print("MLflow server ready")

        run([sys.executable, "homework/train.py", "--data_path", OUTPUT_DIR])

        client = MlflowClient("http://127.0.0.1:5000")
        autolog_experiment = client.get_experiment_by_name(
            "random-forest-autolog"
        )
        autolog_runs = client.search_runs(
            experiment_ids=autolog_experiment.experiment_id,
            run_view_type=ViewType.ACTIVE_ONLY,
            max_results=1,
        )
        autolog_run = autolog_runs[0]
        print(
            "Autolog min_samples_split:",
            autolog_run.data.params["min_samples_split"],
        )

        run([
            sys.executable,
            "homework/hpo.py",
            "--data_path",
            OUTPUT_DIR,
            "--num_trials",
            "15",
        ])

        hpo_experiment = client.get_experiment_by_name(
            "random-forest-hyperopt"
        )
        best_hpo = client.search_runs(
            experiment_ids=hpo_experiment.experiment_id,
            run_view_type=ViewType.ACTIVE_ONLY,
            max_results=1,
            order_by=["metrics.rmse ASC"],
        )[0]
        print(f"Best validation RMSE: {best_hpo.data.metrics['rmse']}")
        print(f"Best HPO params: {best_hpo.data.params}")

        run([
            sys.executable,
            "homework/register_model.py",
            "--data_path",
            OUTPUT_DIR,
            "--top_n",
            "5",
        ])

        best_experiment = client.get_experiment_by_name(
            "random-forest-best-models"
        )
        best_model_run = client.search_runs(
            experiment_ids=best_experiment.experiment_id,
            run_view_type=ViewType.ACTIVE_ONLY,
            max_results=1,
            order_by=["metrics.test_rmse ASC"],
        )[0]
        print(f"Best test RMSE: {best_model_run.data.metrics['test_rmse']}")
        print(
            "Registered model:",
            client.get_registered_model("random-forest-regressor").name,
        )
    finally:
        server.terminate()
        server.wait(timeout=30)


if __name__ == "__main__":
    main()
