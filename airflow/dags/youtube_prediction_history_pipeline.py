import os
import ntpath
import posixpath
import time
from datetime import timedelta
from urllib.request import urlopen

import docker
import pendulum

from airflow import DAG
from airflow.models.dagrun import DagRun
from airflow.operators.python import PythonOperator, get_current_context
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.utils.session import create_session
from airflow.utils.state import DagRunState
from airflow.utils.trigger_rule import TriggerRule
from docker.types import Mount


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = os.environ["PROJECT_ROOT"]
SPARK_IMAGE = "youtube-lakehouse-spark:3.5.3"
DOCKER_URL = "unix://var/run/docker.sock"
DOCKER_NETWORK = "youtube_lakehouse_default"


def get_host_path(directory):
    """Build a host path that works on Windows, macOS and Linux."""
    if len(PROJECT_ROOT) >= 2 and PROJECT_ROOT[1] == ":":
        return ntpath.join(ntpath.normpath(PROJECT_ROOT), directory)
    return posixpath.normpath(posixpath.join(PROJECT_ROOT, directory))


SRC_PATH = get_host_path("src")

MINIO_ENV = {
    "MINIO_ROOT_USER": os.environ["MINIO_ROOT_USER"],
    "MINIO_ROOT_PASSWORD": os.environ["MINIO_ROOT_PASSWORD"],
    "MINIO_BUCKET": os.environ["MINIO_BUCKET"],
}


# =====================================================
# 2. SAFETY CHECK: DO NOT OVERLAP THE MAIN PIPELINE
# =====================================================

def ensure_primary_pipeline_idle():
    """Prevent the prediction-history Spark jobs from overlapping the main DAG."""
    with create_session() as session:
        active_runs = (
            session.query(DagRun.run_id)
            .filter(
                DagRun.dag_id == "youtube_lakehouse_pipeline",
                DagRun.state == DagRunState.RUNNING,
            )
            .all()
        )

    if active_runs:
        run_ids = ", ".join(run_id for (run_id,) in active_runs)
        raise RuntimeError(
            "The main DAG youtube_lakehouse_pipeline is still running. "
            f"Wait for it to finish before running this DAG. Active run(s): {run_ids}"
        )

    print("[CHECK] Main YouTube Lakehouse pipeline is idle.")


# =====================================================
# 3. RESOURCE MANAGEMENT: PAUSE HEAVY SERVICES
# =====================================================

def pause_prediction_services():
    """Pause API and query/ML services while Spark processes prediction history."""
    context = get_current_context()
    ti = context["ti"]

    # Set this before stopping anything. The ALL_DONE restore task uses it
    # to recover services even if this task stops part-way through and fails.
    ti.xcom_push(key="restore_required", value=True)

    client = docker.from_env()
    errors = []

    # Stop consumers first, then their supporting services.
    services = [
        "youtube-prediction-api",
        "youtube-mlflow",
        "youtube-trino",
        "youtube-hive-metastore",
    ]

    try:
        for name in services:
            try:
                container = client.containers.get(name)
                container.reload()

                if container.status == "running":
                    print(f"[RAM] Stopping {name}...")
                    container.stop(timeout=20)
                    container.reload()

                    if container.status != "exited":
                        raise RuntimeError(
                            f"Unexpected status after stop: {container.status}"
                        )
                    print(f"[RAM] {name} stopped.")

                elif container.status in ("exited", "created"):
                    print(f"[RAM] {name} is already stopped ({container.status}).")

                else:
                    raise RuntimeError(
                        f"Unexpected status for {name}: {container.status}"
                    )

            except Exception as error:
                errors.append(f"{name}: {error}")
                print(f"[ERROR] Could not pause {name}: {error}")

        if errors:
            raise RuntimeError(
                "One or more services could not be paused:\n" + "\n".join(errors)
            )

        print("[RAM] Prediction API, MLflow, Trino and Hive are paused.")

    finally:
        client.close()


# =====================================================
# 4. SPARK DOCKER OPERATOR
# =====================================================

def create_prediction_spark_task(task_id, script):
    return DockerOperator(
        task_id=task_id,
        image=SPARK_IMAGE,
        command=["python", f"/opt/project/src/{script}"],
        docker_url=DOCKER_URL,
        network_mode=DOCKER_NETWORK,
        mounts=[
            Mount(
                source=SRC_PATH,
                target="/opt/project/src",
                type="bind",
                read_only=True,
            )
        ],
        environment=MINIO_ENV,
        mount_tmp_dir=False,
        auto_remove="success",
        force_pull=False,
        do_xcom_push=False,
        tty=False,
        execution_timeout=timedelta(hours=2),
        retries=0,
    )


# =====================================================
# 5. SERVICE READINESS HELPERS
# =====================================================

def wait_for_container_healthy(client, container_name, timeout=300):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        container = client.containers.get(container_name)
        container.reload()
        state = container.attrs.get("State", {})

        if state.get("Status") != "running":
            raise RuntimeError(f"{container_name} is not running.")

        health_status = state.get("Health", {}).get("Status")
        print(f"[WAIT] {container_name}: {health_status}")

        if health_status == "healthy":
            print(f"[READY] {container_name}")
            return
        if health_status == "unhealthy":
            raise RuntimeError(f"{container_name} is unhealthy.")
        if not health_status:
            raise RuntimeError(f"{container_name} has no Docker healthcheck.")

        time.sleep(5)

    raise TimeoutError(f"{container_name} did not become healthy in {timeout}s.")


def wait_for_http(url, service_name, timeout=300):
    deadline = time.monotonic() + timeout
    last_error = "Service is not ready."

    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=5) as response:
                if 200 <= response.status < 300:
                    print(f"[READY] {service_name}: HTTP {response.status}")
                    return
                last_error = f"HTTP status {response.status}"
        except Exception as error:
            last_error = str(error)

        print(f"[WAIT] {service_name}: {last_error}")
        time.sleep(5)

    raise TimeoutError(f"{service_name} did not become ready: {last_error}")


def start_container_if_needed(client, container_name):
    container = client.containers.get(container_name)
    container.reload()

    if container.status != "running":
        print(f"[START] {container_name}...")
        container.start()

    return container


# =====================================================
# 6. RESOURCE MANAGEMENT: ALWAYS TRY TO RESTORE SERVICES
# =====================================================

def restore_prediction_services(**context):
    """Restore services after the Spark branch reaches a terminal state."""
    restore_required = context["ti"].xcom_pull(
        task_ids="pause_prediction_services",
        key="restore_required",
    )

    # For example, the safety check may have failed before any service was
    # stopped. In that case, do not unexpectedly start heavy services.
    if restore_required is not True:
        print("[RESTORE] No services were paused by this DAG; nothing to restore.")
        return

    client = docker.from_env()
    errors = []

    try:
        # PostgreSQL and MinIO are intentionally never stopped by this DAG.
        postgres_ready = False
        minio_ready = False

        try:
            wait_for_container_healthy(client, "youtube-postgres", timeout=120)
            postgres_ready = True
        except Exception as error:
            errors.append(f"PostgreSQL: {error}")
            print(f"[ERROR] PostgreSQL: {error}")

        try:
            wait_for_http(
                "http://minio:9000/minio/health/live",
                "MinIO",
                timeout=120,
            )
            minio_ready = True
        except Exception as error:
            errors.append(f"MinIO: {error}")
            print(f"[ERROR] MinIO: {error}")

        # Hive -> Trino
        hive_ready = False
        try:
            start_container_if_needed(client, "youtube-hive-metastore")
            wait_for_container_healthy(
                client, "youtube-hive-metastore", timeout=300
            )
            hive_ready = True
        except Exception as error:
            errors.append(f"Hive Metastore: {error}")
            print(f"[ERROR] Hive Metastore: {error}")

        if hive_ready:
            try:
                start_container_if_needed(client, "youtube-trino")
                wait_for_http("http://trino:8080/v1/info", "Trino", timeout=300)
            except Exception as error:
                errors.append(f"Trino: {error}")
                print(f"[ERROR] Trino: {error}")

        # MLflow requires PostgreSQL and MinIO. It does not depend on Trino.
        mlflow_ready = False
        if postgres_ready and minio_ready:
            try:
                start_container_if_needed(client, "youtube-mlflow")
                wait_for_http("http://mlflow:5000/health", "MLflow", timeout=300)
                mlflow_ready = True
            except Exception as error:
                errors.append(f"MLflow: {error}")
                print(f"[ERROR] MLflow: {error}")
        else:
            errors.append(
                "MLflow was not started because PostgreSQL or MinIO is unavailable."
            )

        # The Prediction API requires MLflow and MinIO.
        if mlflow_ready and minio_ready:
            try:
                start_container_if_needed(client, "youtube-prediction-api")
                wait_for_http(
                    "http://prediction-api:8001/health",
                    "Prediction API",
                    timeout=300,
                )
            except Exception as error:
                errors.append(f"Prediction API: {error}")
                print(f"[ERROR] Prediction API: {error}")
        else:
            errors.append(
                "Prediction API was not started because MLflow or MinIO is unavailable."
            )

        if errors:
            raise RuntimeError(
                "Some services could not be restored:\n" + "\n".join(errors)
            )

        print("[SUCCESS] Hive, Trino, MLflow and Prediction API are ready.")

    finally:
        client.close()


# =====================================================
# 7. DAG DEFINITION
# =====================================================

default_args = {
    "owner": "youtube-lakehouse",
    "depends_on_past": False,
    "retries": 0,
}

with DAG(
    dag_id="youtube_prediction_history_pipeline",
    description=(
        "Process prediction request JSON from Bronze to Silver and Gold "
        "without modifying the original YouTube video tables."
    ),
    default_args=default_args,
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["youtube-lakehouse", "prediction-history", "spark"],
) as dag:

    check_main_pipeline = PythonOperator(
        task_id="ensure_main_pipeline_idle",
        python_callable=ensure_primary_pipeline_idle,
    )

    pause_services = PythonOperator(
        task_id="pause_prediction_services",
        python_callable=pause_prediction_services,
    )

    build_prediction_silver = create_prediction_spark_task(
        task_id="build_prediction_silver",
        script="lakehouse/silver/build_prediction_silver.py",
    )

    build_prediction_gold = create_prediction_spark_task(
        task_id="build_prediction_gold",
        script="lakehouse/gold/build_prediction_gold.py",
    )

    restore_services = PythonOperator(
        task_id="restore_prediction_services",
        python_callable=restore_prediction_services,
        trigger_rule=TriggerRule.ALL_DONE,
    )

    check_main_pipeline >> pause_services
    pause_services >> build_prediction_silver >> build_prediction_gold
    build_prediction_gold >> restore_services
