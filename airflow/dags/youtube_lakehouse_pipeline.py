
import os
import ntpath
import posixpath
import time

from datetime import timedelta
from urllib.request import urlopen

import pendulum
import docker

from airflow import DAG
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.operators.python import PythonOperator
from airflow.utils.trigger_rule import TriggerRule

from docker.types import Mount


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = os.environ["PROJECT_ROOT"]

SPARK_IMAGE = "youtube-lakehouse-spark:3.5.3"

DOCKER_URL = "unix://var/run/docker.sock"

DOCKER_NETWORK = "youtube_lakehouse_default"


# =====================================================
# 2. PORTABLE HOST PATH
# WINDOWS / MACOS / LINUX
# =====================================================

def get_host_path(directory):

    # Windows
    if len(PROJECT_ROOT) >= 2 and PROJECT_ROOT[1] == ":":
        return ntpath.join(
            ntpath.normpath(PROJECT_ROOT),
            directory
        )

    # macOS / Linux
    return posixpath.normpath(
        posixpath.join(PROJECT_ROOT, directory)
    )


SRC_PATH = get_host_path("src")
DATA_PATH = get_host_path("data")
REQUIREMENTS_PATH = get_host_path("requirements.txt")


# =====================================================
# 3. MINIO ENVIRONMENT
# =====================================================

MINIO_ENV = {
    "MINIO_ROOT_USER": os.environ["MINIO_ROOT_USER"],
    "MINIO_ROOT_PASSWORD": os.environ["MINIO_ROOT_PASSWORD"],
    "MINIO_BUCKET": os.environ["MINIO_BUCKET"],
}


# =====================================================
# 4. DOCKER OPERATOR FACTORY
# =====================================================

def create_spark_task(
    task_id,
    script,
    data_read_only=True,
    timeout=7200
):

    mounts = [

        Mount(
            source=SRC_PATH,
            target="/opt/project/src",
            type="bind",
            read_only=True
        ),

        Mount(
            source=DATA_PATH,
            target="/opt/project/data",
            type="bind",
            read_only=data_read_only
        )

    ]

    return DockerOperator(

        task_id=task_id,

        image=SPARK_IMAGE,

        command=[
            "python",
            f"/opt/project/src/{script}"
        ],

        docker_url=DOCKER_URL,

        network_mode=DOCKER_NETWORK,

        mounts=mounts,

        environment=MINIO_ENV,

        mount_tmp_dir=False,

        auto_remove="success",

        force_pull=False,

        do_xcom_push=False,

        tty=False,

        execution_timeout=timedelta(
            seconds=timeout
        )

    )


# =====================================================
# 5. RESOURCE MANAGEMENT - PAUSE SERVICES
# =====================================================

def pause_heavy_services():

    client = docker.from_env()

    # Stop order:
    # MLflow -> Trino -> Hive Metastore

    services = [
        "youtube-mlflow",
        "youtube-trino",
        "youtube-hive-metastore",
    ]

    try:

        for name in services:

            container = client.containers.get(name)

            container.reload()

            if container.status == "running":

                print(f"[RAM] Stopping {name}...")

                container.stop(timeout=20)

                container.reload()

                if container.status != "exited":

                    raise RuntimeError(
                        f"Cannot stop {name}. "
                        f"Current status: {container.status}"
                    )

                print(f"[RAM] {name} stopped successfully.")

            elif container.status == "exited":

                print(f"[RAM] {name} is already stopped.")

            else:

                raise RuntimeError(
                    f"Unexpected status for {name}: "
                    f"{container.status}"
                )

        print("[RAM] All heavy services paused.")

    finally:

        client.close()


# =====================================================
# 6. WAIT FOR CONTAINER HEALTH
# =====================================================

def wait_for_container_healthy(
    client,
    container_name,
    timeout=300
):

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        container = client.containers.get(container_name)

        container.reload()

        state = container.attrs.get("State", {})

        if state.get("Status") != "running":

            raise RuntimeError(
                f"{container_name} is not running."
            )

        health = state.get("Health", {})

        health_status = health.get("Status")

        print(
            f"[WAIT] {container_name}: "
            f"{health_status}"
        )

        if health_status == "healthy":

            print(f"[READY] {container_name}")

            return

        if health_status == "unhealthy":

            raise RuntimeError(
                f"{container_name} is unhealthy."
            )

        if not health_status:

            raise RuntimeError(
                f"{container_name} has no Docker healthcheck."
            )

        time.sleep(5)

    raise TimeoutError(
        f"{container_name} did not become healthy "
        f"within {timeout} seconds."
    )


# =====================================================
# 7. WAIT FOR HTTP SERVICE
# =====================================================

def wait_for_http(
    url,
    service_name,
    timeout=300
):

    deadline = time.monotonic() + timeout

    last_error = "Service is not ready."

    while time.monotonic() < deadline:

        try:

            with urlopen(url, timeout=5) as response:

                if 200 <= response.status < 300:

                    print(
                        f"[READY] {service_name}: "
                        f"HTTP {response.status}"
                    )

                    return

                last_error = (
                    f"HTTP status {response.status}"
                )

        except Exception as error:

            last_error = str(error)

        print(
            f"[WAIT] {service_name}: {last_error}"
        )

        time.sleep(5)

    raise TimeoutError(
        f"{service_name} did not become ready: "
        f"{last_error}"
    )


# =====================================================
# 8. RESOURCE MANAGEMENT - RESTORE SERVICES
# =====================================================

def restore_heavy_services():

    client = docker.from_env()

    errors = []

    try:

        # -------------------------------------------------
        # 8.1 RESTORE HIVE METASTORE
        # -------------------------------------------------

        hive_ready = False

        try:

            hive = client.containers.get(
                "youtube-hive-metastore"
            )

            hive.reload()

            if hive.status != "running":

                print("[START] Hive Metastore...")

                hive.start()

            wait_for_container_healthy(
                client,
                "youtube-hive-metastore",
                timeout=300
            )

            hive_ready = True

            print("[READY] Hive Metastore")

        except Exception as error:

            errors.append(
                f"Hive Metastore: {error}"
            )

            print(
                f"[ERROR] Hive Metastore: {error}"
            )

        # -------------------------------------------------
        # 8.2 RESTORE TRINO
        # -------------------------------------------------

        if hive_ready:

            try:

                trino = client.containers.get(
                    "youtube-trino"
                )

                trino.reload()

                if trino.status != "running":

                    print("[START] Trino...")

                    trino.start()

                wait_for_http(
                    "http://trino:8080/v1/info",
                    "Trino",
                    timeout=300
                )

                print("[READY] Trino")

            except Exception as error:

                errors.append(
                    f"Trino: {error}"
                )

                print(
                    f"[ERROR] Trino: {error}"
                )

        else:

            errors.append(
                "Trino was not started because Hive "
                "Metastore is unavailable."
            )

        # -------------------------------------------------
        # 8.3 VERIFY MINIO
        # -------------------------------------------------

        try:

            wait_for_http(
                "http://minio:9000/minio/health/live",
                "MinIO",
                timeout=120
            )

        except Exception as error:

            errors.append(
                f"MinIO: {error}"
            )

            print(
                f"[ERROR] MinIO: {error}"
            )

        # -------------------------------------------------
        # 8.4 RESTORE MLFLOW
        # -------------------------------------------------

        # MLflow can start independently of Trino.
        # PostgreSQL and MinIO remain running.

        try:

            mlflow = client.containers.get(
                "youtube-mlflow"
            )

            mlflow.reload()

            if mlflow.status != "running":

                print("[START] MLflow...")

                mlflow.start()

            wait_for_http(
                "http://mlflow:5000/health",
                "MLflow",
                timeout=300
            )

            print("[READY] MLflow")

        except Exception as error:

            errors.append(
                f"MLflow: {error}"
            )

            print(
                f"[ERROR] MLflow: {error}"
            )

        # -------------------------------------------------
        # 8.5 FINAL VALIDATION
        # -------------------------------------------------

        if errors:

            raise RuntimeError(
                "Some services could not be restored:\n"
                + "\n".join(errors)
            )

        print(
            "[SUCCESS] All services are ready for ML."
        )

    finally:

        client.close()


# =====================================================
# 9. DEFAULT ARGUMENTS
# =====================================================

default_args = {

    "owner": "youtube-lakehouse",

    "depends_on_past": False,

    "retries": 1,

    "retry_delay": timedelta(minutes=3),

}


# =====================================================
# 10. DAG DEFINITION
# =====================================================

with DAG(

    dag_id="youtube_lakehouse_pipeline",

    description=(
        "YouTube Lakehouse Batch Pipeline "
        "Bronze Silver Gold orchestration using Spark and Docker"
    ),

    default_args=default_args,

    start_date=pendulum.datetime(
        2026, 1, 1, tz="UTC"
    ),

    schedule=None,

    catchup=False,

    max_active_runs=1,

    tags=[
        "youtube",
        "lakehouse",
        "batch",
        "spark",
        "bronze",
        "silver",
        "gold"
    ],

) as dag:

    # =================================================
    # 10.1 PAUSE HEAVY SERVICES
    # =================================================

    pause_services = PythonOperator(

        task_id="pause_heavy_services",

        python_callable=pause_heavy_services,

        execution_timeout=timedelta(minutes=5)

    )

    # =================================================
    # 10.2 BRONZE CSV INGESTION
    # =================================================

    bronze_csv = create_spark_task(

        task_id="bronze_csv_ingestion",

        script="ingestion/batch/csv_to_bronze.py",

        data_read_only=True,

        timeout=3600

    )

    # =================================================
    # 10.3 SILVER CSV PROCESSING
    # =================================================

    silver_csv = create_spark_task(

        task_id="silver_csv_processing",

        script="lakehouse/silver/build_silver_csv.py",

        data_read_only=True,

        timeout=3600

    )

    # =================================================
    # 10.4 GOLD STAR SCHEMA
    # =================================================

    gold = create_spark_task(

        task_id="gold_star_schema",

        script="lakehouse/gold/build_gold.py",

        data_read_only=True,

        timeout=3600

    )

    # =================================================
    # 10.5 RESTORE SERVICES
    # =================================================

    restore_services = PythonOperator(

        task_id="restore_heavy_services",

        python_callable=restore_heavy_services,

        trigger_rule=TriggerRule.ALL_DONE,

        execution_timeout=timedelta(minutes=15)

    )

    # =================================================
    # 10.6 MACHINE LEARNING - RANDOM FOREST
    # =================================================

    ML_ENV = {

        **MINIO_ENV,

        "TRINO_HOST": "trino",

        "TRINO_PORT": "8080",

        "TRINO_USER": "youtube-ml",

        "TRINO_CATALOG": "delta",

        "TRINO_SCHEMA": "gold",

        "MLFLOW_TRACKING_URI": "http://mlflow:5000",

        "MLFLOW_EXPERIMENT": (
            "YouTube_Engagement_Tier_Classification"
        ),

        "MLFLOW_S3_ENDPOINT_URL": "http://minio:9000",

        "MLFLOW_S3_IGNORE_TLS": "true",

    }

    train_ml = DockerOperator(

        task_id="train_random_forest_model",

        image="python:3.11-slim",

        command=[
    "bash",
    "-c",
    (
        "pip install --no-cache-dir "
        "-c /opt/project/requirements.txt "
        "mlflow scikit-learn pandas trino boto3 "
        "&& python /opt/project/src/ml/train_model.py"
    ),
],

        docker_url=DOCKER_URL,

        network_mode=DOCKER_NETWORK,

        mounts=[
    Mount(
        source=SRC_PATH,
        target="/opt/project/src",
        type="bind",
        read_only=True,
    ),
    Mount(
        source=REQUIREMENTS_PATH,
        target="/opt/project/requirements.txt",
        type="bind",
        read_only=True,
    ),
],

        environment=ML_ENV,

        mount_tmp_dir=False,

        auto_remove="success",

        force_pull=False,

        do_xcom_push=False,

        execution_timeout=timedelta(hours=2),

    )

    # =================================================
    # 11. TASK DEPENDENCIES
    # =================================================

    # Pause services before Spark processing.

    pause_services >> bronze_csv

    bronze_csv >> silver_csv

    silver_csv >> gold

    # Always try to restore services after Gold
    # reaches a terminal state, even if a Spark
    # task failed and Gold was skipped.

    gold >> restore_services

    # ML requires both successful Gold and
    # successful service restoration.

    [gold, restore_services] >> train_ml
