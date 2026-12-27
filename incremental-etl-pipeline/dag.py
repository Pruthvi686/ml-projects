"""Airflow 2.x DAG that runs the pipeline daily. Copy this folder into your DAGs folder to use it."""
import os
from datetime import datetime, timedelta

from airflow.decorators import dag, task


@dag(schedule="@daily", start_date=datetime(2026, 1, 1), catchup=False, max_active_runs=1,
     default_args={"retries": 2, "retry_delay": timedelta(minutes=5)})
def incremental_orders():
    @task
    def load():
        from etl import Pipeline
        return Pipeline(os.environ["ORDERS_DB"], os.environ["ORDERS_TARGET"]).run()

    @task
    def check(stats):
        if stats["read"] and stats["quarantined"] / stats["read"] > 0.05:
            raise ValueError(f"Too many bad rows: {stats}")

    check(load())


incremental_orders()
