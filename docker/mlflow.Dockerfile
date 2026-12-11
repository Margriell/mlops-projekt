# Lab 7, zadanie samodzielne: oficjalny obraz MLflow nie zawiera sterownika
# PostgreSQL, wiec doinstalowujemy psycopg2-binary.
FROM ghcr.io/mlflow/mlflow:v3.14.0
RUN pip install --no-cache-dir psycopg2-binary
