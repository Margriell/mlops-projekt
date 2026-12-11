-- Lab 7, zadanie samodzielne: osobna baza na metadane MLflow na tym samym serwerze.
-- Baza "mlflow" (POSTGRES_DB) trzyma tabele predykcje z API,
-- baza "mlflow_meta" trzyma tabele MLflow (eksperymenty, runy, rejestr modeli).
-- Skrypt wykonuje sie tylko przy pierwszej inicjalizacji pustego wolumenu.
CREATE DATABASE mlflow_meta;
