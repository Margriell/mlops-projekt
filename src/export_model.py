"""Eksport modelu z rejestru MLflow do katalogu lokalnego (Lab 10, cw. 1).

Obraz kontenerowy kopiuje ten katalog, dzieki czemu w chmurze nie potrzebuje
serwera MLflow. Obok modelu zapisywany jest opis dla punktu /model-info.
"""

import json
import shutil
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from src.config import ALIAS_MODELU, MLFLOW_URI, NAZWA_MODELU

KATALOG_DOCELOWY = Path(__file__).resolve().parent.parent / "artefakty" / "model"
PLIK_INFO = "model_info.json"


def main() -> None:
    mlflow.set_tracking_uri(MLFLOW_URI)

    identyfikator = f"models:/{NAZWA_MODELU}@{ALIAS_MODELU}"
    print(f"Pobieranie modelu: {identyfikator}")

    # Usuniecie poprzedniej zawartosci zapewnia powtarzalnosc eksportu
    if KATALOG_DOCELOWY.exists():
        shutil.rmtree(KATALOG_DOCELOWY)
    KATALOG_DOCELOWY.mkdir(parents=True)

    mlflow.artifacts.download_artifacts(
        artifact_uri=identyfikator,
        dst_path=str(KATALOG_DOCELOWY),
    )

    klient = MlflowClient(tracking_uri=MLFLOW_URI)
    wersja = klient.get_model_version_by_alias(NAZWA_MODELU, ALIAS_MODELU)
    info = {
        "nazwa": NAZWA_MODELU,
        "alias": ALIAS_MODELU,
        "wersja": str(wersja.version),
        "metryki": klient.get_run(wersja.run_id).data.metrics,
    }
    (KATALOG_DOCELOWY / PLIK_INFO).write_text(json.dumps(info), encoding="utf-8")
    print(f"Model w wersji {info['wersja']} zapisano w: {KATALOG_DOCELOWY}")


if __name__ == "__main__":
    main()
