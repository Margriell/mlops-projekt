"""Wczytywanie konfiguracji projektu z pliku config.yaml (Lab 6).

Hierarchia: zmienna srodowiskowa > wartosc z pliku config.yaml.
"""

import os
from pathlib import Path

import yaml

# Sciezka liczona wzgledem polozenia modulu, a nie katalogu roboczego
SCIEZKA_KONFIGURACJI = Path(__file__).resolve().parent.parent / "config.yaml"

with open(SCIEZKA_KONFIGURACJI, encoding="utf-8") as plik:
    KONFIGURACJA = yaml.safe_load(plik)

MLFLOW_URI = os.getenv("MLFLOW_URI", KONFIGURACJA["mlflow"]["tracking_uri"])
EKSPERYMENT_TRENINGU = KONFIGURACJA["mlflow"]["eksperyment_treningu"]

NAZWA_MODELU = KONFIGURACJA["model"]["nazwa"]
ALIAS_MODELU = KONFIGURACJA["model"]["alias"]
LICZBA_CECH = KONFIGURACJA["model"]["liczba_cech"]

OPTUNA_STORAGE = KONFIGURACJA["optuna"]["storage"]
NAZWA_BADANIA = KONFIGURACJA["optuna"]["nazwa_badania"]
LICZBA_PROB = KONFIGURACJA["optuna"]["liczba_prob"]
