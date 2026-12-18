"""Informacja o wersji uslugi predykcyjnej."""

import os

WERSJA_API = "1.0.0"


def pobierz_wersje() -> str:
    """Zwraca numer wersji uslugi."""
    return WERSJA_API
