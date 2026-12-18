"""Testy API (Lab 5, zadanie samodzielne).

Sposob uzyskania modelu: NIE uruchamiamy mechanizmu lifespan (brak konstrukcji
`with TestClient(app)`), tylko podstawiamy do app.state obiekt zastepczy.
Dzieki temu testy nie wymagaja dzialajacego serwera MLflow ani bazy danych
i moga dzialac w potoku CI (Lab 8).
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api
from src.api import InformacjaOModelu, app
from src.wersja import pobierz_wersje


class ModelZastepczy:
    """Udaje klasyfikator: klasa 1, gdy suma cech > 0, w przeciwnym razie 0."""

    def predict(self, X):
        return (np.asarray(X).sum(axis=1) > 0).astype(int)

    def predict_proba(self, X):
        klasy = self.predict(X)
        return np.array([[0.2, 0.8] if k == 1 else [0.9, 0.1] for k in klasy])


@pytest.fixture
def klient():
    app.state.model = ModelZastepczy()
    app.state.db_dsn = None
    yield TestClient(app)
    app.state.model = None


def test_health(klient):
    odpowiedz = klient.get("/health")
    assert odpowiedz.status_code == 200
    assert odpowiedz.json() == {"status": "ok", "model_zaladowany": True}


def test_poprawna_predykcja(klient):
    odpowiedz = klient.post("/predict", json={"cechy": [1.0] * 30})
    assert odpowiedz.status_code == 200
    dane = odpowiedz.json()
    assert dane["klasa"] == 1
    assert dane["prawdopodobienstwo"] == pytest.approx(0.8)


def test_niepoprawne_dane_422(klient):
    odpowiedz = klient.post("/predict", json={"cechy": [1.0, 2.0, 3.0]})
    assert odpowiedz.status_code == 422


def test_tekst_zamiast_liczby_422(klient):
    odpowiedz = klient.post("/predict", json={"cechy": ["abc"] * 30})
    assert odpowiedz.status_code == 422


def test_predict_batch(klient):
    paczka = {"obserwacje": [{"cechy": [1.0] * 30}, {"cechy": [-1.0] * 30}]}
    odpowiedz = klient.post("/predict-batch", json=paczka)
    assert odpowiedz.status_code == 200
    klasy = [p["klasa"] for p in odpowiedz.json()["predykcje"]]
    assert klasy == [1, 0]


def test_model_info(klient, monkeypatch):
    info = InformacjaOModelu(
        nazwa="klasyfikator-nowotworow",
        alias="champion",
        wersja="2",
        metryki={"accuracy": 0.95},
    )
    monkeypatch.setattr(api, "pobierz_info_modelu", lambda: info)
    odpowiedz = klient.get("/model-info")
    assert odpowiedz.status_code == 200
    assert odpowiedz.json()["wersja"] == "2"


def test_history_bez_bazy_503(klient):
    odpowiedz = klient.get("/history")
    assert odpowiedz.status_code == 503


@pytest.mark.parametrize("limit", [-5, 0, 101])
def test_history_zly_limit_422(klient, limit):
    """Limit spoza zakresu 1-100 jest odrzucany, zamiast dawac blad 500 z bazy."""
    odpowiedz = klient.get(f"/history?limit={limit}")
    assert odpowiedz.status_code == 422


def test_version(klient):
    """Punkt /version zwraca wersje zgodna z src/wersja.py (Lab 9, zadanie 1)."""
    odpowiedz = klient.get("/version")
    assert odpowiedz.status_code == 200
    assert odpowiedz.json() == {"wersja": pobierz_wersje()}


def test_start_z_modelem_lokalnym_i_niedostepna_baza(monkeypatch):
    """Lab 10: model z dysku, a brak bazy wylacza tylko historie."""
    monkeypatch.setattr(api, "ZRODLO_MODELU", "lokalne")
    monkeypatch.setattr(api.mlflow.sklearn, "load_model", lambda _: ModelZastepczy())
    monkeypatch.setenv("DATABASE_URL", "postgresql://a:b@127.0.0.1:1/brak")

    with TestClient(app) as klient:
        assert klient.post("/predict", json={"cechy": [1.0] * 30}).status_code == 200
        assert klient.get("/history").status_code == 503


def test_nieznane_zrodlo_modelu(monkeypatch):
    monkeypatch.setattr(api, "ZRODLO_MODELU", "chmura")
    with pytest.raises(RuntimeError), TestClient(app):
        pass
