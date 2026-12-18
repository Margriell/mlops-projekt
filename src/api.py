"""API predykcyjne projektu (Lab 5, rozszerzone w Lab 6 i 7)."""

from contextlib import asynccontextmanager

import mlflow.sklearn
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

from src import db
from src.config import ALIAS_MODELU, LICZBA_CECH, MLFLOW_URI, NAZWA_MODELU
from src.wersja import pobierz_wersje


class ZadaniePredykcji(BaseModel):
    cechy: list[float] = Field(
        ...,
        min_length=LICZBA_CECH,
        max_length=LICZBA_CECH,
        description="Wektor cech pojedynczej obserwacji",
    )


class OdpowiedzPredykcji(BaseModel):
    klasa: int = Field(description="Przewidziana etykieta klasy")
    prawdopodobienstwo: float = Field(
        ge=0.0,
        le=1.0,
        description="Prawdopodobienstwo przewidzianej klasy",
    )


class ZadaniePredykcjiPaczki(BaseModel):
    obserwacje: list[ZadaniePredykcji] = Field(..., min_length=1)


class OdpowiedzPredykcjiPaczki(BaseModel):
    predykcje: list[OdpowiedzPredykcji]


class InformacjaOModelu(BaseModel):
    nazwa: str
    alias: str
    wersja: str
    metryki: dict[str, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ladowanie modelu przy starcie aplikacji i sprzatanie przy zamknieciu."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    print(f"Ladowanie modelu models:/{NAZWA_MODELU}@{ALIAS_MODELU} z {MLFLOW_URI}")
    app.state.model = mlflow.sklearn.load_model(
        f"models:/{NAZWA_MODELU}@{ALIAS_MODELU}"
    )

    # Konfiguracja bazy danych, jesli srodowisko ja udostepnia (Lab 7)
    app.state.db_dsn = db.pobierz_dsn()
    if app.state.db_dsn:
        db.inicjalizuj_baze(app.state.db_dsn)
    else:
        print(
            "Ostrzezenie: brak DATABASE_URL, historia predykcji nie bedzie zapisywana"
        )
    yield
    app.state.model = None


app = FastAPI(
    title="API projektu semestralnego",
    description="Serwowanie modelu klasyfikacyjnego z rejestru MLflow",
    version=pobierz_wersje(),
    lifespan=lifespan,
)


@app.get("/version")
def wersja():
    """Zwraca wersje uslugi (SemVer), ta sama co w znaczniku obrazu (Lab 9)."""
    return {"wersja": pobierz_wersje()}


@app.get("/health")
def health():
    model_zaladowany = getattr(app.state, "model", None) is not None
    return {"status": "ok", "model_zaladowany": model_zaladowany}


@app.post("/predict", response_model=OdpowiedzPredykcji)
def predict(zadanie: ZadaniePredykcji):
    obserwacja = np.array(zadanie.cechy).reshape(1, -1)
    wynik = int(app.state.model.predict(obserwacja)[0])
    prawdopodobienstwa = app.state.model.predict_proba(obserwacja)[0]

    # Zapis predykcji do bazy, o ile baza jest skonfigurowana (Lab 7)
    if getattr(app.state, "db_dsn", None):
        db.zapisz_predykcje(app.state.db_dsn, zadanie.cechy, wynik)

    return OdpowiedzPredykcji(
        klasa=wynik,
        prawdopodobienstwo=float(prawdopodobienstwa[wynik]),
    )


@app.post("/predict-batch", response_model=OdpowiedzPredykcjiPaczki)
def predict_batch(zadanie: ZadaniePredykcjiPaczki):
    # Jedna macierz (liczba obserwacji x liczba cech) i jedno wywolanie predict
    macierz = np.array([o.cechy for o in zadanie.obserwacje])
    klasy = app.state.model.predict(macierz)
    prawdopodobienstwa = app.state.model.predict_proba(macierz)
    return OdpowiedzPredykcjiPaczki(
        predykcje=[
            OdpowiedzPredykcji(klasa=int(k), prawdopodobienstwo=float(p[int(k)]))
            for k, p in zip(klasy, prawdopodobienstwa)
        ]
    )


def pobierz_info_modelu() -> InformacjaOModelu:
    """Odczytuje z rejestru MLflow wersje wskazywana przez alias i jej metryki."""
    klient = MlflowClient(tracking_uri=MLFLOW_URI)
    wersja = klient.get_model_version_by_alias(NAZWA_MODELU, ALIAS_MODELU)
    run = klient.get_run(wersja.run_id)
    return InformacjaOModelu(
        nazwa=NAZWA_MODELU,
        alias=ALIAS_MODELU,
        wersja=str(wersja.version),
        metryki=run.data.metrics,
    )


@app.get("/model-info", response_model=InformacjaOModelu)
def model_info():
    return pobierz_info_modelu()


@app.get("/history")
def historia(limit: int = Query(10, ge=1, le=100)):
    """Zwraca ostatnie predykcje zapisane w bazie danych (Lab 7)."""
    if not getattr(app.state, "db_dsn", None):
        raise HTTPException(
            status_code=503,
            detail="Baza danych nie jest skonfigurowana",
        )
    return {"rekordy": db.pobierz_historie(app.state.db_dsn, limit)}
