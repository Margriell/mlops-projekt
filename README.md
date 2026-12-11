# MLOps – projekt semestralny (klasyfikator nowotworów piersi)

Model `RandomForestClassifier` na zbiorze Breast Cancer Wisconsin, strojony Optuną,
śledzony w MLflow, serwowany przez FastAPI w kontenerze Docker, z CI/CD w GitHub Actions.

## Struktura

| Ścieżka | Lab | Rola |
|---|---|---|
| `lab2.py` | 2 | Optuna: baseline, strojenie, wizualizacje |
| `src/train_tracked.py`, `src/tune_tracked.py`, `src/tune_nested.py`, `src/register_model*.py`, `src/compare_versions.py`, `src/predict_from_registry.py` | 3 | MLflow: logowanie, callback Optuny, rejestr, aliasy |
| `src/data.py`, `src/evaluate.py`, `src/train.py`, `src/tune.py`, `tests/`, `Makefile`, `pyproject.toml`, `.pre-commit-config.yaml` | 4 | modularyzacja, ruff, pytest, make, pre-commit |
| `src/api.py`, `tests/test_api.py` | 5 | FastAPI: `/health`, `/predict`, `/predict-batch`, `/model-info` |
| `config.yaml`, `src/config.py`, `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `requirements-api.txt` | 6 | konfiguracja, konteneryzacja, Compose |
| `.env.example`, `src/db.py`, `docker/` | 7 | sekrety, zapis predykcji do PostgreSQL, `/history`, MLflow na PostgreSQL |
| `.github/workflows/ci.yml`, `src/wersja.py` | 8 | CI: lint + testy |
| `.github/workflows/cd.yml` | 9 | CD: budowa, skan Trivy, publikacja w Docker Hub |

## Szybki start

```bash
cp .env.example .env          # uzupełnij POSTGRES_PASSWORD i DOCKERHUB_USERNAME
docker compose up -d --build db mlflow
make train                    # rejestruje model i ustawia alias @champion
docker compose up -d --build api
curl http://127.0.0.1:8000/health
```

Najważniejsze cele `make`: `lint`, `format`, `test`, `tune`, `train`, `serve`, `clean`, `all`.

## Lab 4 – pre-commit

`pre-commit install` instaluje hook, który przed każdym commitem uruchamia
`ruff check` i `ruff format`. Próba zatwierdzenia pliku z nieużywanym importem:

```
> git add src/zly_import.py
> git commit -m "test: plik z bledem jakosci"
ruff check...............................................................Failed
- hook id: ruff-check
- exit code: 1

F401 [*] `os` imported but unused
 --> src\zly_import.py:1:8
  |
1 | import os
  |        ^^
help: Remove unused import: `os`

Found 1 error.
[*] 1 fixable with `--fix`.

ruff format..............................................................Failed
- hook id: ruff-format
- files were modified by this hook
```

Commit został odrzucony (kod wyjścia 1), a plik nie trafił do repozytorium.

## Lab 6 – rozmiar obrazu: jedno- vs wieloetapowy

| Obraz | Dockerfile | Rozmiar |
|---|---|---|
| `projekt-api:0.1` | `Dockerfile.jednoetapowy` | 1.75 GB |
| `projekt-api:0.2` | `Dockerfile` (multi-stage) | 1.31 GB (1.37 GB po poprawkach bezpieczeństwa z Lab 9) |

Różnica (~380–440 MB) pochodzi z tego, że do obrazu wieloetapowego trafia tylko katalog
z zainstalowanymi pakietami (`COPY --from=builder /install /usr/local`). Pamięć
podręczna pip i metadane instalacji zostają w porzuconym etapie `builder`.
Większość rozmiaru to same biblioteki (MLflow, scikit-learn, numpy, scipy).
Finalny obraz działa jako użytkownik nieuprzywilejowany `aplikacja`.

## Lab 7 – sekrety i baza

* Hasło do bazy jest tylko w lokalnym `.env` (ignorowanym przez Git); w repozytorium jest `.env.example`.
* API zapisuje każdą predykcję do tabeli `predykcje` (kolumna `JSONB`) w bazie `mlflow`.
* MLflow trzyma metadane w osobnej bazie `mlflow_meta` na tym samym serwerze PostgreSQL
  (tworzonej przez `docker/init-db.sql`), a artefakty nadal w wolumenie `mlflow-data`.
  Osobna baza oddziela dane aplikacji od tabel zarządzanych migracjami MLflow.

## Lab 8 – model gałęzi GitFlow

```
main      o-----------------------------o------> wydania (v1.0.0, v1.0.1 ...)
           \                           /
develop     o----o--------o-----------o--------> integracja
                  \      /
feature/x          o----o                         pojedyncza zmiana
```

`feature/*` → `develop` → `main`, każde scalenie przez pull request z wymaganym
statusem **Lint i testy** i jedną akceptacją recenzenta.

### Hotfix (zadanie samodzielne)

```
main     o---------o (v1.0.0) ---------------o (v1.0.1)
          \         \                       /
           \         hotfix/x  o-----------o
            \                               \
develop      o----o----o (zmiana rozwojowa)---o (poprawka doprowadzona do develop)
```

1. **Dlaczego `hotfix/*` wychodzi z `main`?** Poprawka ma trafić do kodu, który jest
   wydany. `develop` zawiera już niewydane zmiany – gałąź z `develop` przeniosłaby je do
   wydania poprawkowego razem z poprawką.
2. **Co jeśli pominąć scalenie poprawki do `develop`?** Następne wydanie (`develop` →
   `main`) przywróciłoby błąd, bo `develop` nie zna poprawki – regresja w kolejnej wersji.

## Lab 9 – obraz w Docker Hub

![CD](https://github.com/UZYTKOWNIK/REPOZYTORIUM/actions/workflows/cd.yml/badge.svg)

```bash
docker pull UZYTKOWNIK/projekt-api:1.0.0
docker run -p 8000:8000 -e MLFLOW_URI=http://host.docker.internal:5000 UZYTKOWNIK/projekt-api:1.0.0
```

Znaczniki: `latest` (ruchomy, tylko z `main`), `sha-xxxxxxx` (niezmienny, wskazuje commit),
`1.0.0` (niezmienne wydanie – **ten używamy do wdrożenia produkcyjnego**, bo jest
powtarzalny i umożliwia wycofanie), `1.0` (ruchomy w obrębie wydania, przyjmuje poprawki).
