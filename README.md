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

## Lab 2 – Optuna

`python lab2.py` robi po kolei: model bazowy (domyślny `RandomForestClassifier`), strojenie
50 prób z ziarnem samplera 42 (żeby wyniki się powtarzały), zapis wykresów do `wyniki_lab2/`
oraz osobne badanie z `MedianPruner` na `GradientBoostingClassifier` (40 prób).
Przestrzeń przeszukiwania poza `n_estimators`, `max_depth` i `min_samples_split` ma jeszcze
`min_samples_leaf` (int) i `criterion` (kategoryczny).

| Model | Dokładność CV | Dokładność na teście |
|---|---|---|
| Bazowy | 0.9538 | 0.9561 |
| Strojony | 0.9692 | 0.9474 |

**Czy strojenie pomogło?** Na walidacji krzyżowej tak (+1,5 pp), ale na zbiorze testowym wynik
jest o 0,9 pp gorszy. Zbiór testowy ma 114 obserwacji, więc to różnica jednej obserwacji,
czyli w granicach szumu (odchylenie standardowe CV modelu bazowego to 2,4 pp). Nie da się
więc powiedzieć, że strojenie coś dało.

**Czy to przeuczenie do walidacji?** Raczej tak. Z 50 prób wybieramy tę z najlepszym wynikiem CV,
więc ten wynik jest z natury zawyżony. Model bazowy ma CV i test prawie równe (0.954 i 0.956),
a strojony ma między nimi 2,2 pp różnicy w złą stronę.

**Wykres historii optymalizacji** (`wyniki_lab2/historia_optymalizacji.html`): wyniki
pojedynczych prób mieszczą się w wąskim przedziale 0.949–0.969, a linia najlepszego wyniku
rosła do 42. próby z 50. Skoro poprawa jeszcze trwała pod koniec, budżet był trochę za
mały, ale różnice między próbami są tak małe, że dalsze próby dałyby niewiele.

**Wykres ważności hiperparametrów** (`wyniki_lab2/waznosc_hiperparametrow.html`):
najważniejsze są `min_samples_leaf` (0.40) i `min_samples_split` (0.30), potem `n_estimators`
(0.21) i `max_depth` (0.09). `criterion` ma ważność około zera, więc w kolejnych
eksperymentach można go ustawić na stałe i szukać tylko po pozostałych.

**Przycinanie:** z 40 prób 14 zakończyło się w całości, a 26 (65%) zostało przerwanych,
czyli większość mocy obliczeniowej nie poszła na słabe konfiguracje.

## Lab 3 – MLflow

Serwer MLflow działa w kontenerze (`docker compose up -d db mlflow`, interfejs na
`http://127.0.0.1:5000`). Skrypty uruchamia się z katalogu głównego jako moduły
(`python -m src.nazwa`):

| Skrypt | Co robi |
|---|---|
| `train_tracked` | ręczne logowanie parametrów, metryk (accuracy, f1) i macierzy pomyłek |
| `tune_tracked` | strojenie Optuną z `MLflowCallback`, każda próba to osobny run |
| `tune_nested` | całe badanie jako run nadrzędny, próby jako runy zagnieżdżone |
| `register_model`, `register_model_v2` | zapis modelu i rejestracja jako `breast_cancer` v1 i v2 |
| `compare_versions` | porównuje metryki v1 i v2 i przepina alias `champion` na wersję z lepszym F1 |
| `predict_from_registry` | ładuje `models:/breast_cancer@champion` i robi predykcje |

W ćwiczeniu z `compare_versions` wersja 1 (289 drzew o głębokości 7, F1 0.9547) wygrywa z wersją 2
(10 drzew o głębokości 2, F1 0.9238), więc `champion` zostaje na wersji 1.

**Po co runy zagnieżdżone?** Gdy w jednym eksperymencie jest kilka badań, każde po kilkadziesiąt
prób, lista runów robi się płaska i nieczytelna. Run nadrzędny grupuje próby jednego badania
pod jednym wpisem z najlepszym wynikiem i parametrami, a próby można rozwinąć dopiero
wtedy, gdy są potrzebne. Dzięki temu łatwo porównać ze sobą całe badania, a nie pojedyncze próby.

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
