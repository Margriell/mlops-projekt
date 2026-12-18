# MLOps – projekt semestralny (klasyfikator nowotworów piersi)

Model `RandomForestClassifier` na zbiorze Breast Cancer Wisconsin, strojony Optuną,
śledzony w MLflow, serwowany przez FastAPI w kontenerze Docker, z CI/CD w GitHub Actions.

## Struktura

| Ścieżka | Lab | Rola |
|---|---|---|
| `requirements.txt`, `environment.yml`, `pyproject.toml`, `.dvc/`, `data/*.dvc`, `notebooks/` | 1 | środowisko (venv, uv, conda) i wersjonowanie danych (DVC) |
| `lab2.py` | 2 | Optuna: baseline, strojenie, wizualizacje |
| `src/train_tracked.py`, `src/tune_tracked.py`, `src/tune_nested.py`, `src/register_model*.py`, `src/compare_versions.py`, `src/predict_from_registry.py` | 3 | MLflow: logowanie, callback Optuny, rejestr, aliasy |
| `src/data.py`, `src/evaluate.py`, `src/train.py`, `src/tune.py`, `tests/`, `Makefile`, `pyproject.toml`, `.pre-commit-config.yaml` | 4 | modularyzacja, ruff, pytest, make, pre-commit |
| `src/api.py`, `tests/test_api.py` | 5 | FastAPI: `/health`, `/predict`, `/predict-batch`, `/model-info` |
| `config.yaml`, `src/config.py`, `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `requirements-api.txt` | 6 | konfiguracja, konteneryzacja, Compose |
| `.env.example`, `src/db.py`, `docker/` | 7 | sekrety, zapis predykcji do PostgreSQL, `/history`, MLflow na PostgreSQL |
| `.github/workflows/ci.yml`, `src/wersja.py` | 8 | CI: lint + testy, model gałęzi GitFlow |
| `.github/workflows/cd.yml`, `.github/workflows/jakosc.yml` | 9 | CD: budowa, skan Trivy, publikacja w Docker Hub; brama jakości jako przepływ wielokrotnego użytku |

## Szybki start

```bash
cp .env.example .env          # uzupełnij POSTGRES_PASSWORD i DOCKERHUB_USERNAME
docker compose up -d --build db mlflow
make train                    # rejestruje model i ustawia alias @champion
docker compose up -d --build api
curl http://127.0.0.1:8000/health
```

Najważniejsze cele `make`: `lint`, `format`, `test`, `tune`, `train`, `serve`, `clean`, `all`.

## Lab 1 – środowisko i dane (DVC)

Środowisko lokalne to `.venv` (venv), zależności są w `requirements.txt` (pełne środowisko
deweloperskie) oraz w `environment.yml` (conda, środowisko `mlops` na Pythonie 3.11).
Dane są pod kontrolą DVC: w Gicie jest tylko mały plik `data/*.csv.dvc` z sumą kontrolną md5,
a sam plik leży w magazynie.

| Narzędzie | Czas instalacji `numpy` + `scikit-learn` | Plik z zależnościami | Odtworzenie jedną komendą | Kiedy używać |
|---|---|---|---|---|
| venv + pip | 131,8 s | `requirements.txt` (`pip freeze`) | `pip install -r requirements.txt` | prosty projekt w czystym Pythonie, bez dodatkowych narzędzi |
| uv | 19,5 s (ok. 6,8× szybciej niż pip) | `requirements.txt` albo `pyproject.toml` | `uv pip install -r requirements.txt` | to samo co pip, tylko szybciej, np. w CI i przy częstym odtwarzaniu środowiska |
| conda | 107,2 s (`conda install` po utworzeniu środowiska, samo `conda create python=3.11` to 65,5 s) | `environment.yml` | `conda env create -f environment.yml` (61,3 s) | gdy potrzebne są zależności spoza Pythona (CUDA, MKL, kompilatory) albo konkretna wersja interpretera |
| DVC | – | pliki `*.dvc` | `dvc pull` | wersjonuje **dane** i duże pliki; Git zostaje przy kodzie, a w repozytorium ląduje tylko wskaźnik z hashem, więc rozmiar repo nie zależy od rozmiaru danych |

Pomiary robiłam na tym samym komputerze (Windows 11, to samo łącze), za każdym razem od zera:
`pip --no-cache-dir`, `uv --no-cache`, `conda` ze świeżym środowiskiem.

**Drugi magazyn DVC.** Oprócz `lokalny` (`C:/dvc-store`, domyślny, dane `housing.csv`)
skonfigurowałam magazyn `drugi` (`C:/dvc-store-drugi`) i wypchnęłam do niego drugi zbiór
`data/diabetes.csv` poleceniem `dvc push -r drugi`. Skrypt proponuje tu Dysk Google lub dysk
sieciowy, ale nie miałam do żadnego z nich dostępu, więc drugi katalog lokalny robi jego
rolę. Zmiana typu magazynu to w DVC tylko inny adres w `.dvc/config`.

**Odtworzenie projektu z samego repozytorium.** Kolegi z grupy nie miałam, więc sklonowałam
własne repozytorium do pustego katalogu i odtworzyłam środowisko (`uv venv`,
`uv pip install -r requirements.txt` – 98 s), dane (`dvc pull`) oraz uruchomiłam `ruff` i testy.
Na jakie problemy trafiłam:

1. `dvc` nie było w `requirements.txt` (był zainstalowany tylko lokalnie), więc w klonie
   `dvc pull` kończył się błędem `No module named dvc`. Dopisałam `dvc` do zależności.
2. Magazyn DVC to katalog na moim komputerze (`C:/dvc-store`), więc `dvc pull` zadziała
   tylko tam, gdzie ten katalog jest osiągalny. Na innym komputerze trzeba by dać magazyn
   w sieci albo w chmurze (S3, Dysk Google, Azure Blob).
3. `conda env create -f environment.yml` pytał o akceptację licencji kanału `defaults`
   Anaconda. W `environment.yml` zostawiłam tylko `conda-forge` i uruchamiam z
   `CONDA_DEFAULT_CHANNELS=conda-forge`. Plik wyeksportowałam z `--no-builds` i bez linii
   `prefix:` (zawierała ścieżkę z nazwą użytkownika). Zawiera pakiety Windowsowe (`vc`, `ucrt`),
   więc na Linuxie trzeba by go wyeksportować od nowa.

**Repozytorium.** W skrypcie jest prywatne repozytorium, ale ochrona gałęzi z Lab 8 nie działa
na prywatnym repozytorium w darmowym planie, więc jest ono publiczne.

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

## Lab 8 – model gałęzi GitFlow i CI

```
main      o---------------------o (v1.0.0) --------------o (v1.0.1) -----------o (v1.1.0)
           \                     \                        /                    /
develop     o----o----o-----------o----o (zmiany rozwojowe) \--o (poprawka)-----o (release)
                  \      /                                   hotfix/*           release/1.1.0
feature/x          o----o
```

`feature/*` → `develop` → `main`, każde scalenie przez pull request. CI (`ci.yml`) uruchamia
`make lint` i `make test` w czystym środowisku na Ubuntu przy każdym PR do `main` i `develop`.
Obie gałęzie są chronione: wymagany PR, kontrola **jakosc / Lint i testy** i gałąź aktualna
względem bazy. Próba pusha prosto do `develop` została odrzucona przez serwer
(`GH006: Protected branch update failed`).

**Liczba akceptacji.** W skrypcie jest 1 wymagana akceptacja, ale pracuję sama, a autor PR-a
nie może zatwierdzić własnej zmiany. Na czas laboratorium ustawiłam 0 (reszta reguły bez zmian).
Przy pracy w parach wraca 1.

**Cykl z błędem (ćwiczenie 4).** Do `src/wersja.py` dodałam nieużywany `import os`.
CI w PR #2 przerwało się na kroku analizy statycznej: `F401 'os' imported but unused`,
`src/wersja.py:3:8`. Po usunięciu importu i kolejnym pushu ten sam PR przeszedł na zielono.

### Hotfix (zadanie samodzielne)

Błąd w wydaniu 1.0.0: `GET /history?limit=-5` kończył się błędem 500
(`LIMIT must not be negative` z PostgreSQL). Przebieg:

1. `main` → tag `v1.0.0` (po scaleniu `develop` do `main`),
2. `develop` dostał niezależne zmiany (PR #6, #7), więc `main` i `develop` przestały być tożsame,
3. `hotfix/limit-historii` odchodzi z `main`, poprawka to `Query(10, ge=1, le=100)` w `/history`
   plus test `test_history_zly_limit_422` (przed poprawką oblewał, po niej przechodzi),
4. PR #8 do `main` → tag `v1.0.1`,
5. PR #9 doprowadził poprawkę do `develop`.

1. **Dlaczego `hotfix/*` wychodzi z `main`?** Poprawka ma trafić do kodu, który jest
   wydany. `develop` zawiera już niewydane zmiany (tu: punkt `/version`) – gałąź z `develop`
   przeniosłaby je do wydania poprawkowego razem z poprawką.
2. **Co jeśli pominąć scalenie poprawki do `develop`?** Następne wydanie (`develop` →
   `main`) przywróciłoby błąd, bo `develop` nie zna poprawki – regresja w kolejnej wersji.

## Lab 9 – obraz w Docker Hub

[![CD](https://github.com/Margriell/mlops-projekt/actions/workflows/cd.yml/badge.svg)](https://github.com/Margriell/mlops-projekt/actions/workflows/cd.yml)

Przepływ `cd.yml` startuje po scaleniu do `main` oraz po wypchnięciu etykiety `v*.*.*`.
Kroki: brama jakości (`jakosc.yml`) → budowa obrazu → skan Trivy → tagi → logowanie → publikacja.
Login do Docker Hub jest zmienną repozytorium `DOCKERHUB_USERNAME` (jawny, jest w nazwie obrazu),
a token sekretem `DOCKERHUB_TOKEN` (maskowany w logach, osobny token `github-actions-mlops`).

### Pobranie i uruchomienie

```bash
docker pull margrie/projekt-api:1.1.0
# API ładuje model z MLflow przy starcie, więc MLflow musi działać i mieć model z aliasem champion
docker run -p 8000:8000 -e MLFLOW_URI=http://host.docker.internal:5000 margrie/projekt-api:1.1.0
curl http://127.0.0.1:8000/version
```

### Znaczniki obrazu

| Znacznik | Charakter | Po co |
|---|---|---|
| `latest` | ruchomy, tylko z `main` | wygodne pobranie bieżącej wersji |
| `sha-xxxxxxx` | niezmienny | wskazuje dokładny commit, najważniejszy przy diagnozie awarii |
| `1.1.0` | niezmienny | wdrożenie konkretnego wydania |
| `1.1` | ruchomy w obrębie wydania | automatycznie przyjmuje kolejne poprawki |

**Do wdrożenia produkcyjnego użyłabym `1.1.0`.** Jest niezmienny, więc wdrożenie da się
powtórzyć i wycofać do poprzedniej wersji. `latest` i `1.1` się przesuwają, a `sha-…` jest
dokładny, ale nic nie mówi o numerze wydania.

Etykieta `org.opencontainers.image.revision` w obrazie `1.0.0` jest równa commitowi
oznaczonemu `v1.0.0` (`40e4319…`), więc z samego obrazu da się odtworzyć kod.

### Skan Trivy jako brama

Próg `CRITICAL,HIGH` z pominięciem błędów bez poprawki (`ignore-unfixed`): czysty obraz
przechodzi bez podatności. Po obniżeniu progu do wszystkich poziomów i wyłączeniu
`ignore-unfixed` skaner znajduje **177 podatności** (49 HIGH, 60 MEDIUM, 68 LOW)
i kończy się kodem 1, czyli brama zatrzymuje obraz. Taki próg byłby w praktyce nie do
utrzymania, bo większość z nich nie ma jeszcze poprawki u dostawcy.
W `Dockerfile` finalny etap robi `apt-get upgrade` i usuwa `pip`, żeby obraz przechodził bramę.

### Zadanie 2: publikacja po weryfikacji

* **`needs` zamiast `workflow_run`.** Zadanie publikujące ma `needs: jakosc`, więc cały
  proces to jedno uruchomienie na tym samym commicie, a niepowodzenie testów widać od razu
  w tym samym miejscu. `workflow_run` startuje osobne uruchomienie po zakończeniu CI,
  działa na domyślnej gałęzi i trzeba ręcznie przekazywać kontekst (commit, etykieta), a to
  łatwo pomylić. Dla pipeline'u, który i tak jest liniowy, `needs` jest prostsze.
* **Przepływ wielokrotnego użytku.** `jakosc.yml` (`on: workflow_call`) jest wywoływany z
  `ci.yml` i `cd.yml`, więc definicja bramy jakości jest tylko w jednym miejscu.
  Nazwa kontroli w PR zmieniła się przez to na `jakosc / Lint i testy`.
* **Raport SARIF** jest zapisywany jako artefakt uruchomienia z `if: always()`, więc
  zostaje także wtedy, gdy brama odrzuci obraz.
* **Podsumowanie** uruchomienia (`GITHUB_STEP_SUMMARY`): opublikowane tagi, liczba podatności
  według istotności i czas budowy.

**Czas od scalenia do obrazu w rejestrze** (z logów GitHub Actions):

| | Przed (wydanie 1.0.0) | Po (wydanie 1.1.0) |
|---|---|---|
| Scalenie do `main` | 01:03:23 | 01:22:05 |
| Obraz w rejestrze | 01:07:15 | 01:25:12 |
| **Razem** | **3 min 52 s** | **3 min 7 s** |
| Brama jakości (lint i testy) | równolegle, nie blokowała | 1 min 28 s, przed budową |
| Budowa obrazu | 2 min 47 s (pusty cache) | 33 s (warstwy z cache) |
| Skan Trivy + raporty SARIF i JSON | 25 s | 36 s |

Tych liczb nie wolno porównywać wprost: przy pomiarze „przed” cache budowy był pusty,
a „po” budowa korzystała z warstw zapisanych wcześniej, więc to nie samo `needs` skróciło czas.
Z porównania zadań widać za to koszt sekwencji: publikacja czeka na bramę jakości, czyli
około 1,5 minuty. Przy zimnym cache całość trwałaby mniej więcej 1,5 min + 3 min budowy
+ skany, czyli ponad 5 minut zamiast niecałych 4 przed zmianą.

Ten koszt uważam za uzasadniony. Wcześniej obraz mógł trafić do rejestru, mimo że testy
na tym samym commicie jednocześnie się wywalały. Teraz do `latest` nie dojdzie nic,
co nie przeszło lintu i testów, a półtorej minuty w skali wydania nie ma znaczenia.
Dodatkowe skany (SARIF i JSON) kosztują razem około 25 s, ale dają raport w artefakcie
i liczby w podsumowaniu uruchomienia.

### Wydanie 1.1.0 ścieżką `release/*`

Zmiana funkcjonalna: punkt `/version` (PR #7, zmiana zgodna wstecz, więc rośnie człon
mniejszy). Potem `release/1.1.0` z `develop`, w niej tylko zmiany przygotowawcze (numer wersji,
dokumentacja), PR do `main`, tag `v1.1.0` i zwrotne scalenie do `develop`.

**Dlaczego zwrotne scalenie jest potrzebne?** Zmiany przygotowawcze (numer wersji, README)
trafiły tylko do `release/1.1.0` i `main`. Bez scalenia do `develop` następne wydanie
(`develop` → `main`) wróciłoby do starego numeru wersji i zgubiło te zmiany w dokumentacji.
