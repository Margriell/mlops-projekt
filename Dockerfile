# Lab 6: budowa wieloetapowa obrazu API
# Etap 1: budowanie, instalacja zaleznosci do wydzielonego katalogu
FROM python:3.13-slim AS builder
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements-api.txt

# Etap 2: finalny obraz uruchomieniowy
FROM python:3.13-slim
WORKDIR /app

# Lab 9: aktualizacja pakietow systemowych i setuptools z obrazu bazowego,
# zeby skaner Trivy nie zglaszal naprawialnych podatnosci HIGH/CRITICAL
# oraz usuniecie pip (niepotrzebny w dzialajacym kontenerze, a zawiera
# wlasne, starsze kopie bibliotek msgpack i urllib3 w pip/_vendor)
RUN apt-get update && apt-get upgrade -y && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --upgrade "setuptools>=78.1.1" \
    && pip uninstall -y pip \
    && rm -rf /usr/local/lib/python3.13/ensurepip

# Przeniesienie gotowych pakietow z etapu budowania
COPY --from=builder /install /usr/local

# Uzytkownik nieuprzywilejowany zamiast root (Lab 6, cw. samodzielne)
RUN useradd --create-home --uid 1000 aplikacja

# Konfiguracja i kod aplikacji
COPY config.yaml .
COPY src/ ./src/
# Lab 10: model w obrazie (przed budowa: make export-model)
COPY artefakty ./artefakty

USER aplikacja
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
