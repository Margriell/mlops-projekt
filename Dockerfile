# Lab 6: budowa wieloetapowa obrazu API
# Etap 1: budowanie, instalacja zaleznosci do wydzielonego katalogu
FROM python:3.13-slim AS builder
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements-api.txt

# Etap 2: finalny obraz uruchomieniowy
FROM python:3.13-slim
WORKDIR /app

# Przeniesienie gotowych pakietow z etapu budowania
COPY --from=builder /install /usr/local

# Uzytkownik nieuprzywilejowany zamiast root (Lab 6, cw. samodzielne)
RUN useradd --create-home --uid 1000 aplikacja

# Konfiguracja i kod aplikacji
COPY config.yaml .
COPY src/ ./src/

USER aplikacja
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
