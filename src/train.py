import mlflow
import mlflow.sklearn
import optuna
from mlflow import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from src.config import (
    ALIAS_MODELU,
    EKSPERYMENT_TRENINGU,
    MLFLOW_URI,
    NAZWA_BADANIA,
    NAZWA_MODELU,
    OPTUNA_STORAGE,
)
from src.data import load_data, split_data
from src.evaluate import evaluate_model

# Najlepszy wynik Optuny; uzywane takze w CD, gdzie nie ma pliku optuna.db
DOMYSLNE_PARAMETRY = {"n_estimators": 50, "max_depth": 5}


def get_best_params():
    try:
        study = optuna.load_study(study_name=NAZWA_BADANIA, storage=OPTUNA_STORAGE)
        return study.best_params
    except KeyError:
        print("Studium Optuny nie istnieje, uzyto parametrow domyslnych.")
        return DOMYSLNE_PARAMETRY


def train_model(X_train, y_train, params=None):
    if params is None:
        params = DOMYSLNE_PARAMETRY
    model = RandomForestClassifier(random_state=42, **params)
    model.fit(X_train, y_train)
    return model


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    params = get_best_params()
    model = train_model(X_train, y_train, params)
    accuracy = evaluate_model(model, X_test, y_test)
    f1 = f1_score(y_test, model.predict(X_test), average="macro")
    print(f"Trafnosc modelu na zbiorze testowym: {accuracy:.4f}")

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EKSPERYMENT_TRENINGU)

    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_macro", f1)

        sygnatura = mlflow.models.infer_signature(X_train, model.predict(X_train))
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=sygnatura,
            registered_model_name=NAZWA_MODELU,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    # Przepiecie aliasu champion na nowo zarejestrowana wersje (Lab 5/6)
    wersja = info.registered_model_version
    MlflowClient(MLFLOW_URI).set_registered_model_alias(
        NAZWA_MODELU, ALIAS_MODELU, wersja
    )
    print(f"Zarejestrowano {NAZWA_MODELU} w wersji {wersja} (@{ALIAS_MODELU})")


if __name__ == "__main__":
    main()
