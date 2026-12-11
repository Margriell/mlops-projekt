import mlflow
import optuna

from src.config import LICZBA_PROB, MLFLOW_URI, NAZWA_BADANIA, OPTUNA_STORAGE
from src.data import load_data, split_data
from src.evaluate import evaluate_model
from src.train import train_model


def objective(trial, X_train, X_test, y_train, y_test):
    with mlflow.start_run(nested=True):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 2, 16),
        }
        mlflow.log_params(params)

        model = train_model(X_train, y_train, params)
        cv_accuracy = evaluate_model(model, X_test, y_test)

        mlflow.log_metric("accuracy", cv_accuracy)
        return cv_accuracy


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(NAZWA_BADANIA)

    study = optuna.create_study(
        study_name=NAZWA_BADANIA,
        storage=OPTUNA_STORAGE,
        direction="maximize",
        load_if_exists=True,
    )

    with mlflow.start_run(run_name="optuna-badanie-glowne"):
        study.optimize(
            lambda trial: objective(trial, X_train, X_test, y_train, y_test),
            n_trials=LICZBA_PROB,
        )
        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_accuracy", study.best_value)

    print(f"Najlepsze parametry: {study.best_params}")
    print(f"Najlepsza trafnosc: {study.best_value:.4f}")


if __name__ == "__main__":
    main()
