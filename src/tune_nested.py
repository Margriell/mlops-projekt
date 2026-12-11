import mlflow
import optuna
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split

TRACKING_URI = "http://127.0.0.1:5000"
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("lab3-optuna-zagniezdzone")

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)


def objective(trial: optuna.Trial) -> float:
    # Konstrukcja z instrukcji: uruchomienie zagniezdzone
    with mlflow.start_run(nested=True):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "max_depth": trial.suggest_int("max_depth", 2, 16),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "random_state": 42,
        }

        # Reczne logowanie dla kazdej zagniezdzonej proby
        mlflow.log_params(params)

        model = RandomForestClassifier(**params)
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        cv_accuracy = scores.mean()

        mlflow.log_metric("cv_accuracy", cv_accuracy)

        return cv_accuracy


study = optuna.create_study(study_name="lab3-optuna-zagniezdzone", direction="maximize")

# Uruchomienie nadrzedne
with mlflow.start_run(run_name="optuna-badanie-glowne"):
    # Odpalamy optymalizacje bez callbacku
    study.optimize(objective, n_trials=10)

    # Rejestracja najlepszych wynikow do uruchomienia nadrzednego
    mlflow.log_params(study.best_params)
    mlflow.log_metric("best_cv_accuracy", study.best_value)

print("Gotowe. Sprawdz interfejs MLflow!")
