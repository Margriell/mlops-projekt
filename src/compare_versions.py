from mlflow import MlflowClient

MODEL_NAME = "breast_cancer"
client = MlflowClient(tracking_uri="http://127.0.0.1:5000")

# 1. Pobranie informacji o wersjach modelu z rejestru
mv1 = client.get_model_version(name=MODEL_NAME, version=1)
mv2 = client.get_model_version(name=MODEL_NAME, version=2)

# 2. Odczytanie id uruchomien (runs) i pobranie z nich metryk
run1 = client.get_run(mv1.run_id)
run2 = client.get_run(mv2.run_id)

f1_v1 = run1.data.metrics.get("f1_macro", 0)
acc_v1 = run1.data.metrics.get("accuracy", 0)

f1_v2 = run2.data.metrics.get("f1_macro", 0)
acc_v2 = run2.data.metrics.get("accuracy", 0)

# 3. Wypisanie porownania
print(f"--- Porownanie wersji modelu '{MODEL_NAME}' ---")
print(f"Wersja 1: Accuracy = {acc_v1:.4f}, F1 = {f1_v1:.4f}")
print(f"Wersja 2: Accuracy = {acc_v2:.4f}, F1 = {f1_v2:.4f}")

# 4. Automatyczne przepinanie aliasu "champion" na podstawie F1
best_version = 1 if f1_v1 >= f1_v2 else 2
print(f"\nWersja {best_version} ma wyzszy wynik F1. Przypinanie aliasu 'champion'...")

client.set_registered_model_alias(
    name=MODEL_NAME, alias="champion", version=best_version
)
print("Gotowe!")
