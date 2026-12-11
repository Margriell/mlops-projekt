import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.datasets import load_breast_cancer

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient(tracking_uri="http://127.0.0.1:5000")
client.set_registered_model_alias(
    name="breast_cancer",
    alias="champion",
    version=1,
)

model = mlflow.sklearn.load_model("models:/breast_cancer@champion")

X, _ = load_breast_cancer(return_X_y=True)
predictions = model.predict(X[:10])
print(f"Predykcje dla pierwszych dziesieciu próbek: {predictions}")
