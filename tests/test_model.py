import numpy as np

from src.data import load_data, split_data
from src.evaluate import evaluate_model
from src.train import train_model


def test_load_data():
    """Test danych wymiary, kompletnosc i liczba klas."""
    X, y = load_data()
    assert X.shape[0] == y.shape[0]
    assert not np.isnan(X).any()
    assert len(np.unique(y)) == 2


def test_ksztalt_predykcji():
    """Test kontraktu: ksztalt i dziedzina predykcji."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_model(X_train, y_train)
    predykcje = model.predict(X_test)
    assert predykcje.shape[0] == X_test.shape[0]
    assert set(np.unique(predykcje)).issubset({0, 1})


def test_prog_trafnosci():
    """Test walidacyjny: minimalna akceptowalna jakosc modelu."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_model(X_train, y_train)
    accuracy = evaluate_model(model, X_test, y_test)
    assert accuracy > 0.90


def test_split_data_licznosci():
    """Lab 4, cw. samodzielne 1: licznosci i proporcja podzialu zgodne z test_size."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.25)
    assert len(X_train) + len(X_test) == len(X)
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)
    assert abs(len(X_test) / len(X) - 0.25) < 0.01


def test_proporcje_klas_po_stratyfikacji():
    """Lab 4, cw. samodzielne 1: podzial stratyfikowany zachowuje proporcje klas."""
    X, y = load_data()
    _, _, y_train, y_test = split_data(X, y)
    assert abs(y_train.mean() - y.mean()) < 0.01
    assert abs(y_test.mean() - y.mean()) < 0.01
