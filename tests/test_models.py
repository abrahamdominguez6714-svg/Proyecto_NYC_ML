"""Pruebas de la referencia por tipo de queja y del registro de modelos.   uv run pytest"""
import numpy as np
import pandas as pd
import pytest

from src.models import MajorityByComplaint, get_models


def test_baseline_por_tipo():
    X = pd.DataFrame({"complaint_type": ["A"] * 10 + ["B"] * 10})
    y = np.array([1] * 9 + [0] + [0] * 9 + [1])
    model = MajorityByComplaint(min_count=5).fit(X, y)
    proba = model.predict_proba(pd.DataFrame({"complaint_type": ["A", "B", "NUEVO"]}))[:, 1]
    assert proba[0] == pytest.approx(0.9) and proba[1] == pytest.approx(0.1)
    assert proba[2] == pytest.approx(0.5)            # tipo nunca visto -> tasa global
    assert model.predict(pd.DataFrame({"complaint_type": ["A", "B"]})).tolist() == [1, 0]


def test_registro_de_modelos_tiene_referencias_y_justificacion():
    specs = get_models()
    assert {"dummy", "baseline_tipo", "logreg", "rf", "knn", "svm"} <= set(specs)
    assert sum(s.is_baseline for s in specs.values()) == 2
    for s in specs.values():
        assert s.ventaja and s.limitacion          # el enunciado pide justificar cada modelo
        assert all(k.startswith("model__") for k in s.grid)
