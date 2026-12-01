"""Modelos candidatos, referencias (baselines) y rejillas de hiperparámetros.

Cada modelo se describe con un `ModelSpec`: el Pipeline (preprocesador + modelo), su rejilla de
hiperparámetros y, por escrito, qué ventaja esperamos y qué limitación puede afectarlo
(el enunciado pide justificarlo; train.py y el README leen estos textos).

Convención: el paso del modelo SIEMPRE se llama "model", así que los hiperparámetros se escriben
`model__<parametro>` (sintaxis de scikit-learn para Pipelines).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.config import SEED
from src.preprocessor import build_preprocessor


class MajorityByComplaint(ClassifierMixin, BaseEstimator):
    """Referencia "inteligente": para cada tipo de queja predice la tasa de P_24h = 1 vista en el entrenamiento.

    Si un modelo complejo no supera a esta regla, no está aprendiendo nada más allá del tipo de queja.
    Los tipos con menos de `min_count` ejemplos (o nunca vistos) reciben la tasa global.
    """

    def __init__(self, column: str = "complaint_type", min_count: int = 5):
        self.column = column
        self.min_count = min_count

    def fit(self, X, y):
        X = pd.DataFrame(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.prior_ = float(y.mean())
        stats = pd.DataFrame({"k": X[self.column].to_numpy(), "y": y}).groupby("k")["y"].agg(["mean", "count"])
        self.rates_ = stats.loc[stats["count"] >= self.min_count, "mean"].to_dict()
        return self

    def predict_proba(self, X):
        p1 = pd.DataFrame(X)[self.column].map(self.rates_).fillna(self.prior_).to_numpy(dtype=float)
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


@dataclass
class ModelSpec:
    name: str
    label: str
    pipeline: Pipeline
    grid: dict = field(default_factory=dict)
    is_baseline: bool = False
    ventaja: str = ""
    limitacion: str = ""


def _pipe(model, preprocess: bool = True) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor() if preprocess else "passthrough"),
        ("model", model),
    ])


def get_models() -> dict[str, ModelSpec]:
    """Registro de modelos. Para agregar uno nuevo basta con añadir otro ModelSpec aquí."""
    specs = [
        ModelSpec(
            name="dummy", label="Referencia: clase mayoritaria",
            pipeline=_pipe(DummyClassifier(strategy="prior"), preprocess=False),
            is_baseline=True,
            ventaja="Piso mínimo: cuánto se gana respecto a no usar ninguna variable.",
            limitacion="No usa información de la solicitud; su AUC es 0.5 por construcción.",
        ),
        ModelSpec(
            name="baseline_tipo", label="Referencia: tasa por tipo de queja",
            pipeline=_pipe(MajorityByComplaint(), preprocess=False),
            grid={"model__min_count": [5, 30]},
            is_baseline=True,
            ventaja="Regla simple y explicable; muchos tipos de queja siguen el mismo proceso de atención, "
                    "así que es una referencia fuerte.",
            limitacion="Ignora hora, día, borough y canal, y no combina variables; los tipos nuevos caen en la tasa global.",
        ),
        ModelSpec(
            name="logreg", label="Regresión logística",
            pipeline=_pipe(LogisticRegression(max_iter=2000, solver="lbfgs")),
            grid={"model__C": [0.01, 0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]},
            ventaja="Rápida y estable con muchas columnas one-hot; la regularización (C) limita el sobreajuste "
                    "y los coeficientes son interpretables.",
            limitacion="Solo relaciones lineales en el log-odds: no captura interacciones (tipo de queja x hora) "
                       "ni que la hora es cíclica.",
        ),
        ModelSpec(
            name="rf", label="Bosque aleatorio",
            pipeline=_pipe(RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1)),
            grid={"model__max_depth": [8, 16, None], "model__min_samples_leaf": [1, 5, 20]},
            ventaja="Captura interacciones y no linealidades entre tipo de queja, borough y hora sin necesitar escalado.",
            limitacion="Con one-hot de muchas categorías los árboles se fragmentan y pueden sobreajustar a patrones "
                       "del periodo de entrenamiento; es el más lento de los tres rápidos.",
        ),
        ModelSpec(
            name="knn", label="k vecinos más cercanos",
            pipeline=_pipe(KNeighborsClassifier(n_jobs=1)),
            grid={"model__n_neighbors": [15, 51, 101], "model__weights": ["uniform", "distance"]},
            ventaja="No supone ninguna forma para la frontera; sirve si solicitudes "
                    "parecidas tienden a tener el mismo desenlace.",
            limitacion="Con muchas columnas one-hot las distancias pierden significado, es lento al predecir "
                       "y sensible a la escala.",
        ),
        ModelSpec(
            name="svm", label="SVM (kernel RBF)",
            pipeline=_pipe(SVC(kernel="rbf", gamma="scale", cache_size=1000, random_state=SEED)),
            grid={"model__C": [0.5, 2.0, 8.0]},
            ventaja="Frontera flexible con kernel RBF; suele rendir bien con dimensión alta y tamaño medio.",
            limitacion="Costo cuadrático en el número de filas (lento si hay muchas), sensible a C y gamma, "
                       "y sin probabilidades nativas (el AUC se calcula con decision_function).",
        ),
    ]
    return {s.name: s for s in specs}
