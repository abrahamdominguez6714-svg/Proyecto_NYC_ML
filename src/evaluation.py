"""Evaluación: búsqueda de hiperparámetros con los cortes temporales y evaluación final en la prueba.

Flujo (lo orquesta train.py):
  1. `search_model`  -> para cada modelo prueba TODAS sus configuraciones en los MISMOS cortes y
                        guarda las métricas de cada corte.
  2. (train.py elige el modelo con la mejor métrica principal promedio entre cortes.)
  3. `final_evaluate`-> reentrena el modelo elegido con todo `dev` y lo evalúa UNA vez en la prueba.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, make_scorer, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, ParameterGrid

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
SCORING = {
    "accuracy": "accuracy",
    # zero_division=0: si una configuración nunca predice la clase 1, la precisión vale 0 (no hay error ni aviso)
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",   # usa predict_proba o, si no existe (SVM), decision_function
}


@dataclass
class SearchResult:
    name: str
    label: str
    best_params: dict
    per_cut: pd.DataFrame      # una fila por corte con las 5 métricas de la MEJOR configuración
    primary_mean: float
    primary_std: float
    all_configs: pd.DataFrame  # una fila por configuración probada
    seconds: float


def config_to_str(params: dict) -> str:
    return ", ".join(f"{k.replace('model__', '')}={v}" for k, v in params.items()) or "(sin hiperparámetros)"


def search_model(spec, X_dev, y_dev, cv, cut_names, primary: str, n_jobs: int = -1) -> SearchResult:
    """Prueba todas las configuraciones de `spec.grid` en los cortes `cv` (los mismos para todos los modelos)."""
    start = time.time()
    gs = GridSearchCV(
        estimator=spec.pipeline, param_grid=spec.grid, scoring=SCORING,
        refit=False,            # el reentrenamiento final lo hacemos nosotros, solo para el modelo ganador
        cv=cv, n_jobs=n_jobs,
        error_score="raise",    # si algo falla, que se note (no queremos NaN silenciosos)
    )
    gs.fit(X_dev, y_dev)
    res = pd.DataFrame(gs.cv_results_)
    n_cuts = len(cv)

    primary_by_cut = res[[f"split{k}_test_{primary}" for k in range(n_cuts)]].to_numpy(dtype=float)
    means, stds = primary_by_cut.mean(axis=1), primary_by_cut.std(axis=1)
    best = int(np.lexsort((stds, -means))[0])   # mayor media; a igualdad, menor variabilidad entre cortes

    per_cut = pd.DataFrame([
        {"corte": cut_names[k], **{m: float(res.loc[best, f"split{k}_test_{m}"]) for m in METRICS}}
        for k in range(n_cuts)
    ])
    all_configs = pd.DataFrame({
        "modelo": spec.label,
        "configuracion": [config_to_str(p) for p in res["params"]],
        **{cut_names[k]: primary_by_cut[:, k] for k in range(n_cuts)},
        f"media_{primary}": means,
        f"desv_{primary}": stds,
        "seg_por_ajuste": res["mean_fit_time"].to_numpy(dtype=float),
    })
    return SearchResult(
        name=spec.name, label=spec.label, best_params=res.loc[best, "params"],
        per_cut=per_cut, primary_mean=float(means[best]), primary_std=float(stds[best]),
        all_configs=all_configs, seconds=time.time() - start,
    )


def n_configs(spec) -> int:
    return len(ParameterGrid(spec.grid))


def _scores(model, X) -> np.ndarray:
    """Puntaje continuo de la clase 1 (para el AUC)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def final_evaluate(spec, params: dict, X_dev, y_dev, X_test, y_test):
    """Entrena con TODO el desarrollo y evalúa una sola vez en el bloque de prueba final."""
    model = clone(spec.pipeline).set_params(**params).fit(X_dev, y_dev)
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, _scores(model, X_test)),
    }
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])   # filas = real, columnas = predicho
    return model, {k: float(v) for k, v in metrics.items()}, cm


def plot_confusion_matrix(cm, path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")   # sin ventana: solo guarda el PNG
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ConfusionMatrixDisplay(cm, display_labels=["≥ 24 h (0)", "< 24 h (1)"]).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(title)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
