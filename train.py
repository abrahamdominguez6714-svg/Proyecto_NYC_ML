"""Punto de entrada del experimento:  uv run python train.py

Pasos (cada uno vive en su módulo de src/):
  1. Cargar datos y construir el target            (io.py, target.py)
  2. Diseñar y VERIFICAR la validación temporal    (temporal_split.py)
  3. Comparar modelos y ajustar hiperparámetros con los mismos cortes   (models.py, evaluation.py)
  4. Elegir el modelo con la métrica principal definida en config.py
  5. Evaluarlo UNA vez en el bloque final, con matriz de confusión      (evaluation.py)
  6. Guardar tablas y figuras en reports/ para el README                (report.py)

Opciones útiles:
  uv run python train.py --models dummy baseline_tipo logreg rf     (sin kNN ni SVM, más rápido)
"""
import argparse
import json
import time

import pandas as pd

from src.config import (
    GAP_HOURS, MODELS_TO_RUN, N_SPLITS, PRIMARY_METRIC, REPORTS_DIR, SEED, TEST_DAYS, VAL_DAYS,
)
from src.evaluation import final_evaluate, n_configs, plot_confusion_matrix, search_model
from src.io import Dataset
from src.models import get_models
from src.report import write_tables
from src.temporal_split import make_temporal_split, verify_split


def train(model_names: list[str], n_jobs: int = -1) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    specs = get_models()
    unknown = [m for m in model_names if m not in specs]
    if unknown:
        raise SystemExit(f"Modelos desconocidos: {unknown}. Disponibles: {list(specs)}")
    if not any(not specs[m].is_baseline for m in model_names):
        raise SystemExit("Incluye al menos un modelo que no sea referencia (baseline).")

    # 1) Datos ------------------------------------------------------------------------------
    X, y, created = Dataset().load_xy()
    print(f"Datos: {len(X):,} solicitudes ({created.min():%Y-%m-%d} a {created.max():%Y-%m-%d}), "
          f"{100 * y.mean():.1f} % con P_24h = 1")

    # 2) Validación temporal ----------------------------------------------------------------
    split = make_temporal_split(created)
    print("\nVerificación anti-fuga:")
    for note in verify_split(created, split):
        print("  ✔", note)
    summary = split.summary(y)
    summary.to_csv(REPORTS_DIR / "cortes.csv", index=False)
    print("\n" + summary.round(1).to_string(index=False))

    # dev es un prefijo del conjunto ordenado, así que las posiciones de los cortes sirven tal cual en X_dev
    X_dev, y_dev = X.iloc[split.dev_idx], y.iloc[split.dev_idx]
    X_test, y_test = X.iloc[split.test_idx], y.iloc[split.test_idx]
    cut_names = [c.name for c in split.cuts]

    # 3) Comparar modelos en los MISMOS cortes ----------------------------------------------
    print(f"\nMétrica principal: {PRIMARY_METRIC}")
    results = {}
    for i, name in enumerate(model_names, start=1):
        spec = specs[name]
        print(f"[{i}/{len(model_names)}] {spec.label}: {n_configs(spec)} configuración(es) x {len(cut_names)} cortes ...", flush=True)
        results[name] = search_model(spec, X_dev, y_dev, split.cv, cut_names, PRIMARY_METRIC, n_jobs)
        r = results[name]
        print(f"      mejor: {r.best_params or '(sin hiperparámetros)'} | "
              f"{PRIMARY_METRIC} medio = {r.primary_mean:.3f} ± {r.primary_std:.3f} | {r.seconds:.0f} s")

    # 4) Elegir el modelo (solo entre los que no son referencia) ------------------------------
    candidates = {n: r for n, r in results.items() if not specs[n].is_baseline}
    winner = max(candidates, key=lambda n: (candidates[n].primary_mean, -candidates[n].primary_std))
    print(f"\nModelo elegido: {specs[winner].label} ({PRIMARY_METRIC} medio entre cortes = {results[winner].primary_mean:.3f})")

    # 5) Prueba final: el elegido (y, solo como contexto, las referencias) ---------------------
    final_rows, final_models = [], {}
    for name in results:
        if name != winner and not specs[name].is_baseline:
            continue
        model, metrics, cm = final_evaluate(specs[name], results[name].best_params, X_dev, y_dev, X_test, y_test)
        final_models[name] = (metrics, cm)
        final_rows.append({"modelo": specs[name].label, "rol": "ELEGIDO" if name == winner else "referencia", **metrics})
    final_df = pd.DataFrame(final_rows).sort_values("rol", ascending=True, key=lambda s: s != "ELEGIDO")
    metrics_w, cm_w = final_models[winner]
    print("\nResultado en el bloque final (prueba):")
    print(final_df.round(3).to_string(index=False))
    print(f"\nMatriz de confusión (filas = real, columnas = predicho):\n{cm_w}")

    # 6) Guardar para el README ------------------------------------------------------------------
    plot_confusion_matrix(cm_w, REPORTS_DIR / "matriz_confusion.png",
                          f"{specs[winner].label}\nbloque final ({len(y_test):,} solicitudes)")
    pd.concat([r.all_configs for r in results.values()], ignore_index=True).to_csv(
        REPORTS_DIR / "configuraciones_probadas.csv", index=False)
    pd.concat([r.per_cut.assign(modelo=r.label) for r in results.values()], ignore_index=True).to_csv(
        REPORTS_DIR / "metricas_por_corte.csv", index=False)
    (REPORTS_DIR / "resultado_final.json").write_text(json.dumps({
        "modelo_elegido": winner,
        "mejores_hiperparametros": {k: (None if v is None else v) for k, v in results[winner].best_params.items()},
        "metrica_principal": PRIMARY_METRIC,
        "metrica_principal_media_cortes": results[winner].primary_mean,
        "metricas_prueba": metrics_w,
        "matriz_confusion": {"filas_real": [0, 1], "columnas_pred": [0, 1], "valores": cm_w.tolist()},
        "parametros": {"seed": SEED, "test_days": TEST_DAYS, "n_splits": N_SPLITS, "val_days": VAL_DAYS, "gap_hours": GAP_HOURS},
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    write_tables(
        REPORTS_DIR / "tablas.md", summary=summary, results=results, winner=winner, primary=PRIMARY_METRIC,
        final_rows=final_df, cm=cm_w, cm_png="reports/matriz_confusion.png",
        config_note=(f"El modelo elegido se reentrenó con todo el bloque de desarrollo ({len(y_dev):,} solicitudes) y se evaluó "
                     f"una sola vez en la prueba ({len(y_test):,} solicitudes). Las filas de referencia son solo contexto: "
                     "no participaron en la selección."),
    )
    print(f"\nListo. Tablas y figuras en {REPORTS_DIR}/ (empieza por tablas.md).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experimento NYC 311 · P_24h")
    parser.add_argument("--models", nargs="+", default=MODELS_TO_RUN, help="modelos a correr (ver src/models.py)")
    parser.add_argument("--n-jobs", type=int, default=-1, help="procesos en paralelo para la búsqueda (-1 = todos)")
    args = parser.parse_args()
    start = time.time()
    train(args.models, args.n_jobs)
    print(f"Tiempo total: {(time.time() - start) / 60:.1f} min")
