"""Genera reports/tablas.md: las tablas del README ya calculadas, para copiar y pegar.

Así los números del informe salen directamente del código y no se teclean a mano (menos errores).
"""
from __future__ import annotations

import pandas as pd

from src.evaluation import METRICS, config_to_str


def _md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".3f")


def _md_text(summary: pd.DataFrame) -> str:
    """Tabla de cortes con % a un decimal (disable_numparse evita que tabulate los vuelva a formatear)."""
    txt = summary.copy()
    for c in ("pct_pos_entrena", "pct_pos_evalua"):
        txt[c] = txt[c].map("{:.1f}".format)
    return txt.to_markdown(index=False, disable_numparse=True)


def error_interpretation(cm) -> str:
    """Explica cada tipo de error con los números reales (el equipo debe revisar y adaptar el texto)."""
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return (
        "Clase positiva = la solicitud **se cierra en menos de 24 h** (P_24h = 1).\n\n"
        f"- **Verdaderos positivos (TP = {tp})**: se predijo cierre rápido y fue rápido.\n"
        f"- **Verdaderos negativos (TN = {tn})**: se predijo cierre lento (≥ 24 h) y fue lento.\n"
        f"- **Falsos positivos (FP = {fp})**: se predijo cierre rápido, pero tardó 24 h o más. "
        "Es el error más costoso para el ciudadano: se le puede prometer o hacer esperar una resolución rápida que no llega, "
        "y la dependencia subestima su carga de trabajo.\n"
        f"- **Falsos negativos (FN = {fn})**: se predijo cierre lento, pero se resolvió en menos de 24 h. "
        "Es un error más benigno: se sobreestima el tiempo de espera o se reserva capacidad que no hizo falta."
    )


def write_tables(path, *, summary: pd.DataFrame, results: dict, winner: str, primary: str,
                 final_rows: pd.DataFrame, cm, cm_png: str, config_note: str) -> None:
    cut_names = list(results[winner].per_cut["corte"])
    parts = [
        "<!-- Archivo generado por train.py. No lo edites a mano: vuelve a correr el experimento. -->\n",
        "## Cortes temporales\n",
        "Las fechas de `entrena_hasta` y `evalua_hasta` están excluidas. "
        "`pct_pos_*` es el porcentaje de solicitudes con P_24h = 1.\n",
        _md_text(summary),
    ]

    # Métrica principal por corte (mejor configuración de cada modelo)
    rows = []
    for r in results.values():
        values = r.per_cut[primary].to_list()
        rows.append({"modelo": r.label + (" ★" if r.name == winner else ""),
                     **dict(zip(cut_names, values)), "media": r.primary_mean, "desv": r.primary_std})
    parts += [f"\n## Métrica principal ({primary}) por corte — mejor configuración de cada modelo\n",
              "★ = modelo elegido (mayor media entre cortes entre los modelos no-referencia).\n",
              _md(pd.DataFrame(rows))]

    # Mejor configuración
    parts += ["\n## Mejor configuración por modelo\n",
              _md(pd.DataFrame([{"modelo": r.label, "mejor_configuracion": config_to_str(r.best_params),
                                 "segundos_busqueda": r.seconds} for r in results.values()]))]

    # Todas las métricas del modelo elegido
    w = results[winner]
    parts += [f"\n## Todas las métricas por corte — {w.label}\n", _md(w.per_cut)]

    # Todas las configuraciones probadas
    parts += ["\n## Todas las configuraciones probadas\n",
              _md(pd.concat([r.all_configs for r in results.values()], ignore_index=True))]

    # Resultado final
    parts += ["\n## Resultado en el bloque final (prueba)\n", config_note + "\n", _md(final_rows)]

    # Matriz de confusión
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    cm_df = pd.DataFrame({"": ["Real ≥ 24 h (0)", "Real < 24 h (1)"],
                          "Predicho ≥ 24 h (0)": [tn, fn], "Predicho < 24 h (1)": [fp, tp]})
    parts += ["\n## Matriz de confusión (modelo elegido, bloque final)\n", f"![Matriz de confusión]({cm_png})\n",
              _md(cm_df), "\n### Qué significa cada error\n", error_interpretation(cm)]

    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
