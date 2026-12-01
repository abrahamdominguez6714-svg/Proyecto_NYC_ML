"""Validación temporal con cortes por FECHA y hueco (gap) de 24 h.

Esquema (el tiempo avanza hacia la derecha; cada letra es un bloque de días):

    |---------------------- desarrollo (dev) ----------------------|gap|--- prueba final ---|
    corte 1:  [ entrenamiento ]gap[ validación 1 ]
    corte 2:  [     entrenamiento      ]gap[ validación 2 ]
    corte 3:  [           entrenamiento           ]gap[ validación 3 ]  (termina donde termina dev)

Por qué así:
  * Se entrena SIEMPRE con el pasado y se evalúa con el futuro (walk-forward): es lo que pasaría
    en producción. Un split aleatorio mezclaría días y daría resultados optimistas.
  * El hueco `gap` garantiza que las etiquetas de entrenamiento YA ERAN CONOCIDAS en la fecha del
    corte. P_24h solo se sabe cuando pasaron 24 h desde la creación; si entrenáramos con una
    solicitud creada 3 h antes del corte, solo conoceríamos su etiqueta si ya se hubiera cerrado
    (y eso favorece a las rápidas -> sesgo). Con gap >= 24 h, toda solicitud de entrenamiento
    tuvo tiempo de cumplir sus 24 h.
  * El mismo hueco separa `dev` de la prueba final: el modelo final se entrena con todo `dev`
    y se prueba una sola vez en el último bloque.
  * Los cortes se definen por días calendario (no por número de filas como TimeSeriesSplit),
    porque el volumen de solicitudes cambia entre semana y fin de semana. Es la misma idea que
    TimeSeriesSplit(gap=...) de scikit-learn, pero con fechas legibles para el README.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import (
    GAP_HOURS, N_SPLITS, TARGET_HOURS, TEST_DAYS, TRAIN_WINDOW_DAYS, VAL_DAYS,
)

_FMT = "%Y-%m-%d %H:%M"


@dataclass(frozen=True)
class Cut:
    """Un corte entrenamiento/validación. Los índices son POSICIONES (compatibles con iloc y GridSearchCV)."""
    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp     # límite superior EXCLUIDO de created_date en entrenamiento
    val_start: pd.Timestamp     # = fecha del corte (momento en que "se hace la predicción")
    val_end: pd.Timestamp       # EXCLUIDO


@dataclass(frozen=True)
class TemporalSplit:
    dev_idx: np.ndarray
    test_idx: np.ndarray
    n_gap: int                  # solicitudes en el hueco previo a la prueba (quedan fuera de todo)
    dev_start: pd.Timestamp
    dev_end: pd.Timestamp       # EXCLUIDO
    test_start: pd.Timestamp
    test_end: pd.Timestamp      # EXCLUIDO
    gap: pd.Timedelta
    cuts: list

    @property
    def cv(self) -> list:
        """Lista de (train_idx, val_idx): se la pasamos tal cual a GridSearchCV(cv=...)."""
        return [(c.train_idx, c.val_idx) for c in self.cuts]

    def summary(self, y) -> pd.DataFrame:
        """Tabla de cortes (fechas, tamaños y % de P_24h = 1) lista para el README."""
        y = np.asarray(y)
        rows = []
        for c in self.cuts:
            rows.append({
                "corte": c.name,
                "entrena_desde": c.train_start.strftime(_FMT),
                "entrena_hasta": c.train_end.strftime(_FMT),
                "evalua_desde": c.val_start.strftime(_FMT),
                "evalua_hasta": c.val_end.strftime(_FMT),
                "n_entrena": len(c.train_idx),
                "n_evalua": len(c.val_idx),
                "pct_pos_entrena": 100 * y[c.train_idx].mean(),
                "pct_pos_evalua": 100 * y[c.val_idx].mean(),
            })
        rows.append({
            "corte": "Final (prueba)",
            "entrena_desde": self.dev_start.strftime(_FMT),
            "entrena_hasta": self.dev_end.strftime(_FMT),
            "evalua_desde": self.test_start.strftime(_FMT),
            "evalua_hasta": self.test_end.strftime(_FMT),
            "n_entrena": len(self.dev_idx),
            "n_evalua": len(self.test_idx),
            "pct_pos_entrena": 100 * y[self.dev_idx].mean(),
            "pct_pos_evalua": 100 * y[self.test_idx].mean(),
        })
        return pd.DataFrame(rows)


def make_temporal_split(
    created,
    test_days: int = TEST_DAYS,
    n_splits: int = N_SPLITS,
    val_days: int = VAL_DAYS,
    gap_hours: int = GAP_HOURS,
    train_window_days: int | None = TRAIN_WINDOW_DAYS,
) -> TemporalSplit:
    """Construye el bloque de prueba final y los cortes de validación.

    `created` debe estar ORDENADA cronológicamente (Dataset.load_xy ya lo garantiza).
    """
    created = pd.Series(pd.to_datetime(created)).reset_index(drop=True)
    if not created.is_monotonic_increasing:
        raise ValueError("`created` debe estar ordenada cronológicamente.")
    if gap_hours < TARGET_HOURS:
        raise ValueError(
            f"gap_hours={gap_hours} < TARGET_HOURS={TARGET_HOURS}: las etiquetas de entrenamiento "
            "no estarían completamente conocidas en la fecha del corte."
        )

    gap = pd.Timedelta(hours=gap_hours)
    val_len = pd.Timedelta(days=val_days)

    # Último bloque = los `test_days` días calendario finales (incluyendo el último día completo).
    test_end = created.max().normalize() + pd.Timedelta(days=1)
    test_start = test_end - pd.Timedelta(days=test_days)
    dev_end = test_start - gap

    dev_idx = np.flatnonzero((created < dev_end).to_numpy())
    test_idx = np.flatnonzero((created >= test_start).to_numpy())
    n_gap = len(created) - len(dev_idx) - len(test_idx)
    if len(dev_idx) == 0 or len(test_idx) == 0:
        raise ValueError("No hay datos suficientes para separar desarrollo y prueba. Amplía el periodo en config.py.")

    cuts = []
    for k in range(n_splits):
        # La última ventana de validación termina justo donde termina dev; las demás van hacia atrás.
        val_end = dev_end - val_len * (n_splits - 1 - k)
        val_start = val_end - val_len            # <- fecha del corte
        train_end = val_start - gap              # solo se entrena con lo creado hasta 24 h antes del corte
        train_mask = created < train_end
        if train_window_days is not None:        # ventana deslizante en lugar de expansiva
            train_mask &= created >= train_end - pd.Timedelta(days=train_window_days)
        val_mask = (created >= val_start) & (created < val_end)

        train_idx = np.flatnonzero(train_mask.to_numpy())
        val_idx = np.flatnonzero(val_mask.to_numpy())
        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError(
                f"El corte {k + 1} quedó vacío. Reduce N_SPLITS / VAL_DAYS / TEST_DAYS o amplía el periodo de datos."
            )
        cuts.append(Cut(
            name=f"Corte {k + 1}",
            train_idx=train_idx, val_idx=val_idx,
            train_start=created.iloc[train_idx].min(), train_end=train_end,
            val_start=val_start, val_end=val_end,
        ))

    return TemporalSplit(
        dev_idx=dev_idx, test_idx=test_idx, n_gap=n_gap,
        dev_start=created.iloc[dev_idx].min(), dev_end=dev_end,
        test_start=test_start, test_end=test_end,
        gap=gap, cuts=cuts,
    )


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def verify_split(created, split: TemporalSplit, label_hours: int = TARGET_HOURS) -> list[str]:
    """Comprueba que NO hay fuga temporal y que las etiquetas de entrenamiento ya eran conocidas.

    Lanza AssertionError si algo falla; si todo está bien devuelve frases para imprimir/pegar en el README.
    """
    created = pd.Series(pd.to_datetime(created)).reset_index(drop=True)
    horizon = pd.Timedelta(hours=label_hours)
    notes = []

    # 1) Desarrollo y prueba final
    _check(len(np.intersect1d(split.dev_idx, split.test_idx)) == 0, "dev y prueba comparten solicitudes")
    last_dev = created.iloc[split.dev_idx].max()
    _check(last_dev + horizon <= split.test_start,
           "una solicitud de dev no tuvo 24 h para conocerse antes de la prueba final")
    _check(created.iloc[split.test_idx].min() >= split.test_start, "la prueba contiene solicitudes anteriores a su inicio")
    notes.append(
        f"Prueba final: última solicitud de desarrollo {last_dev:{_FMT}} + {label_hours} h "
        f"<= inicio de la prueba {split.test_start:{_FMT}}."
    )

    # 2) Cada corte
    previous_val_end = None
    for c in split.cuts:
        tr, va = created.iloc[c.train_idx], created.iloc[c.val_idx]
        _check(len(np.intersect1d(c.train_idx, c.val_idx)) == 0, f"{c.name}: entrenamiento y validación se solapan")
        _check(tr.max() + horizon <= c.val_start,
               f"{c.name}: hay solicitudes de entrenamiento cuya etiqueta no era conocida en la fecha del corte")
        _check(va.min() >= c.val_start and va.max() < c.val_end, f"{c.name}: validación fuera de su ventana")
        _check(c.val_end <= split.dev_end, f"{c.name}: la validación invade la zona de prueba")
        if previous_val_end is not None:
            _check(c.val_start >= previous_val_end, f"{c.name}: ventanas de validación solapadas")
        previous_val_end = c.val_end
        notes.append(
            f"{c.name}: última solicitud de entrenamiento {tr.max():{_FMT}} + {label_hours} h "
            f"<= fecha del corte {c.val_start:{_FMT}} (etiquetas conocidas)."
        )

    notes.append(f"{split.n_gap} solicitudes caen en el hueco de {int(split.gap.total_seconds() // 3600)} h previo a la prueba y quedan fuera de todo.")
    return notes
