"""Pruebas de la validación temporal: sin fuga y con etiquetas conocidas.   uv run pytest"""
import numpy as np
import pandas as pd
import pytest

from src.temporal_split import make_temporal_split, verify_split


@pytest.fixture
def created():
    rng = np.random.default_rng(0)
    start = pd.Timestamp("2025-01-01")
    secs = np.sort(rng.integers(0, 31 * 86400, size=6000))
    return pd.Series(start + pd.to_timedelta(secs, unit="s"))


def test_cortes_sin_fuga_y_etiquetas_conocidas(created):
    split = make_temporal_split(created, test_days=7, n_splits=3, val_days=5, gap_hours=24)
    notes = verify_split(created, split)            # lanza AssertionError si algo está mal
    assert len(split.cuts) == 3 and len(notes) >= 4
    assert created.iloc[split.test_idx].min() >= split.test_start
    assert created.iloc[split.test_idx].max() < split.test_end


def test_ventana_expansiva_crece_y_validaciones_avanzan(created):
    split = make_temporal_split(created)
    sizes = [len(c.train_idx) for c in split.cuts]
    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes)
    starts = [c.val_start for c in split.cuts]
    assert starts == sorted(starts)


def test_ventana_deslizante_limita_el_entrenamiento(created):
    split = make_temporal_split(created, train_window_days=5)
    for c in split.cuts:
        span = created.iloc[c.train_idx].max() - created.iloc[c.train_idx].min()
        assert span <= pd.Timedelta(days=5)


def test_gap_menor_a_24h_se_rechaza(created):
    with pytest.raises(ValueError):
        make_temporal_split(created, gap_hours=12)


def test_verify_detecta_una_fuga(created):
    split = make_temporal_split(created)
    c = split.cuts[0]
    # metemos a entrenamiento una solicitud creada justo antes del corte (etiqueta aún desconocida)
    leaky_idx = np.append(c.train_idx, c.val_idx[0])
    bad_cut = type(c)(c.name, np.sort(leaky_idx), c.val_idx, c.train_start, c.train_end, c.val_start, c.val_end)
    bad = type(split)(split.dev_idx, split.test_idx, split.n_gap, split.dev_start, split.dev_end,
                      split.test_start, split.test_end, split.gap, [bad_cut] + split.cuts[1:])
    with pytest.raises(AssertionError):
        verify_split(created, bad)
