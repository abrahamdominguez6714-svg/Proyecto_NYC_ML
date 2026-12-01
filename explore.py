"""Radiografía de los datos ANTES de entrenar:  uv run python explore.py

Sirve para tres decisiones del informe:
  * ¿Cuántas solicitudes hay y cuántas se descartan por los filtros del target?
  * ¿Qué tan balanceado está P_24h?  -> ayuda a justificar la métrica principal.
  * ¿Cómo quedan los cortes temporales con los parámetros de config.py?
"""
import pandas as pd

from src.config import (
    CAT_FEATURES, MIN_SECONDS, REPORTS_DIR, TARGET, TARGET_HOURS, TIME_COL,
)
from src.io import Dataset
from src.target import make_target
from src.temporal_split import make_temporal_split, verify_split


def main() -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    ds = Dataset()
    raw = ds.load_df()

    # 1) Crudo y filtros del target --------------------------------------------------------------
    created = pd.to_datetime(raw["created_date"])
    closed = pd.to_datetime(raw["closed_date"])
    diff = closed - created
    print("=" * 70)
    print(f"1. DATOS CRUDOS: {len(raw):,} solicitudes")
    print(f"   Periodo creado: {created.min()}  ->  {created.max()}")
    print(f"   Sin closed_date (siguen abiertas / sin cierre): {closed.isna().sum():,}")
    print(f"   Cierre en <= 150 s o negativo (se descartan):    {(diff.dt.total_seconds() <= 150).sum():,}")
    print("\n   Valores faltantes por columna:")
    print(raw.isna().sum().to_string())

    df = make_target(raw).sort_values([TIME_COL, "unique_key"], kind="stable").reset_index(drop=True)
    print(f"\n   Quedan {len(df):,} solicitudes tras los filtros ({100 * len(df) / len(raw):.1f} % del crudo)")

    # 2) Balance del target -----------------------------------------------------------------------
    pos = df[TARGET].mean()
    print("\n" + "=" * 70)
    print(f"2. TARGET {TARGET} (1 = se cierra en < {TARGET_HOURS} h)")
    print(f"   P_24h = 1: {df[TARGET].sum():,} ({100 * pos:.1f} %)   |   P_24h = 0: {(df[TARGET] == 0).sum():,} ({100 * (1 - pos):.1f} %)")
    print(f"   Una regla que SIEMPRE prediga la clase mayoritaria acierta {100 * max(pos, 1 - pos):.1f} % "
          "(esa es la exactitud a superar).")
    print("\n   Mediana de horas hasta el cierre:", round(df["Diff"].dt.total_seconds().median() / 3600, 1))

    # 3) Variables --------------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("3. VARIABLES PREDICTORAS (todas conocidas al registrar la solicitud)")
    for col in CAT_FEATURES:
        print(f"   {col}: {df[col].nunique()} categorías")
    top = (df.groupby("complaint_type")[TARGET].agg(n="size", pct_P24h=lambda s: 100 * s.mean())
             .sort_values("n", ascending=False).head(10).round(1))
    print("\n   10 tipos de queja más frecuentes y su % de cierre rápido:")
    print(top.to_string())
    print("\n   % de cierre rápido por borough:")
    print((df.groupby("borough")[TARGET].agg(n="size", pct_P24h=lambda s: 100 * s.mean()).round(1)).to_string())

    # 4) Volumen diario ---------------------------------------------------------------------------
    daily = (df.assign(dia=df[TIME_COL].dt.normalize())
               .groupby("dia")[TARGET].agg(n="size", pct_P24h=lambda s: 100 * s.mean()).round(1))
    daily.to_csv(REPORTS_DIR / "explore_diario.csv")
    print("\n" + "=" * 70)
    print("4. VOLUMEN Y % P_24h POR DÍA (guardado en reports/explore_diario.csv)")
    print(daily.to_string())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 3.6))
        ax.bar(daily.index, daily["n"], color="#9ecae1")
        ax.set_ylabel("solicitudes por día")
        ax2 = ax.twinx()
        ax2.plot(daily.index, daily["pct_P24h"], color="#d6604d", marker="o")
        ax2.set_ylabel("% con P_24h = 1")
        ax.set_title("Volumen diario y proporción de cierres rápidos")
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / "explore_diario.png", dpi=150)
        plt.close(fig)
    except Exception as exc:  # la figura es opcional
        print("   (no se pudo guardar la figura:", exc, ")")

    # 5) Cortes temporales con los parámetros actuales ------------------------------------------
    print("\n" + "=" * 70)
    print("5. VISTA PREVIA DE LOS CORTES TEMPORALES (parámetros en config.py)")
    split = make_temporal_split(df[TIME_COL])
    for note in verify_split(df[TIME_COL], split):
        print("   ✔", note)
    print()
    print(split.summary(df[TARGET]).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
