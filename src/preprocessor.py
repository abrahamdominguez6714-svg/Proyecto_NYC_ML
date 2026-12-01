"""Preprocesamiento: imputación + escalado (numéricas) e imputación + one-hot (categóricas).

IMPORTANTE: este objeto NO se ajusta aquí. Se mete dentro de un Pipeline junto con el modelo, y
GridSearchCV hace `fit` del Pipeline completo en cada corte usando SOLO las filas de entrenamiento
de ese corte. Así las medianas, la media/desviación del escalador y las categorías del one-hot
nunca "ven" la validación ni la prueba (en el notebook de clase el preprocesador se ajustaba con
todo el dataset: eso es fuga de información).

Cambio respecto a clase: la variable numérica es una sola (`hour`) y no tiene faltantes, por lo que
KNNImputer no tenía vecinos con qué trabajar (necesita otras columnas numéricas). Se usa la mediana,
que es simple, estable y se calcula solo con el entrenamiento.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CAT_FEATURES, NUM_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """ColumnTransformer sin ajustar."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),          # necesario para regresión logística, SVM y kNN
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="sin_dato")),
        # handle_unknown="ignore": en el futuro pueden aparecer tipos de queja que no estaban en el
        # entrenamiento; en vez de fallar, se codifican como un vector de ceros.
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUM_FEATURES),
        ("cat", categorical, CAT_FEATURES),
    ])
