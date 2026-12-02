# ¿Se cerrará en menos de 24 horas? Predicción para solicitudes NYC 311

**Actividad:** ejercicio modular del tema 05 · Introducción a la IA y ML (CUGDL)
**Integrantes:** Abraham Dominguez Valdez, Angel Said Vazquez Cisneros, Cristopher Altamirano Hernandez y Adrian Carrera Ahumada 

---

## 1. Objetivo, fuente de datos y target

**Objetivo.** Determinar qué modelo de clasificación predice mejor si una solicitud de NYC 311 se cerrará
en menos de 24 horas, imaginando que la predicción se hace **en el momento en que se registra la solicitud**
y que el modelo solo conoce lo que había pasado hasta esa fecha.

**Fuente.** NYC Open Data, conjunto _311 Service Requests from 2010 to Present_
(identificador `erm2-nwe9`), consultado con la API Socrata:
`https://data.cityofnewyork.us/resource/erm2-nwe9.json`.

**Muestra.** Solicitudes creadas entre `DATE_FROM` y `DATE_TO` de `src/config.py`
(del 1 al 31 de enero de 2025) con `unique_key` terminada en 0, lo que da una muestra de ~10 %
(igual que en clase). Se descargaron 34,812 solicitudes y después de los filtros del target quedaron
**33,908** (97.4 %).

**Target `P_24h`.**

```
Diff  = closed_date − created_date
P_24h = 1  si Diff < 24 h      (se cierra rápido)
        0  si Diff ≥ 24 h
```

Igual que en clase, se descartan las solicitudes cerradas en 150 segundos o menos (cierres automáticos o
espurios), las que tienen `Diff` negativo y las que no tienen `closed_date`
(`KEEP_UNCLOSED = False` en `config.py`; con `True` se conservarían como `P_24h = 0`).
Con estos filtros se descartaron 273 solicitudes sin `closed_date` y 631 cerradas en 150 s o menos (o con
`Diff` negativo). De las 33,908 que quedan, **19,193 (56.6 %) tienen `P_24h = 1`** y 14,715 (43.4 %) tienen
`P_24h = 0`. La mediana del tiempo de cierre es de 15.8 horas.

**Variables disponibles al registrar la solicitud.** Solo se usan columnas que existen en el instante de la
captura: `hour` y `weekday` (derivadas de `created_date`), `complaint_type`, `borough`,
`open_data_channel_type` y `location_type`.
No se usan `closed_date` ni `Diff` (son el resultado que queremos predecir), ni `unique_key` (es un
identificador consecutivo que codifica el tiempo). Tampoco se descargan columnas que se llenan después del
registro (estatus, resolución, fechas de actualización). `load_xy` lanza un error si una variable prohibida
(`FORBIDDEN_FEATURES`) llegara a las predictoras.

## 2. Dependencias y reproducción

Requiere Python ≥ 3.10 y [uv](https://docs.astral.sh/uv/).

```bash
git clone <URL-del-repositorio>
cd <carpeta-del-repositorio>
uv sync                          # instala las dependencias de pyproject.toml

uv run python explore.py         # (opcional) perfil de los datos y vista previa de los cortes
uv run python train.py           # EXPERIMENTO COMPLETO  ← comando para reproducir
uv run pytest                    # (opcional) pruebas del target y de la validación temporal
```

Sin `uv`: `pip install numpy pandas scikit-learn requests matplotlib tabulate` y `python train.py`.

**Cómo se obtienen los datos.** No se suben al repositorio. La primera vez que se corre `explore.py` o
`train.py` se descargan de la API (unos segundos) y se guardan en `data/` como caché; las siguientes
ejecuciones usan esa caché. Opcionalmente se puede definir la variable de entorno `SOCRATA_APP_TOKEN`
para evitar límites de la API. La semilla es `SEED = 42`.

`train.py` deja en `reports/`: `tablas.md` (todas las tablas de este informe), `cortes.csv`,
`metricas_por_corte.csv`, `configuraciones_probadas.csv`, `resultado_final.json` y `matriz_confusion.png`.
Para correr solo algunos modelos: `uv run python train.py --models dummy baseline_tipo logreg rf`.

## 3. Validación temporal

```
|----------------------- desarrollo ------------------------|24 h|--- prueba final ---|
corte 1: [ entrenamiento ]24h[ validación 1 ]
corte 2: [      entrenamiento      ]24h[ validación 2 ]
corte 3: [            entrenamiento            ]24h[ validación 3 ]
```

- **Bloque de prueba final:** los últimos `TEST_DAYS = 7` días del periodo, que incluyen un fin de semana
  completo. Se usa **una sola vez**, al final, con el modelo ya elegido.
- **Tres cortes de validación** (`N_SPLITS = 3`) de `VAL_DAYS = 5` días cada uno, justo antes de la prueba.
  Es una validación _walk-forward_ con ventana **expansiva**: cada corte entrena con todo el pasado
  disponible y valida en los días siguientes. (Con `TRAIN_WINDOW_DAYS = n` pasa a ventana deslizante.)
  Se eligió expansiva porque el periodo es corto y recortar el pasado dejaría muy pocos datos al primer corte.
- **Cortes por fecha, no por número de filas.** El volumen de solicitudes cambia entre semana y fin de
  semana; cortar por días calendario hace que cada ventana sea interpretable. Es la misma idea que
  `TimeSeriesSplit(gap=...)` de scikit-learn, con fechas legibles. Los cortes se pasan tal cual a
  `GridSearchCV(cv=...)`, así que **todos los modelos y todas las configuraciones usan exactamente los mismos cortes**.

**Cómo verificamos que las etiquetas de entrenamiento ya se conocían.** `P_24h` solo se conoce cuando han
pasado 24 h desde la creación. Para un corte con fecha `T` (inicio de la validación), solo entrenan
solicitudes con `created_date ≤ T − 24 h`: todas tuvieron tiempo de cumplir sus 24 h, así que sabemos con
certeza si se cerraron antes (`P_24h = 1`) o no (`P_24h = 0`). Si entrenáramos con solicitudes creadas entre
`T − 24 h` y `T`, solo conoceríamos la etiqueta de las que ya se cerraron —las rápidas— y el entrenamiento
quedaría sesgado. El mismo hueco de 24 h separa el desarrollo de la prueba final.
`verify_split` (en `src/temporal_split.py`) comprueba esto en cada ejecución e imprime, por corte, la última
solicitud de entrenamiento + 24 h frente a la fecha del corte; `tests/test_temporal_split.py` además verifica que
detecta una fuga si se introduce a propósito.
El preprocesamiento (imputación, escalado, one-hot) va **dentro del `Pipeline`**, por lo que en cada corte
se ajusta únicamente con las filas de entrenamiento de ese corte.

### Tabla de cortes

Las fechas de `entrena_hasta` y `evalua_hasta` están excluidas. `pct_pos` es el porcentaje de solicitudes con
`P_24h = 1`.

| corte          | entrena_desde | entrena_hasta | evalua_desde | evalua_hasta | n_entrena | n_evalua | pct_pos_entrena | pct_pos_evalua |
|:---------------|:--------------|:--------------|:-------------|:-------------|----------:|---------:|----------------:|---------------:|
| Corte 1        | 2025-01-01    | 2025-01-08    | 2025-01-09   | 2025-01-14   |      8794 |     6386 |            61.9 |           64.3 |
| Corte 2        | 2025-01-01    | 2025-01-13    | 2025-01-14   | 2025-01-19   |     15201 |     4658 |            61.6 |           53.2 |
| Corte 3        | 2025-01-01    | 2025-01-18    | 2025-01-19   | 2025-01-24   |     20371 |     5441 |            59.9 |           42.8 |
| Final (prueba) | 2025-01-01    | 2025-01-24    | 2025-01-25   | 2025-02-01   |     26573 |     6141 |            56.4 |           57.1 |

La verificación anti-fuga pasó en los tres cortes y en la prueba final. Las 1,194 solicitudes del 24 de enero
caen en el hueco de 24 h antes de la prueba y no se usan ni para entrenar ni para evaluar.

## 4. Modelos, hiperparámetros y justificación

Todos los modelos son un `Pipeline` (preprocesador + modelo). Además de los modelos se incluyen dos
**referencias** que no compiten por ser elegidas: sirven para saber cuánto aporta cada modelo.

| Modelo | Ventaja esperada con estos datos | Limitación que podría afectarlo | Hiperparámetros probados |
|---|---|---|---|
| Referencia: clase mayoritaria | Piso mínimo: qué se logra sin usar ninguna variable | AUC = 0.5 por construcción | — |
| Referencia: tasa por tipo de queja | Regla simple y explicable; muchos tipos de queja siguen el mismo proceso de atención | Ignora hora, día, borough y canal; no combina variables | `min_count` ∈ {5, 30} |
| Regresión logística | Rápida y estable con muchas columnas one-hot; coeficientes interpretables; la regularización limita el sobreajuste | Solo relaciones lineales; no captura interacciones (tipo × hora) ni la ciclicidad de la hora | `C` ∈ {0.01, 0.1, 1, 10} × `class_weight` ∈ {None, balanced} |
| Bosque aleatorio | Captura interacciones y no linealidades sin escalado | Árboles muy fragmentados por el one-hot; puede sobreajustar al periodo de entrenamiento; más lento | `max_depth` ∈ {8, 16, None} × `min_samples_leaf` ∈ {1, 5, 20}; 200 árboles |
| k vecinos | No supone una forma para la frontera | Con muchas columnas one-hot las distancias pierden sentido; lento al predecir | `n_neighbors` ∈ {15, 51, 101} × `weights` ∈ {uniform, distance} |
| SVM (RBF) | Frontera flexible; buen desempeño con dimensión alta y tamaño medio | Costo cuadrático en filas; sensible a `C`; AUC con `decision_function` | `C` ∈ {0.5, 2, 8} |

**Preprocesamiento (cambios respecto a clase).** Imputación por mediana en la variable numérica (`KNNImputer`
no tiene sentido con una sola columna numérica y sin faltantes), imputación constante `sin_dato` en las
categóricas, `StandardScaler` en `hour` y `OneHotEncoder(handle_unknown="ignore")`: en el futuro aparecen
tipos de queja no vistos en el entrenamiento y no debe fallar.
No hicimos más cambios: la hora se dejó como número escalado y no se codificó de forma cíclica.

## 5. Métrica principal

**Métrica principal: ROC AUC promedio entre los tres cortes.** La elegimos antes de comparar los modelos.

- Mide qué tan bien el modelo **ordena** las solicitudes (las rápidas antes que las lentas) sin depender de un umbral.
- Se puede comparar entre cortes aunque cambie la proporción de cierres rápidos de una ventana a otra. La exactitud
  y el F1 sí cambian con esa proporción.
- También reportamos exactitud, precisión, _recall_ y F1 (umbral 0.5) por corte, porque la matriz de confusión
  final sí depende de un umbral.
- Para elegir usamos la **media entre cortes**; si dos modelos empatan, gana el que varía menos entre cortes.

Revisamos el balance de `P_24h` y las clases no están muy desbalanceadas: entre 43 % y 64 % de solicitudes con
`P_24h = 1` según el corte (57 % en la prueba final). Por eso dejamos `roc_auc` como métrica principal y no la
cambiamos a F1.

## 6. Resultados

Todas las tablas salen de `reports/tablas.md`, que se genera al correr `train.py`.

### Métrica principal por corte (mejor configuración de cada modelo)

| modelo                             |   Corte 1 |   Corte 2 |   Corte 3 |   media |   desv |
|:-----------------------------------|----------:|----------:|----------:|--------:|-------:|
| Referencia: clase mayoritaria      |     0.500 |     0.500 |     0.500 |   0.500 |  0.000 |
| Referencia: tasa por tipo de queja |     0.958 |     0.931 |     0.907 |   0.932 |  0.021 |
| Regresión logística                |     0.958 |     0.926 |     0.907 |   0.930 |  0.021 |
| **Bosque aleatorio (elegido)**     |     0.961 |     0.932 |     0.913 | **0.936** |  0.020 |
| k vecinos más cercanos             |     0.920 |     0.922 |     0.905 |   0.916 |  0.008 |
| SVM (kernel RBF)                   |     0.945 |     0.922 |     0.900 |   0.922 |  0.018 |

### Mejor configuración por modelo

| modelo                             | mejor configuración                | segundos de búsqueda |
|:-----------------------------------|:-----------------------------------|---------------------:|
| Referencia: clase mayoritaria      | (sin hiperparámetros)              |                  7.8 |
| Referencia: tasa por tipo de queja | min_count=5                        |                  3.0 |
| Regresión logística                | C=10.0, class_weight=None          |                  6.1 |
| Bosque aleatorio                   | max_depth=None, min_samples_leaf=5 |                 43.2 |
| k vecinos más cercanos             | n_neighbors=51, weights=uniform    |                 20.8 |
| SVM (kernel RBF)                   | C=0.5                              |                186.9 |

La tabla con las 29 configuraciones probadas está en `reports/tablas.md` y en `reports/configuraciones_probadas.csv`.

### Todas las métricas por corte del modelo elegido (bosque aleatorio)

| corte   | accuracy | precision | recall |    f1 | roc_auc |
|:--------|---------:|----------:|-------:|------:|--------:|
| Corte 1 |    0.906 |     0.963 |  0.888 | 0.924 |   0.961 |
| Corte 2 |    0.859 |     0.940 |  0.785 | 0.856 |   0.932 |
| Corte 3 |    0.871 |     0.930 |  0.756 | 0.834 |   0.913 |

En los tres cortes el AUC va bajando (0.961, 0.932, 0.913). Esto pasa con todos los modelos, no solo con el bosque.
Coincide con que el porcentaje de cierres rápidos también cambia mucho entre ventanas (64 %, 53 % y 43 %), así que
los días que se evalúan en el corte 3 son más difíciles de predecir con lo aprendido antes.

### Resultado final en el bloque de prueba

El bosque aleatorio se reentrenó con todo el bloque de desarrollo (26,573 solicitudes) y se evaluó **una sola vez**
en la prueba (6,141 solicitudes, del 25 de enero al 1 de febrero de 2025). Las referencias se muestran solo para
comparar, no participaron en la elección.

| modelo                             | rol        | accuracy | precision | recall |    f1 | roc_auc |
|:-----------------------------------|:-----------|---------:|----------:|-------:|------:|--------:|
| Bosque aleatorio                   | ELEGIDO    |    0.861 |     0.943 |  0.805 | 0.868 |   0.932 |
| Referencia: clase mayoritaria      | referencia |    0.571 |     0.571 |  1.000 | 0.727 |   0.500 |
| Referencia: tasa por tipo de queja | referencia |    0.860 |     0.926 |  0.820 | 0.870 |   0.934 |

### Matriz de confusión

![Matriz de confusión](reports/matriz_confusion.png)

|                 | Predicho ≥ 24 h (0) | Predicho < 24 h (1) |
|:----------------|--------------------:|--------------------:|
| Real ≥ 24 h (0) |                2463 |                 170 |
| Real < 24 h (1) |                 685 |                2823 |

La clase positiva es que la solicitud **se cierra en menos de 24 h** (`P_24h = 1`).

- **Falsos positivos (170):** el modelo dijo que se cerraba rápido, pero tardó 24 h o más.
- **Falsos negativos (685):** el modelo dijo que iba a tardar, pero se resolvió en menos de 24 h.

Para nosotros el error más costoso es el **falso positivo**, porque al ciudadano se le estaría diciendo que su
problema se resuelve rápido y no pasa, y la dependencia pensaría que tiene menos trabajo pendiente del que de verdad
tiene. El falso negativo es menos grave: solo se sobreestima el tiempo de espera. Por eso nos conviene más una
**precisión alta** que un recall alto, y el modelo sí va por ahí: precisión de 0.943 contra recall de 0.805.
Si se quisiera bajar todavía más los falsos positivos se podría subir el umbral de 0.5, aunque eso aumentaría los
falsos negativos.

### Conclusión

El modelo elegido fue el **bosque aleatorio** con `max_depth=None` y `min_samples_leaf=5`, porque tuvo el AUC
promedio más alto entre cortes (0.936 ± 0.020). En la prueba final sacó un AUC de 0.932, muy parecido al de los
cortes, así que el resultado es estable y no parece que se haya sobreajustado a los datos de desarrollo.

Lo que más nos llamó la atención es que **no supera claramente a la referencia por tipo de queja**. En los cortes le
gana por muy poco (0.936 contra 0.932) y en la prueba final la referencia incluso queda un poco arriba en AUC
(0.934 contra 0.932). Esto quiere decir que casi todo lo que se puede predecir viene del tipo de queja: cada tipo
lo atiende una dependencia con su propio proceso, y eso decide en gran parte si se cierra en un día o no. La hora,
el día de la semana, el borough y el canal aportan muy poco encima de eso.

Para mejorar la predicción creemos que haría falta información que hoy no tenemos al registrar la solicitud, por
ejemplo la agencia que la atiende, cuántas solicitudes tiene abiertas en ese momento, el texto de la descripción o
una ubicación más detallada. También ayudaría usar más meses de datos.

### Limitaciones

- La muestra es de un solo mes (enero de 2025), así que no captura la estacionalidad del año ni cambios de política de las agencias.
- Se descartan las solicitudes sin `closed_date` y los cierres de 150 s o menos, lo que puede sesgar hacia casos que sí se resuelven.
- En el periodo hay días festivos (Año Nuevo y el Día de Martin Luther King Jr.) que pueden cambiar los tiempos de cierre.
- Las variables disponibles al registrar la solicitud son pocas: no hay texto de la queja ni ubicación detallada.
- El bosque aleatorio casi empata con una regla simple por tipo de queja, así que en la práctica la regla simple podría ser suficiente y es más fácil de explicar.

## 7. Contribuciones

Número de commits de cada integrante según `git shortlog -sn` (o la pestaña _Insights → Contributors_ de GitHub).

| Integrante | Commits | Contribución principal |
|---|---|---|
| Abraham | 3 | Configuración, carga de datos y construcción del target `P_24h` (`config.py`, `io.py`, `target.py`); documentación de datos, target y reproducción (secciones 1 y 2) |
| Adrian | 3 | Diseño de la validación temporal: prueba final, cortes, hueco de 24 h y verificación anti-fuga (`temporal_split.py`); exploración de datos (`explore.py`); sección 3 |
| Cristo | 2 | Preprocesamiento, modelos, referencias y rejillas de hiperparámetros con su justificación (`preprocessor.py`, `models.py`); generación de las tablas del informe (`report.py`); sección 4 |
| Angel | 4 | Búsqueda de hiperparámetros por cortes, evaluación final y matriz de confusión (`evaluation.py`), flujo completo del experimento (`train.py`); métrica principal y análisis de resultados (secciones 5 y 6) |

## 8. Estructura del repositorio

```
train.py              punto de entrada del experimento
explore.py            perfil de los datos y vista previa de los cortes
src/
  config.py           parámetros: periodo, variables, ventanas de validación, métrica, semilla
  io.py               descarga con caché y armado de X, y (ordenados en el tiempo)
  target.py           construcción de P_24h, hour y weekday
  temporal_split.py   bloque de prueba, cortes con hueco de 24 h y verificación anti-fuga
  preprocessor.py     imputación, escalado y one-hot (se ajusta dentro del Pipeline)
  models.py           modelos, referencias y rejillas de hiperparámetros
  evaluation.py       búsqueda por cortes, evaluación final y matriz de confusión
  report.py           genera reports/tablas.md
tests/                pruebas del target (test_target), de la validación temporal (test_temporal_split) y de los modelos (test_models)
reports/              tablas y figuras generadas
```

## 9. Opcionales

_No implementados todavía._ Versionamiento de modelos con MLflow e interfaz con Streamlit o marimo.
