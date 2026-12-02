<!-- Archivo generado por train.py. No lo edites a mano: vuelve a correr el experimento. -->

## Cortes temporales

Las fechas de `entrena_hasta` y `evalua_hasta` están excluidas. `pct_pos_*` es el porcentaje de solicitudes con P_24h = 1.

| corte          | entrena_desde    | entrena_hasta    | evalua_desde     | evalua_hasta     | n_entrena   | n_evalua   | pct_pos_entrena   | pct_pos_evalua   |
|:---------------|:-----------------|:-----------------|:-----------------|:-----------------|:------------|:-----------|:------------------|:-----------------|
| Corte 1        | 2025-01-01 00:00 | 2025-01-08 00:00 | 2025-01-09 00:00 | 2025-01-14 00:00 | 8794        | 6386       | 61.9              | 64.3             |
| Corte 2        | 2025-01-01 00:00 | 2025-01-13 00:00 | 2025-01-14 00:00 | 2025-01-19 00:00 | 15201       | 4658       | 61.6              | 53.2             |
| Corte 3        | 2025-01-01 00:00 | 2025-01-18 00:00 | 2025-01-19 00:00 | 2025-01-24 00:00 | 20371       | 5441       | 59.9              | 42.8             |
| Final (prueba) | 2025-01-01 00:00 | 2025-01-24 00:00 | 2025-01-25 00:00 | 2025-02-01 00:00 | 26573       | 6141       | 56.4              | 57.1             |

## Métrica principal (roc_auc) por corte — mejor configuración de cada modelo

★ = modelo elegido (mayor media entre cortes entre los modelos no-referencia).

| modelo                             |   Corte 1 |   Corte 2 |   Corte 3 |   media |   desv |
|:-----------------------------------|----------:|----------:|----------:|--------:|-------:|
| Referencia: clase mayoritaria      |     0.500 |     0.500 |     0.500 |   0.500 |  0.000 |
| Referencia: tasa por tipo de queja |     0.958 |     0.931 |     0.907 |   0.932 |  0.021 |
| Regresión logística                |     0.958 |     0.926 |     0.907 |   0.930 |  0.021 |
| Bosque aleatorio ★                 |     0.961 |     0.932 |     0.913 |   0.936 |  0.020 |
| k vecinos más cercanos             |     0.920 |     0.922 |     0.905 |   0.916 |  0.008 |
| SVM (kernel RBF)                   |     0.945 |     0.922 |     0.900 |   0.922 |  0.018 |

## Mejor configuración por modelo

| modelo                             | mejor_configuracion                |   segundos_busqueda |
|:-----------------------------------|:-----------------------------------|--------------------:|
| Referencia: clase mayoritaria      | (sin hiperparámetros)              |               7.754 |
| Referencia: tasa por tipo de queja | min_count=5                        |               2.970 |
| Regresión logística                | C=10.0, class_weight=None          |               6.093 |
| Bosque aleatorio                   | max_depth=None, min_samples_leaf=5 |              43.178 |
| k vecinos más cercanos             | n_neighbors=51, weights=uniform    |              20.806 |
| SVM (kernel RBF)                   | C=0.5                              |             186.910 |

## Todas las métricas por corte — Bosque aleatorio

| corte   |   accuracy |   precision |   recall |    f1 |   roc_auc |
|:--------|-----------:|------------:|---------:|------:|----------:|
| Corte 1 |      0.906 |       0.963 |    0.888 | 0.924 |     0.961 |
| Corte 2 |      0.859 |       0.940 |    0.785 | 0.856 |     0.932 |
| Corte 3 |      0.871 |       0.930 |    0.756 | 0.834 |     0.913 |

## Todas las configuraciones probadas

| modelo                             | configuracion                       |   Corte 1 |   Corte 2 |   Corte 3 |   media_roc_auc |   desv_roc_auc |   seg_por_ajuste |
|:-----------------------------------|:------------------------------------|----------:|----------:|----------:|----------------:|---------------:|-----------------:|
| Referencia: clase mayoritaria      | (sin hiperparámetros)               |     0.500 |     0.500 |     0.500 |           0.500 |          0.000 |            2.163 |
| Referencia: tasa por tipo de queja | min_count=5                         |     0.958 |     0.931 |     0.907 |           0.932 |          0.021 |            0.024 |
| Referencia: tasa por tipo de queja | min_count=30                        |     0.948 |     0.921 |     0.900 |           0.923 |          0.020 |            0.021 |
| Regresión logística                | C=0.01, class_weight=None           |     0.954 |     0.905 |     0.891 |           0.917 |          0.027 |            0.269 |
| Regresión logística                | C=0.01, class_weight=balanced       |     0.953 |     0.901 |     0.887 |           0.914 |          0.028 |            0.340 |
| Regresión logística                | C=0.1, class_weight=None            |     0.960 |     0.920 |     0.902 |           0.927 |          0.024 |            0.538 |
| Regresión logística                | C=0.1, class_weight=balanced        |     0.958 |     0.915 |     0.898 |           0.924 |          0.025 |            0.582 |
| Regresión logística                | C=1.0, class_weight=None            |     0.960 |     0.925 |     0.906 |           0.930 |          0.022 |            0.787 |
| Regresión logística                | C=1.0, class_weight=balanced        |     0.960 |     0.921 |     0.902 |           0.928 |          0.024 |            0.790 |
| Regresión logística                | C=10.0, class_weight=None           |     0.958 |     0.926 |     0.907 |           0.930 |          0.021 |            1.317 |
| Regresión logística                | C=10.0, class_weight=balanced       |     0.957 |     0.923 |     0.904 |           0.928 |          0.022 |            1.196 |
| Bosque aleatorio                   | max_depth=8, min_samples_leaf=1     |     0.959 |     0.915 |     0.895 |           0.923 |          0.027 |            5.088 |
| Bosque aleatorio                   | max_depth=8, min_samples_leaf=5     |     0.957 |     0.915 |     0.894 |           0.922 |          0.026 |            4.534 |
| Bosque aleatorio                   | max_depth=8, min_samples_leaf=20    |     0.956 |     0.914 |     0.892 |           0.921 |          0.027 |            4.018 |
| Bosque aleatorio                   | max_depth=16, min_samples_leaf=1    |     0.941 |     0.927 |     0.907 |           0.925 |          0.014 |            5.979 |
| Bosque aleatorio                   | max_depth=16, min_samples_leaf=5    |     0.962 |     0.926 |     0.908 |           0.932 |          0.022 |            5.236 |
| Bosque aleatorio                   | max_depth=16, min_samples_leaf=20   |     0.958 |     0.921 |     0.901 |           0.927 |          0.024 |            4.600 |
| Bosque aleatorio                   | max_depth=None, min_samples_leaf=1  |     0.916 |     0.921 |     0.897 |           0.911 |          0.010 |            7.758 |
| Bosque aleatorio                   | max_depth=None, min_samples_leaf=5  |     0.961 |     0.932 |     0.913 |           0.936 |          0.020 |            5.938 |
| Bosque aleatorio                   | max_depth=None, min_samples_leaf=20 |     0.958 |     0.923 |     0.904 |           0.928 |          0.022 |            4.658 |
| k vecinos más cercanos             | n_neighbors=15, weights=uniform     |     0.917 |     0.922 |     0.903 |           0.914 |          0.008 |            0.135 |
| k vecinos más cercanos             | n_neighbors=15, weights=distance    |     0.884 |     0.898 |     0.871 |           0.884 |          0.011 |            0.178 |
| k vecinos más cercanos             | n_neighbors=51, weights=uniform     |     0.920 |     0.922 |     0.905 |           0.916 |          0.008 |            0.149 |
| k vecinos más cercanos             | n_neighbors=51, weights=distance    |     0.881 |     0.894 |     0.868 |           0.881 |          0.010 |            0.141 |
| k vecinos más cercanos             | n_neighbors=101, weights=uniform    |     0.927 |     0.918 |     0.900 |           0.915 |          0.011 |            0.167 |
| k vecinos más cercanos             | n_neighbors=101, weights=distance   |     0.877 |     0.890 |     0.864 |           0.877 |          0.011 |            0.165 |
| SVM (kernel RBF)                   | C=0.5                               |     0.945 |     0.922 |     0.900 |           0.922 |          0.018 |           42.109 |
| SVM (kernel RBF)                   | C=2.0                               |     0.936 |     0.925 |     0.899 |           0.920 |          0.015 |           40.319 |
| SVM (kernel RBF)                   | C=8.0                               |     0.919 |     0.920 |     0.896 |           0.912 |          0.011 |           38.570 |

## Resultado en el bloque final (prueba)

El modelo elegido se reentrenó con todo el bloque de desarrollo (26,573 solicitudes) y se evaluó una sola vez en la prueba (6,141 solicitudes). Las filas de referencia son solo contexto: no participaron en la selección.

| modelo                             | rol        |   accuracy |   precision |   recall |    f1 |   roc_auc |
|:-----------------------------------|:-----------|-----------:|------------:|---------:|------:|----------:|
| Bosque aleatorio                   | ELEGIDO    |      0.861 |       0.943 |    0.805 | 0.868 |     0.932 |
| Referencia: clase mayoritaria      | referencia |      0.571 |       0.571 |    1.000 | 0.727 |     0.500 |
| Referencia: tasa por tipo de queja | referencia |      0.860 |       0.926 |    0.820 | 0.870 |     0.934 |

## Matriz de confusión (modelo elegido, bloque final)

![Matriz de confusión](reports/matriz_confusion.png)

|                 |   Predicho ≥ 24 h (0) |   Predicho < 24 h (1) |
|:----------------|----------------------:|----------------------:|
| Real ≥ 24 h (0) |                  2463 |                   170 |
| Real < 24 h (1) |                   685 |                  2823 |

### Qué significa cada error

Clase positiva = la solicitud **se cierra en menos de 24 h** (P_24h = 1).

- **Verdaderos positivos (TP = 2823)**: se predijo cierre rápido y fue rápido.
- **Verdaderos negativos (TN = 2463)**: se predijo cierre lento (≥ 24 h) y fue lento.
- **Falsos positivos (FP = 170)**: se predijo cierre rápido, pero tardó 24 h o más. Es el error más costoso para el ciudadano: se le puede prometer o hacer esperar una resolución rápida que no llega, y la dependencia subestima su carga de trabajo.
- **Falsos negativos (FN = 685)**: se predijo cierre lento, pero se resolvió en menos de 24 h. Es un error más benigno: se sobreestima el tiempo de espera o se reserva capacidad que no hizo falta.
