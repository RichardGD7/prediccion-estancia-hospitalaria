# Predicción de días de estancia para decidir admisiones hospitalarias

Proyecto final de la materia **Reconocimiento de Patrones**, Maestría en Ingeniería y Ciencia de Datos (CUCEI, Universidad de Guadalajara).

**Autor:** José Ricardo Gómez Durán · Diciembre 2026

**Aplicación:** https://proyecto-ml-2026-prediccion-estancia-hospitalaria.streamlit.app/

---

## ¿Qué hace este proyecto?

La aplicación tiene dos funciones:

1. **Predecir cuántos días se va a quedar un paciente** en el hospital, a partir de sus datos (hospitalizaciones previas, otras condiciones, laboratorios, signos vitales e instalación). También estima la probabilidad de que se quede 7 días o más y avisa cuando el paciente es muy distinto a los que vio el modelo.
2. **Proyectar la ocupación de una instalación para el día siguiente** y mostrarla como un semáforo, para decidir si se pueden aceptar ingresos programados o si conviene esperar.

| Semáforo | Ocupación proyectada | Qué significa |
|---|---|---|
| Verde | Menos del 95% de la capacidad | Se pueden aceptar ingresos |
| Amarillo | Entre 95% y 100% | Zona de duda, revisar |
| Rojo | Más de la capacidad | Conviene posponer ingresos |

## Datos

Se usó el dataset **Hospital Length of Stay** de Microsoft: 100,000 ingresos hospitalarios de 2012 en 5 instalaciones, con 28 columnas y sin datos faltantes.

- Repositorio original: https://github.com/microsoft/r-server-hospital-length-of-stay
- Kaggle: https://www.kaggle.com/datasets/aayushchou/hospital-length-of-stay-dataset-microsoft
- Descripción de las columnas: https://microsoft.github.io/r-server-hospital-length-of-stay/input_data.html

El código descarga el dataset directamente del repositorio de Microsoft, así que no hace falta subirlo.

## Cómo se trabajó

El proyecto se hizo en cinco entregas semanales:

| Entrega | Contenido | Resultado principal |
|---|---|---|
| I | Análisis exploratorio, preprocesamiento y línea base | La fecha de alta era una fuga de información y se quitó. La regresión lineal baja el error de 1.92 a 0.87 días |
| II | Separación por fecha y comparación de modelos | El random forest fue el mejor: error promedio de 0.404 días y R² de 0.921 |
| III | Selección de variables (RFECV y Boruta) y clasificador de estancias largas | Boruta dejó 17 de 28 variables con un error de 0.426 días |
| IV | Censo diario, capacidad por instalación y regla de decisión | Con la duración predicha, el error de la ocupación proyectada baja de 14.4% a 4.4% |
| V | Aviso de pacientes atípicos, semáforo y aplicación | En verde solo el 3.2% de los días terminó saturado; en rojo, el 70.4% |

Para no usar información del futuro, los modelos se entrenaron con pacientes dados de alta antes del 1 de septiembre de 2012 y se probaron con los que ingresaron de septiembre a diciembre.

**Modelos usados en la aplicación:**
- Random forest de regresión para los días de estancia (17 variables).
- Random forest de clasificación para las estancias de 7 días o más.
- Isolation Forest para detectar pacientes atípicos.

## Estructura del repositorio

```
├── app.py                  # Aplicación en Streamlit
├── estilos.css             # Colores y diseño de la aplicación
├── .streamlit/
│   └── config.toml         # Tema de Streamlit (colores y letra)
├── img/
│   ├── cucei.png           # Logo de CUCEI
│   └── udg.png             # Escudo de la Universidad de Guadalajara
├── requirements.txt        # Librerías que necesita la aplicación
├── modelos_app.joblib      # Modelos entrenados (se genera con el notebook de la Entrega V)
├── notebooks/
│   ├── Entrega_I.ipynb     # Análisis exploratorio, preprocesamiento y línea base
│   ├── Entrega_II.ipynb    # Comparación de modelos de regresión
│   ├── Entrega_III.ipynb   # Selección de variables, modelo final y clasificador
│   ├── Entrega_IV.ipynb    # Censo diario, capacidad y regla de decisión
│   └── Entrega_V.ipynb     # Isolation Forest, semáforo y archivos para la app
└── README.md
```

## Cómo correrlo

**Notebooks:** se pueden abrir y correr directo en Google Colab. Cada uno descarga el dataset por su cuenta.

**Aplicación en tu computadora:**

```bash
pip install -r requirements.txt
streamlit run app.py
```

En Streamlit Community Cloud se publicó con **Python 3.12**. Con versiones más nuevas, `scikit-learn==1.6.1` no viene compilado y la instalación tarda mucho.

La primera vez que se abre la pestaña de ocupación tarda unos segundos, porque descarga el dataset y calcula el censo diario.

**Nota sobre versiones:** `modelos_app.joblib` debe cargarse con la misma versión de `scikit-learn` con la que se entrenó. Por eso `requirements.txt` fija esa versión. Si vuelves a entrenar los modelos con el notebook de la Entrega V, usa el `requirements.txt` que genera ese mismo notebook.

## Limitaciones

- El dataset fue generado por Microsoft a partir de otros datos, así que no representa a un hospital real.
- Los laboratorios y signos vitales son promedios de toda la estancia, no los del día de ingreso. Sin ellos el error del modelo sube de 0.43 a 0.87 días.
- El dataset no trae número de camas: la capacidad de cada instalación se estimó con el percentil 90 de su censo histórico.
- Los ingresos nuevos varían mucho de un día a otro y no siguen ningún patrón, por eso la proyección de ocupación nunca será exacta.

La aplicación es un ejercicio académico de apoyo a decisiones operativas, no una herramienta clínica.
