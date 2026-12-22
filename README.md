# Perfiles físicos de publicaciones inmobiliarias

Este proyecto académico estudia si es posible identificar perfiles interpretables de publicaciones de propiedades a partir de sus características físicas y, después, describir sus precios publicados, ubicaciones y condiciones de accesibilidad registradas. Compara K-means, DBSCAN y mezclas gaussianas (GMM); no busca predecir precios ni demostrar relaciones causales o una segmentación natural única.

La unidad de análisis es una **publicación**, no necesariamente una propiedad, transacción o persona única. Tras la limpieza se conservan 48.487 de las 50.000 publicaciones originales. Los datos se proporcionan como archivos locales; su origen externo y licencia no fueron verificados.

## Inicio rápido

1. Conservar juntos los notebooks, `data_sets/` y `scripts/`, y abrir `Parcial 3` como carpeta de trabajo. Los notebooks usan rutas relativas a esa raíz.
2. Seleccionar en el editor de notebooks un kernel Python con MLflow y las dependencias numéricas y gráficas indicadas abajo. Los archivos y paquetes no se descargan automáticamente.
3. Reiniciar el kernel y ejecutar todas las celdas de cada notebook, en orden **01 → 02 → 03**. No es necesario borrar las salidas guardadas para revisar o ejecutar el proyecto.
4. Consultar las tablas y gráficos en los notebooks y, opcionalmente, abrir la interfaz local de MLflow para explorar las ejecuciones.

| Etapa | Entrada y resultado principal |
| --- | --- |
| [01_limpieza_eda.ipynb](01_limpieza_eda.ipynb) | Lee los CSV de `data_sets/`, limpia y explora los datos; genera `data_sets_transformados/pipeline_fisico/secondary_market_limpio_eda.csv`. |
| [02_objetivos_preparacion.ipynb](02_objetivos_preparacion.ipynb) | Define objetivos y roles de variables, estandariza las variables físicas y genera `data_sets_transformados/pipeline_fisico/secondary_market_preparado.csv`. |
| [03_clustering_final.ipynb](03_clustering_final.ipynb) | Lee el CSV preparado, ajusta y compara métodos, muestra métricas, perfiles y gráficos, y registra el modelo seleccionado en MLflow. |

La interpretación ejecutiva se presenta en [CONCLUSIONES.md](CONCLUSIONES.md); las preguntas y el desarrollo anterior se conservan en la [versión técnica original](CONCLUSIONES_TECNICAS.md). Los notebooks históricos de `docs/` no son necesarios para ejecutar el flujo actual.

## Entorno y datos

El entorno inspeccionado en esta máquina contiene MLflow 3.17.0, scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.6, SciPy 1.18.1, Matplotlib 3.11.2 e ipykernel 7.4.0. Estas versiones describen ese entorno, no garantizan las de otra máquina. También se necesita una interfaz de notebooks y un kernel seleccionado con esos paquetes disponibles.

En la máquina original existe el ejecutable `..\Parcial\.venv\Scripts\python.exe`, relativo a la raíz de este proyecto. Ese entorno está **fuera** de `Parcial 3` y no debe suponerse incluido en una entrega.

Para preparar otro entorno en Windows con PowerShell, desde la raíz del proyecto y con Python instalado, se puede crear un entorno local e instalar las dependencias:

```powershell
python -m venv .venv
$Python = ".\.venv\Scripts\python.exe"
& $Python -m pip install numpy pandas scipy matplotlib scikit-learn mlflow ipykernel
```

Seleccionar ese entorno como kernel en una interfaz de notebooks disponible, por ejemplo desde el selector de kernel del editor. Para reproducir el entorno inspeccionado, comprobar la compatibilidad y las versiones anteriores antes de instalar; el comando no fija versiones.

La etapa 01 requiere los cinco archivos `secondary_market.csv`, `district_prices_monthly.csv`, `metro_stations.csv`, `new_builds.csv` y `rentals.csv` dentro de `data_sets/`. Las etapas siguientes requieren los CSV generados por las anteriores. Una ejecución vuelve a escribir los CSV del flujo y agrega registros de MLflow; conservar copias de cualquier resultado propio que deba mantenerse antes de reejecutar.

## Variables y resultados

Los grupos se forman con `total_area`, `rooms`, `antiguedad` y `floor_ratio` (piso relativo), centradas y divididas por su desviación estándar poblacional (`ddof=0`). El precio en RUB, la ubicación y los minutos al metro por modo registrado (`walk` o `transport`) se analizan **después** del agrupamiento; no son entradas del modelo ni rutas verificadas.

Para presentar perfiles se eligió K-means con **K=3 y semilla 99**, por la interpretación conjunta de superficie y antigüedad. K=2 obtuvo una silhouette mayor (0,3059 frente a 0,2619), pero caracteriza menos la antigüedad. La elección no prueba que K=3 sea el mejor valor global.

| Grupo | Publicaciones | Superficie mediana (m²) | Habitaciones medianas | Antigüedad mediana (años) |
| --- | ---: | ---: | ---: | ---: |
| 0 — Menor superficie y mayor antigüedad | 17.013 | 59,5 | 2 | 56 |
| 1 — Menor superficie y menor antigüedad | 17.778 | 59,3 | 2 | 15 |
| 2 — Mayor superficie y más habitaciones | 13.696 | 86 | 3 | 34 |

Son medianas descriptivas, no límites rígidos. El piso relativo también forma parte del agrupamiento. Para el representante seleccionado, la inercia es 105.249,47; la silhouette, 0,2619; Calinski-Harabasz, 20.429,90; y Davies-Bouldin, 1,3460. La silhouette se calculó sobre 2.000 observaciones y no es una medida de exactitud.

## Registro y consulta con MLflow

Los tres notebooks registran automáticamente en la base SQLite local `mlflow_clustering.db` y en `mlartifacts/`. Si no existen, se crean al ejecutar el flujo. **No hace falta iniciar la interfaz para registrar**, ni ejecutar `scripts/import_mlflow_history.py`: este último es una utilidad retrospectiva, no un paso normal del flujo actual.

Una ejecución completa con los datos actuales agrega 55 registros: tres etapas y 52 estados de configuraciones. De estos últimos, 51 corresponden a ajustes completados y uno a una configuración DBSCAN bloqueada por una protección de recursos; ese bloqueo esperado no es un ajuste ni un error del modelo. Los registros históricos, si se entregan, se conservan separados de las nuevas ejecuciones; sus cantidades no son una condición para ejecutar el proyecto.

Para abrir la interfaz local, desde la raíz de `Parcial 3`, seleccionar en `$Python` el mismo entorno que contiene MLflow. Por ejemplo, para el entorno local creado arriba:

```powershell
$Python = ".\.venv\Scripts\python.exe"
& $Python -m mlflow server --backend-store-uri sqlite:///mlflow_clustering.db --default-artifact-root ./mlartifacts --no-serve-artifacts --host 127.0.0.1 --port 5000
```

Si se utiliza el entorno existente de la máquina original, reemplazar la primera línea por `$Python = "..\Parcial\.venv\Scripts\python.exe"`. Abrir <http://127.0.0.1:5000>. Si la interfaz ya está activa en ese puerto, reutilizarla en lugar de iniciar otra. Para detener una interfaz iniciada en esa terminal, usar `Ctrl+C`.

En el experimento `current-physical-pipeline`, buscar `03 | FINAL | KMeans | K=3 | seed=99`: el registro padre resume la selección y sus métricas; el registro hijo marcado `FINAL` contiene el modelo ajustado y sus artefactos. Las otras configuraciones son evidencia comparativa, no respuestas finales independientes. Para detalles, consultar [docs/registro_mlflow.md](docs/registro_mlflow.md).

### Entrada del modelo guardado

El modelo guardado **no es un pipeline que reciba datos crudos**. Recibe estas cuatro columnas estandarizadas, exactamente en este orden:

1. `total_area_z`
2. `rooms_z`
3. `antiguedad_z`
4. `floor_ratio_z`

La etapa 02 realiza la preparación para el flujo normal. Para reutilizar el modelo con datos crudos, aplicar primero las medias y desviaciones poblacionales y el orden registrados en `preprocessing.json`, dentro de los artefactos del hijo seleccionado. El precio, la ubicación y el acceso al metro no son entradas. En la verificación documentada se recargó el modelo y se reprodujeron las 48.487 asignaciones.

## Archivos principales

```text
Parcial 3/
├── 01_limpieza_eda.ipynb
├── 02_objetivos_preparacion.ipynb
├── 03_clustering_final.ipynb
├── CONCLUSIONES.md
├── data_sets/                         # CSV de entrada
├── data_sets_transformados/pipeline_fisico/  # CSV del flujo
├── scripts/mlflow_tracking.py         # seguimiento compartido
├── docs/registro_mlflow.md            # guía detallada de MLflow
├── mlflow_clustering.db               # historial local, si existe
└── mlartifacts/                       # artefactos locales, si existen
```

## Problemas frecuentes

- **Falta MLflow u otro paquete:** comprobar que el kernel seleccionado corresponde al entorno donde está instalado, no solo al Python de la terminal.
- **No se encuentra un CSV o el helper:** ejecutar desde la raíz `Parcial 3`, comprobar que `data_sets/` y `scripts/` acompañan la entrega y seguir el orden 01 → 02 → 03.
- **DBSCAN aparece bloqueado:** revisar el estado de la protección de recursos; la configuración bloqueada no se ajustó y no invalida por sí sola las demás.
- **No aparece el historial anterior:** la base histórica no es necesaria para ejecutar el flujo; una nueva ejecución crea sus propios registros locales.
- **Los resultados del modelo reutilizado no coinciden:** comprobar el orden de las columnas y aplicar la estandarización registrada, no pasar variables crudas directamente.
