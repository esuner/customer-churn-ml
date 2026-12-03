# customer-churn-ml

Sistema de predicción de abandono de clientes (customer churn) para una empresa de
telecomunicaciones. Proyecto Integrador — Laboratorio de Minería de Datos, ISTEA,
segundo cuatrimestre 2026.

El proyecto evoluciona en tres entregas desde un modelo experimental hasta un
servicio de Machine Learning desplegado y monitoreado, según la consigna del curso.

**Equipo:** Ezequiel Suner y Thomas Palacio.

## Resumen

Un modelo de regresión logística estima la probabilidad de que un cliente abandone el servicio y
la expone como API REST. El proyecto cubre el ciclo completo: datos versionados con DVC,
experimentos y modelo registrados en MLflow, servicio con FastAPI, contenedor con Docker,
integración continua con GitHub Actions, imagen publicada en GHCR, despliegue en un servidor
Linux, logs con `request_id` y análisis de data drift con Evidently.

```
datos ──────▶ DVC + DagsHub ─┐
código ─────▶ GitHub ────────┼─▶ MLflow + Model Registry ─▶ models/ ─▶ imagen Docker
                             │                                             │
                  GitHub Actions: pytest ─▶ docker build ─▶ prueba de humo ─▶ GHCR
                                                                             │
                              servidor Linux (Docker Compose) ◀─ docker pull ┘
                                       │
                                   POST /predict  ·  logs JSON con request_id  ·  /health
                                       │
                              data drift con Evidently (histórico vs producción)
```

### Enlaces y entregables

| Qué | Dónde |
|---|---|
| Repositorio | https://github.com/esuner/customer-churn-ml |
| Versión final | release y tag `v1.0.0` |
| Imagen Docker | `ghcr.io/esuner/customer-churn-ml:1.0.0` (pública) |
| Datos, experimentos y modelo registrado | https://dagshub.com/esuner/customer-churn-ml |
| Reporte de drift | [`monitoring/reports/drift_report.html`](monitoring/reports/drift_report.html) (descargarlo y abrirlo en el navegador) |
| Entregas anteriores | tags `entrega-1` y `entrega-2` |
| Video técnico | se entrega junto con este repositorio |

### Índice

1. [Problema de negocio](#problema-de-negocio) · [Dataset](#dataset) · [Estructura](#estructura-del-repositorio)
2. [Instalación](#instalación) · [Reproducir el entrenamiento](#reproducir-el-entrenamiento)
3. [Experimentos y selección del modelo](#experimentos-y-selección-del-modelo) · [Trazabilidad](#trazabilidad)
4. [Servicio de inferencia](#servicio-de-inferencia) (API, niveles de riesgo, Docker y tests)
5. [CI/CD y versionado de imágenes](#cicd-y-versionado-de-imágenes)
6. [Despliegue y operación en un host Linux (runbook)](#despliegue-y-operación-en-un-host-linux-runbook)
7. [Monitoreo del modelo: data drift](#monitoreo-del-modelo-data-drift)
8. [Estado del proyecto y Definition of Done](#estado-del-proyecto)

## Problema de negocio

Estimar la probabilidad de abandono (`Churn`: Yes/No) de un cliente a partir de sus
características contractuales y de uso del servicio, y devolver un nivel de riesgo
(`LOW` / `MEDIUM` / `HIGH`) utilizable por otros sistemas (CRM, campañas de retención).

## Dataset

Provisto por la cátedra (sintético, sin datos personales reales). Ver
[`data/README_DATOS.md`](data/README_DATOS.md) y
[`data/metadata/data_dictionary.csv`](data/metadata/data_dictionary.csv) para el
detalle de campos.

- `data/raw/customer_churn_historical.csv` — 7.043 clientes históricos con target. Usado
  para EDA, entrenamiento y evaluación.
- `data/production/customer_churn_current.csv` — 2.500 clientes sin target, reservado
  para el análisis de data drift de la entrega final.
- `data/scoring/scoring_batch.csv` — 100 clientes sin target, para pruebas del servicio
  de inferencia.

Reglas: `customerID` no se usa como predictor; `TotalCharges` tiene faltantes
intencionales a imputar en el pipeline; la partición train/test la define el equipo.

## Estructura del repositorio

```
customer-churn-ml/
├── app/              # API FastAPI (/health, /predict)
├── data/             # Dataset (DVC, no directamente en Git) + ejemplos de payload en data/examples
├── models/           # Modelo exportado del Registry (churn-classifier/), versionado en Git (~5 KB)
├── notebooks/        # Exploración (EDA); no es el flujo productivo
├── scripts/          # Entry points: export_model.py, register_model.py, ...
├── src/
│   ├── data/         # Carga y partición de datos
│   ├── features/     # Preprocessing (Pipeline / ColumnTransformer)
│   ├── training/     # Entrenamiento de modelos + registro en MLflow
│   ├── evaluation/   # Métricas y comparación de modelos
│   └── inference/    # Predictor, niveles de riesgo y contratos Pydantic
├── tests/            # pytest (API, predictor y niveles de riesgo)
├── Dockerfile, compose.yaml, .dockerignore
└── requirements.txt (desarrollo) · requirements-api.txt (imagen Docker)
```

## Instalación

```bash
git clone https://github.com/esuner/customer-churn-ml.git
cd customer-churn-ml
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt
```

### Recuperar los datos (DVC)

Los CSV no están en este repo — se versionan con DVC y viven en DagsHub
(`https://dagshub.com/esuner/customer-churn-ml`). Para traerlos:

1. Pedí que te agreguen como colaborador en el repo de DagsHub (pestaña
   **Collaboration**).
2. Generá tu propio token: en DagsHub, ícono de tu perfil → **My Settings** →
   **Tokens** → **Generate New Token**.
3. El remote ya viene configurado en el repo (`.dvc/config`); solo faltan tus
   credenciales. Con el `.venv` activado, corré:
   ```bash
   dvc remote modify origin --local auth basic
   dvc remote modify origin --local user <tu usuario de DagsHub>
   dvc remote modify origin --local password <tu token>
   ```
   Se guardan en `.dvc/config.local`, que está gitignoreado — nunca se
   comparte ni se sube. El mismo token sirve para MLflow (ver abajo).
4. Traé los datos reales:
   ```bash
   dvc pull
   ```


## Reproducir el entrenamiento

Con el entorno instalado y los datos recuperados (secciones anteriores):

1. **Credenciales de MLflow.** Creá un archivo `.env` en la raíz del proyecto
   (está en `.gitignore`, nunca se sube) con tu usuario y token de DagsHub:
   ```
   MLFLOW_TRACKING_URI=https://dagshub.com/esuner/customer-churn-ml.mlflow
   MLFLOW_TRACKING_USERNAME=<tu usuario de DagsHub>
   MLFLOW_TRACKING_PASSWORD=<tu token de DagsHub>
   ```
2. **Entrenar y comparar los 7 modelos** (tarda ~20 minutos: cada run hace
   validación cruzada y sube el modelo a DagsHub):
   ```bash
   python -m src.training.train
   ```
   Cada run queda en el experimento `churn-model-comparison` de MLflow, con
   parámetros, métricas, modelo y tags de trazabilidad (`git_commit`,
   `git_dirty`, `data_version`).
3. **Registrar el modelo candidato** en el Model Registry (correr una sola
   vez; repetirlo crea una versión nueva):
   ```bash
   python scripts/register_model.py
   ```

Semillas: `RANDOM_STATE = 42` en la partición, en los modelos y en la
validación cruzada, así que los resultados son reproducibles.

## Experimentos y selección del modelo

Se compararon 7 configuraciones sobre el mismo pipeline de preprocessing
(46 features tras imputar, escalar y aplicar one-hot). La selección se hizo con
**validación cruzada de 5 folds sobre train** (`cv_*`); el conjunto de test se
usó solo para reportar. Ordenados por `cv_f1`:

| Run | cv_f1 | cv_recall | cv_roc_auc | test_recall | test_precision | Falsos negativos (de 372) |
|---|---|---|---|---|---|---|
| **`logreg_C1_balanced`** | **0.610** | 0.768 | **0.828** | 0.718 | 0.478 | 105 |
| `logreg_C0.1_balanced` | 0.606 | 0.764 | 0.828 | 0.723 | 0.481 | 103 |
| `rf_200_depth8_balanced` | 0.603 | 0.710 | 0.817 | 0.677 | 0.500 | 120 |
| `rf_300_depth5_balanced` | 0.592 | 0.771 | 0.814 | 0.742 | 0.475 | 96 |
| `logreg_C1` | 0.561 | 0.484 | 0.828 | 0.446 | 0.659 | 206 |
| `rf_200` | 0.522 | 0.438 | 0.805 | 0.406 | 0.614 | 221 |
| `baseline_dummy` | 0.000 | 0.000 | 0.500 | 0.000 | 0.000 | 372 |

Qué se aprendió de la comparación:

- **`class_weight="balanced"` fue la mejora más grande**: en regresión
  logística el recall pasa de 0.45 a ~0.72 sin perder ROC-AUC. Limitar la
  profundidad del Random Forest también ayudó (recall de 0.41 a 0.68-0.74).
- **El baseline** acierta el 73.6% de los casos sin detectar a ningún cliente
  que se va: por eso Accuracy no se usa como métrica principal.
- **Random Forest no superó a la regresión logística** en F1 ni en ROC-AUC.

### Modelo candidato: `logreg_C1_balanced`

Métricas en test (1.409 clientes): recall 0.718, precision 0.478, F1 0.574,
ROC-AUC 0.812. Matriz de confusión: 746 verdaderos negativos, 291 falsos
positivos, 105 falsos negativos, 267 verdaderos positivos.

Por qué este y no otro:

- Mejor `cv_f1` (0.610) y mejor `cv_roc_auc` (0.828, empatado). El test
  confirma el mismo orden.
- Es simple, interpretable y liviano para servir en la API. Los tres
  primeros modelos están dentro del ruido de la validación cruzada
  (0.610 / 0.606 / 0.603), así que se desempató por simplicidad.
- Alternativa: `rf_300_depth5_balanced` tiene el mejor recall (0.742, 96
  falsos negativos) pero peor F1 y ROC-AUC; sería la opción si el negocio
  priorizara todavía más no perder clientes.

### Impacto del falso negativo y trade-off

Un falso negativo es un cliente que iba a abandonar y el modelo lo clasificó
como estable: la empresa no lo contacta y lo pierde sin oportunidad de
retención. Un falso positivo es contactar a un cliente que no se iba a ir:
cuesta una oferta o una llamada innecesaria. Bajo el supuesto (razonable en
telecomunicaciones, a validar con el negocio) de que perder un cliente cuesta
bastante más que una campaña de retención, conviene **priorizar el recall**
sobre la precisión. Por eso se usa `class_weight="balanced"`, que sube el
recall de 0.45 a 0.72 a cambio de una precisión de ~0.48 (aproximadamente 1 de
cada 2 alertas es una falsa alarma). El umbral de decisión se mantiene en 0.5;
ajustarlo según el costo real de cada error es una mejora futura.

## Trazabilidad

Desde el modelo registrado se puede reconstruir su origen completo:

| Eslabón | Valor |
|---|---|
| Model Registry | `churn-classifier`, versión 1, alias `candidate` |
| Run de MLflow | `21ae5258b6b1498d80ce6f46ac47992d` (`logreg_C1_balanced`) |
| Commit de código | `fcf2ef1c8e6b45eaa9d93477d92eabbcfa4809bd` |
| Versión de datos (hash DVC del histórico) | `178571792c566f067e3d16b5fb913026` |

El commit y el hash de datos están guardados como tags tanto en el run como en
la versión del modelo. Todos los runs se ejecutaron con el árbol de trabajo
limpio (`git_dirty=False`). Para recuperar exactamente ese código y esos datos:
`git checkout fcf2ef1` y `dvc pull`.

## Servicio de inferencia

La API expone el modelo registrado (`churn-classifier`, alias `candidate`) como
servicio REST con FastAPI. Las transformaciones (imputación, escalado, one-hot)
viajan dentro del pipeline guardado, así que la API no repite ninguna: aplica
exactamente las mismas del entrenamiento.

### Levantar el servicio con Docker Compose

Solo hace falta Docker. No se necesita Python, ni credenciales de DagsHub.

```bash
git clone https://github.com/esuner/customer-churn-ml.git
cd customer-churn-ml
docker compose up --build
```

- API en `http://localhost:8000` y documentación Swagger en `http://localhost:8000/docs`.
- En segundo plano: `docker compose up -d --build`. Estado: `docker compose ps`.
  Logs: `docker compose logs`. Detener: `docker compose down`.
- Con `--build` la imagen se construye en tu máquina, y `/health` informa `app_version: dev`
  y `git_commit: unknown`. Sin `--build`, Compose descarga la imagen publicada en GHCR (ver
  la sección de CI/CD), que sí trae su versión y su commit.

### Probar la API

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @data/examples/predict_request_valid.json
```

En PowerShell:

```powershell
$body = Get-Content data\examples\predict_request_valid.json -Raw
Invoke-RestMethod -Method Post -ContentType "application/json" -Body $body http://localhost:8000/predict
```

Respuesta esperada:

```json
{"prediction": "CHURN", "probability": 0.9144, "risk_level": "HIGH", "model_version": "1", "request_id": "0ee73157-2508-49ab-b50c-1ff8fd3c706b"}
```

| Endpoint | Qué hace | Respuestas |
|---|---|---|
| `GET /health` | Indica que el servicio está operativo y qué modelo, versión de la aplicación y commit está corriendo | `200` `{"status": "ok", "model_version": "1", "app_version": "1.0.0", "git_commit": "<sha>"}` |
| `POST /predict` | Recibe las características de un cliente y devuelve la predicción | `200` correcta · `422` entrada inválida · `500` error interno (mensaje genérico; el detalle queda solo en los logs) |

**Contrato de entrada** (validado con Pydantic; el esquema completo está en Swagger):

- Son las 19 características del dataset, sin `customerID` (no es un predictor).
- Las variables categóricas aceptan solo los valores que existen en los datos
  (por ejemplo `Contract`: `Month-to-month`, `One year` o `Two year`); `SeniorCitizen` es 0 o 1.
- `tenure` es un entero entre 0 y 72, y `MonthlyCharges` debe ser mayor que 0.
- `TotalCharges` es opcional: en clientes nuevos puede omitirse y se imputa igual que en el entrenamiento.
- Los campos desconocidos o faltantes se rechazan con `422`. El ejemplo
  `data/examples/predict_request_invalid.json` devuelve un `422` que señala
  `tenure`, `Contract` y `MonthlyCharges`.

**Respuesta:** `prediction` (`CHURN` si la probabilidad es ≥ 0.5, el mismo corte
con el que se evaluó el modelo), `probability`, `risk_level`, `model_version` y
`request_id`.

**Identificador de solicitud:** cada pedido recibe un `request_id`. Si el cliente envía el
header `X-Request-ID` (letras, números, `.`, `_` y `-`, hasta 64 caracteres) se respeta; si no,
o si trae caracteres inválidos, se genera un UUID. Se devuelve en el cuerpo de `/predict` y en el
header `X-Request-ID`, junto con `X-Process-Time-ms` (tiempo de procesamiento).

### Niveles de riesgo

Los cortes se eligieron con datos: se calcularon probabilidades por validación
cruzada sobre **train** (sin tocar el test) y se midió cuántos clientes de cada
rango abandonaron realmente.

| Nivel | Probabilidad | % de clientes | Churn real observado |
|---|---|---|---|
| `LOW` | < 0.30 | 41 % | 5.8 % |
| `MEDIUM` | 0.30 a 0.60 | 28 % | ~24 % |
| `HIGH` | ≥ 0.60 | 31 % | 56 % |

`LOW` tiene unas 4 veces menos churn que el promedio (26 %) y concentra solo el
9 % de los clientes que se van; `HIGH` tiene más del doble del promedio y
captura aproximadamente 2 de cada 3 clientes que abandonan. Con
`class_weight="balanced"` la probabilidad **no está calibrada** (un cliente con
0.55 abandona en la práctica ~31 % de las veces), por eso los cortes se fijaron
mirando el churn observado y no el valor crudo. Las constantes están en
`src/inference/risk.py`.

### Cómo llega el modelo a la imagen

1. `scripts/export_model.py` descarga del Model Registry la versión con alias
   `candidate` y la guarda en `models/churn-classifier/`, junto con
   `model_info.json` (versión, run de MLflow, commit y hash de los datos).
2. Esa carpeta pesa ~5 KB y está versionada en Git, así que construir la imagen
   no requiere credenciales ni acceso a DagsHub.
3. La API carga el pipeline con `pickle` al arrancar (sin MLflow) y responde
   `model_version` con el valor de `model_info.json`. De ahí se llega al run, al
   commit y a los datos (ver "Trazabilidad").

Para publicar un modelo nuevo: registrarlo, mover el alias `candidate`, correr
`python scripts/export_model.py` y reconstruir la imagen.

### Configuración y seguridad

- Variables de entorno: `LOG_LEVEL` (por defecto `INFO`) y `MODEL_DIR` (por
  defecto `models/churn-classifier`); `compose.yaml` las define.
- La imagen parte de `python:3.11-slim`, instala solo `requirements-api.txt`
  (sin Jupyter, MLflow ni DVC) y pesa ~700 MB. Corre con un usuario sin
  privilegios y tiene un `HEALTHCHECK` que consulta `/health`.
- `.dockerignore` deja afuera `.env`, la configuración de DVC (donde está el
  token), los datos, los tests y `.git`: no hay secretos en la imagen.
- **Logs estructurados**: una línea JSON por evento. Se registran el inicio y la parada del
  servicio (con modelo, versión de la app y commit), cada predicción (resultado, probabilidad,
  nivel de riesgo y versión del modelo) y cada solicitud (método, ruta, `status_code`,
  `duration_ms`), todas con su `request_id`. Los errores internos se registran con su traza. Los
  datos del cliente **no** se incluyen en los logs.
- Variables que fija el build de la imagen: `APP_VERSION` y `GIT_COMMIT`, que devuelve `/health`.

Ejemplo de las dos líneas que genera una predicción:

```json
{"timestamp": "2026-11-17T23:04:53+0000", "level": "INFO", "logger": "churn-api", "message": "prediction", "request_id": "validacion-001", "prediction": "CHURN", "probability": 0.9144, "risk_level": "HIGH", "model_version": "1"}
{"timestamp": "2026-11-17T23:04:53+0000", "level": "INFO", "logger": "churn-api", "message": "request", "request_id": "validacion-001", "method": "POST", "path": "/predict", "status_code": 200, "duration_ms": 10.84, "model_version": "1"}
```

### Tests

```bash
pip install -r requirements.txt
python -m pytest
```

Son 40 tests que corren en pocos segundos y no necesitan DVC ni credenciales
(usan el modelo exportado y los ejemplos que están en Git). El CI los corre en cada push:

- Carga del modelo, con sus metadatos de trazabilidad.
- Predicción válida: estructura y tipos de la respuesta, determinismo, y un
  cliente propenso a irse que debe puntuar más alto que uno fiel.
- `/health` y `/predict`, incluida la coincidencia de `model_version` entre ambos.
- Entradas inválidas: el ejemplo de la cátedra, valores fuera de contrato, campo
  faltante, campo desconocido y cuerpo vacío (todos `422`).
- Error interno simulado: responde `500` sin filtrar detalles.
- Documentación Swagger accesible, y los cortes de `risk_level` en sus bordes.
- Observabilidad: `request_id` generado, propagado y sanitizado, header de tiempo de
  procesamiento, formato JSON de los logs, campos de cada log y que no incluyan datos del cliente.
- Análisis de drift: la tabla de resultados cubre todas las variables, detecta un corrimiento
  inyectado y no marca las variables estables (con datos sintéticos, sin depender de los CSV).

### Evidencia de punta a punta

```bash
git clone https://github.com/esuner/customer-churn-ml.git
cd customer-churn-ml
pip install -r requirements.txt
python -m pytest
docker compose up -d --build
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @data/examples/predict_request_valid.json
```

## CI/CD y versionado de imágenes

El workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) automatiza todo lo que hasta
la Entrega 2 se hacía a mano. Tiene tres jobs encadenados con `needs`, de modo que **si los
tests fallan, el pipeline se corta y no se construye ni se publica nada**:

| Job | Cuándo corre | Qué hace |
|---|---|---|
| `Tests` | en cada push a `main`, en cada tag `v*` y en cada pull request | `checkout`, instala `requirements.txt` y corre `pytest` |
| `Imagen Docker` | si pasaron los tests | construye la imagen, la **prueba levantándola** (`/health`, que el commit coincida, y un `/predict`) y la publica en GHCR. En pull requests construye y prueba, pero no publica |
| `Release en GitHub` | solo con un tag `v*` | crea la release con la imagen y el commit |

### Evidencia: un test fallido corta el pipeline

Para comprobarlo se abrió el [pull request #1](https://github.com/esuner/customer-churn-ml/pull/1)
desde la rama `demo-test-fallido`, que cambia a propósito la expectativa de un test de niveles
de riesgo. El resultado: el job `Tests` **falla** en el paso `Correr pytest`, y `Imagen Docker`
y `Release en GitHub` quedan **saltados**, de modo que no se construye ni se publica nada. El
pull request se cerró sin fusionar y `main` no se tocó.

### Cómo se versionan las imágenes

La imagen se publica en **GitHub Container Registry**: `ghcr.io/esuner/customer-churn-ml`.

| Qué se sube | Tags de la imagen |
|---|---|
| push a `main` | `main` y `sha-<commit corto>` |
| tag `v1.0.0` | `1.0.0`, `1.0` y `sha-<commit corto>` (y `latest`) |

En producción se usa siempre un tag de versión (por ejemplo `1.0.0`), nunca `latest`. Cada imagen
lleva su identidad dentro: el build recibe la versión y el commit y `GET /health` los devuelve,
igual que el log de arranque. Así, desde cualquier instancia en ejecución se llega a su commit.

### Publicar una versión

```bash
git tag -a v1.0.0 -m "Entrega Final"
git push origin v1.0.0
```

El push del tag dispara el workflow completo: tests, imagen `1.0.0` en GHCR y la release en GitHub.
Las ejecuciones se ven en la pestaña **Actions** del repositorio.

### Descargar la imagen

```bash
docker pull ghcr.io/esuner/customer-churn-ml:1.0.0
```

Si el paquete es privado hay que iniciar sesión antes con un token con permiso `read:packages`:
`echo <TOKEN> | docker login ghcr.io -u <usuario> --password-stdin`.

## Despliegue y operación en un host Linux (runbook)

**Verificado el 30/11/2026** en una máquina virtual `e2-micro` de Google Cloud (Ubuntu
24.04.5 LTS, x86_64, 1 GB de RAM, 30 GB de disco), desplegando la imagen publicada por el CI y
consultándola desde otra máquina. Los comandos de instalación son los del procedimiento oficial
de Docker para Ubuntu. La imagen se construye para `amd64`: **no corre en servidores ARM**.

El servidor **solo necesita Docker Engine y Docker Compose**: no hace
falta Python, ni DVC, ni credenciales, porque la imagen es pública y ya trae el modelo adentro. El puerto `8000` tiene que ser alcanzable por quien vaya a consultar
la API (en una VM en la nube, abrirlo en el firewall o en el grupo de seguridad).

### 0. Preparar el servidor

- **Memoria de respaldo** (recomendada con 1 GB de RAM):
  ```bash
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
  sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
  ```
- **En una VM recién creada** puede haber otro proceso instalando paquetes, y `apt-get` falla
  con `Could not get lock`. No hay que borrar el archivo de bloqueo, solo esperar:
  ```bash
  while sudo fuser /var/lib/dpkg/lock-frontend >/dev/null 2>&1; do sleep 5; done; echo LIBRE
  ```
- **Firewall (Google Cloud):** crear una regla de entrada que permita TCP `8000` hacia las
  máquinas con la etiqueta de red `churn-api`. La API no tiene autenticación, así que en
  "rangos de origen" conviene poner solo las IP que la van a consultar (`<IP>/32`).

### 1. Instalar Docker Engine y Git (una sola vez)

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl git
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker "$USER"
```

Cerrar la sesión y volver a entrar (para que aplique el grupo) y verificar:

```bash
docker --version && docker compose version
```

### 2. Primer despliegue

```bash
git clone https://github.com/esuner/customer-churn-ml.git
cd customer-churn-ml
git checkout v1.0.0                  # el mismo commit que produjo la imagen
echo "APP_TAG=1.0.0" > .env          # fija la versión de la imagen; nunca se usa latest en producción
docker compose pull                  # descarga ghcr.io/esuner/customer-churn-ml:1.0.0
docker compose up -d
```

Si la imagen fuera privada, antes de `pull` hay que autenticarse con un token que tenga permiso
`read:packages`: `echo <TOKEN> | docker login ghcr.io -u <usuario> --password-stdin`.

### 3. Verificar

```bash
docker compose ps                    # debe decir "(healthy)"; en una VM chica tarda cerca de 1 minuto
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d @data/examples/predict_request_valid.json
docker compose logs --no-log-prefix | grep '"message": "prediction"'
```

En `/health`, `app_version` y `git_commit` identifican qué imagen está corriendo, y
`model_version` qué modelo. La predicción y su `request_id` aparecen también en los logs.

### Comandos de operación

| Tarea | Comando |
|---|---|
| Levantar | `docker compose up -d` |
| Estado | `docker compose ps` |
| Logs (seguir en vivo) | `docker compose logs -f` |
| Detener | `docker compose down` |
| Actualizar a una versión nueva | editar `APP_TAG` en `.env` y luego `docker compose pull && docker compose up -d` |
| Volver a la versión anterior | poner el `APP_TAG` anterior y repetir `pull` y `up -d` |

El servicio se reinicia solo si el contenedor se cae (`restart: unless-stopped`) y también al
arrancar el servidor.

### Cómo detectar problemas

No hay una plataforma de alertas: la detección es por consulta, y lo que hay se puede
automatizar (por ejemplo con `cron`).

| Problema | Cómo se detecta |
|---|---|
| **Servicio caído** | `curl -fsS http://localhost:8000/health` falla, o `docker compose ps` muestra `unhealthy` o el contenedor ausente. El `HEALTHCHECK` de la imagen consulta `/health` cada 30 s |
| **Errores HTTP** | Cada solicitud queda en el log con su `status_code`. Los 5xx: `docker compose logs --no-log-prefix \| grep -c '"status_code": 5'`. Los 4xx son entradas inválidas rechazadas |
| **Aumento de latencia** | Cada solicitud registra `duration_ms` y la respuesta trae el header `X-Process-Time-ms`. En el servidor de referencia una predicción tarda ~10 ms, con picos aislados de 40 a 80 ms; la primera tras arrancar llegó a ~0,5 s y se observó un caso suelto de ~1,8 s. Valores **sostenidos** de cientos de ms indican un problema |
| **Rastrear una solicitud puntual** | El `request_id` de la respuesta o del header `X-Request-ID` se busca en los logs: `docker compose logs --no-log-prefix \| grep <request_id>` |

Esto cubre el estado del **servicio**. El estado del **modelo** (si los datos que llegan se
parecen a los de entrenamiento) se analiza aparte, ver la sección de data drift.

## Monitoreo del modelo: data drift

El monitoreo del servicio responde «¿funciona?». El monitoreo del modelo responde «¿el
mundo sobre el que predice sigue pareciéndose al mundo con el que fue entrenado?». Para
lo segundo se compara, con **Evidently**, el histórico de entrenamiento (referencia, 7.043
clientes) contra un lote que simula producción (2.500 clientes **sin etiqueta**,
`data/production/customer_churn_current.csv`).

```bash
dvc pull
python -m monitoring.drift_report
```

Genera `monitoring/reports/drift_report.html` (reporte de Evidently, para abrir en el
navegador) y `monitoring/reports/drift_summary.json` (resultados en forma tabular).

### Resultado

**11 de las 19 variables muestran drift** (distancia mayor a 0,1, el umbral por defecto de
Evidently). Las magnitudes son muy distintas: dos variables numéricas cambiaron mucho y el
resto apenas supera el umbral.

| Variable | Distancia | Peso en el modelo* | Qué cambió (histórico → producción) |
|---|---|---|---|
| `MonthlyCharges` | 0,49 | 1,03 | media 68,2 → 80,3 |
| `tenure` | 0,48 | 0,58 | media 35 → 26 meses |
| `TotalCharges` | 0,17 | 0,04 | media 2.312 → 2.044 |
| `Contract` | 0,11 | **2,56** | mes a mes 54 % → 66 %; dos años 24 % → 14 % |
| `InternetService` | 0,12 | 0,42 | fibra óptica 45 % → 59 %; sin internet 22 % → 11 % |
| `OnlineSecurity`, `TechSupport`, `OnlineBackup`, `DeviceProtection`, `StreamingTV`, `StreamingMovies` | 0,10 a 0,12 | 0,12 a 0,70 | ver abajo |

\* Suma de |coeficiente| de las columnas codificadas de esa variable en la regresión
logística (las numéricas están estandarizadas, así que los pesos son comparables).

Seis de esas variables cambian juntas por **un solo fenómeno**: en producción hay la mitad de
clientes sin internet (22 % → 11 %), y los servicios adicionales solo existen para quien tiene
internet. No son seis cambios independientes.

No aparecen categorías nuevas, y solo 9 de 2.500 filas superan apenas el máximo histórico de
`MonthlyCharges` (118,67 contra 114,41): el modelo recibe clientes en proporciones distintas,
pero no clientes fuera de lo que conoce.

### Interpretación e impacto sobre el modelo

La población de producción es **más nueva, con facturas más altas, más fibra óptica y más
contratos mes a mes**. Es justo el perfil que, según el EDA y el modelo, se asocia a más
churn, y las variables que más pesan en el modelo (`Contract`, `MonthlyCharges`, `tenure`) son
las que cambiaron. Se nota en las predicciones sobre el lote de producción, comparadas con las
del conjunto de test:

| | Test (referencia) | Producción |
|---|---|---|
| Probabilidad media | 0,42 | 0,63 |
| Clientes con predicción `CHURN` | 40 % | 70 % |
| Nivel `LOW` | 42 % | 14 % |
| Nivel `HIGH` | 31 % | 61 % |

### Qué se puede y qué no se puede concluir

- **Es drift de datos, no degradación comprobada.** Que cambie la población no implica que el
  modelo acierte menos: el lote no tiene etiquetas, así que no se puede medir su performance.
- La probabilidad del modelo **no está calibrada** (efecto de `class_weight="balanced"`), por
  lo que el salto de 0,42 a 0,63 indica que el riesgo percibido sube, no es un pronóstico del
  churn real.
- Evidently se corrió con sus umbrales por defecto y el lote de producción es simulado.

### Acción propuesta

**No se reentrena automáticamente.** El orden razonable es:

1. **Investigar** si el cambio es real (otra campaña de captación, estacionalidad) o un
   problema de la fuente de datos. Un salto así en pocas variables a la vez merece
   confirmación antes de actuar.
2. **Medir performance** apenas haya etiquetas de ese período (recall y ROC-AUC sobre los
   clientes recientes). Como son clientes nuevos, las etiquetas tardan en llegar.
3. **Avisar al negocio**: si el volumen de alertas `HIGH` pasa de ~31 % a ~61 %, la campaña de
   retención va a recibir el doble de clientes, y puede hacer falta ajustar su capacidad o el
   corte de riesgo.
4. **Reentrenar o recalibrar solo si** la performance medida cae por debajo de un umbral
   acordado, usando datos recientes etiquetados, con el mismo proceso de la Entrega 1.

## Uso de asistentes de desarrollo

Parte del código de este repositorio se escribió con la asistencia de un LLM
(Claude, Anthropic), lo cual queda declarado en el historial de Git mediante
la línea `Co-Authored-By` en los mensajes de commit — por eso puede aparecer
listado en el panel "Contributors" de GitHub. Esto está permitido
explícitamente por la consigna del curso:

> "Se permite utilizar documentación, bibliotecas y asistentes de desarrollo
> siempre que el equipo mantenga comprensión real de la solución, respete las
> políticas institucionales y pueda defender técnicamente lo implementado."

El equipo puede explicar y defender cada decisión técnica del proyecto: por
qué se particiona con `stratify`, por qué el pipeline usa `ColumnTransformer`,
por qué se comparan 7 configuraciones con validación cruzada, por qué se
prioriza el recall vía `class_weight="balanced"` dado el costo de un falso
negativo, y por qué se eligió `logreg_C1_balanced` como candidato (ver
"Experimentos y selección del modelo" arriba). El asistente se usó para
explicar conceptos y guiar la escritura del código; el diseño, las decisiones
de negocio y la verificación de cada resultado fueron del equipo.

## Estado del proyecto

Todo lo que pide la consigna está implementado y verificado. Esta versión del README
corresponde a la entrega final (`v1.0.0`).

### Definition of Done

| Punto de la consigna | Dónde se verifica |
|---|---|
| Código versionado en GitHub | Este repositorio |
| Datos versionados con DVC y remote funcional | `data/**/*.dvc`, remote en DagsHub; `dvc pull` |
| Experimentos registrados en MLflow | DagsHub → experimento `churn-model-comparison` (7 runs) |
| Modelo identificado en el Model Registry | `churn-classifier` v1, alias `candidate` |
| Run de origen identificable | Tag `source_run_id` del modelo y `models/churn-classifier/model_info.json` |
| Entrenamiento sin depender de un notebook | `python -m src.training.train` |
| Pipeline de preprocessing + modelo reproducible | `src/features/preprocessing.py`, `RANDOM_STATE = 42` |
| Tests automáticos funcionando | 40 tests, `python -m pytest` |
| FastAPI con `/health` y `/predict` | `app/main.py`, Swagger en `/docs` |
| Contratos validados con Pydantic | `src/inference/schemas.py` |
| Respuesta con predicción, probabilidad y versión de modelo | Ver "Servicio de inferencia" |
| Dockerfile y `compose.yaml` funcionales | `Dockerfile`, `compose.yaml` |
| Workflow de GitHub Actions operativo, con tests en CI | `.github/workflows/ci.yml`, pestaña Actions |
| Imagen publicada en GHCR | `ghcr.io/esuner/customer-churn-ml` |
| Release y tag explícitos | `v1.0.0`; también `entrega-1` y `entrega-2` |
| Aplicación desplegada sobre Linux | Ver el runbook; verificada en una VM de Google Cloud |
| Logs de inferencia con `request_id` | Ver "Logs estructurados" |
| Health check verificable | `GET /health` y `HEALTHCHECK` de la imagen |
| Análisis de data drift con Evidently | `monitoring/` y la sección de drift |
| README y runbook completos | Este documento |
| Video final de 12 a 15 minutos | Se entrega junto con este repositorio |

### Qué se hizo en cada etapa

- **Entrega 1 (`entrega-1`):** EDA, partición reproducible, pipeline de scikit-learn, 7
  experimentos en MLflow comparados con validación cruzada, modelo candidato en el Registry y
  datos con DVC. Un segundo integrante reprodujo el flujo completo.
- **Entrega 2 (`entrega-2`):** modelo exportado del Registry, capa de inferencia, API con
  contratos Pydantic, niveles de riesgo justificados con datos, tests, Dockerfile y Compose.
- **Entrega final (`v1.0.0`):** `request_id`, tiempos y logs JSON; análisis de drift con
  Evidently; workflow de CI/CD con prueba de humo del contenedor y publicación en GHCR con
  tags de versión; release automática; runbook y despliegue verificado en un servidor Linux.

### Limitaciones conocidas

- **Modelo:** la comparación usa una única partición train/test, sin intervalos de confianza.
  El corte de decisión (0.5) no está optimizado contra costos reales de cada error, y la
  probabilidad no está calibrada (efecto de `class_weight="balanced"`), por eso los niveles de
  riesgo se definieron con el churn observado.
- **Servicio:** la API no tiene autenticación y corre con un solo proceso y una sola instancia.
  No hay alertas automáticas: la detección de caídas, errores y latencia es por consulta.
- **Despliegue:** se hace a mano en el servidor (`pull` y `up -d`); el CI publica la imagen
  pero no despliega solo. El runbook se verificó en un único host (una VM `e2-micro` de Google
  Cloud, con el firewall limitado a las IP de prueba).
- **Drift:** el análisis es por lotes, se corre a demanda y no está programado. El lote de
  producción es simulado y no tiene etiquetas, por lo que se detecta cambio en los datos pero no
  se puede medir pérdida de performance.
- **Reentrenamiento:** es manual. No hay una canalización que reentrene o recalibre el modelo.
