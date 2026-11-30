# Model Arena 0.1.23

## Comparar familias con el mismo histórico

En la primera corrida usa PROJECT_PATH vacío y PREPARATION_ID = "new". Copia el identificador que imprime prepare(). Para la siguiente familia cambia PROFILE, conserva PROJECT_PATH vacío y pega ese identificador en PREPARATION_ID. Ejecuta los proyectos bajo la misma carpeta runs y conserva runs/preparations. Para continuar una corrida existente usa su PROJECT_PATH. Los tiempos por etapa se guardan en run/timings; los tiempos internos son inclusivos.

## Selección de familia

En la celda «Crear o continuar un proyecto», asigna a `PROFILE` uno de los siguientes códigos. Por ejemplo:

```python
PROFILE = "06_lightgbm"
```

| Código para `PROFILE` | Modelos | Presupuesto por objetivo |
| --- | --- | --- |
| `01_lineales` | `nlinear`, `dlinear`, `rlinear` | según preset |
| `02_bloques` | `nbeats`, `nhits`, `tide` | según preset |
| `03_encoder_decoder` | `encoder_decoder` · pronóstico directo | según preset |
| `04_residual_baseline` | `encoder_decoder` · residual sobre último saldo y variación cero | según preset |
| `05_residual_aprendido` | `encoder_decoder` · residual sobre base aprendida | según preset |
| `06_lightgbm` | `lightgbm` | según preset |
| `07_encoder_sac` | `encoder_sac`, `encoder_sac_future`, `encoder_sac_replay`, `encoder_sac_future_replay` | según preset |
| `08_linear_mlp` | `linear_mlp` · proyección lineal + MLP GELU · X0 | según preset |

Para probar otro perfil, inicia una corrida con `PROJECT_PATH = ""`. Este bundle trae `PUBLISH_TO_ADA = True`.

Abre 10_ADA_Slow_System_End_to_End.ipynb con kernel nuevo. Escoge el perfil y deja PROJECT_PATH vacío para iniciar una corrida nueva. El perfil inicial es 04_residual_baseline. Los ocho YAML activan approximation: true.

El notebook informa el propósito de cada consulta, las seis asignaciones por serie y el número y la magnitud de cruces de límites por objetivo y divisa.

Cada candidato aprende tres trayectorias por objetivo. Los scores individuales en run/curvas/scores.parquet incluyen mae, rmse y score híbrido en unidades nativas. Para HPO se normalizan por la escala histórica. winners_FUTURO.parquet conserva la asignación por cuenta, objetivo y componente. Los campos históricos Q2.5/Q50/Q97.5 representan límite inferior, puntual y límite superior del método elegido. En las predicciones operativas limits_crossed y raw_forecast documentan la proyección de límites cruzados al punto medio. El puntual puede salir del intervalo.

Las consultas de preparación sólo leen master. Los días nuevos o modificados se exportan a Parquet y los demás se reutilizan desde el caché compartido de la carpeta de corridas. La preparación usa disco para el histórico compartido, los valores y las referencias MAD. PUBLISH_TO_ADA controla la publicación explícita de resultados.



## Referencia MAD por fold
Para una corrida existente usa 11_ADA_Republicar_MAD.ipynb y después 00_ADA_Fast_System_Observatory.ipynb. Para empezar desde cero usa 10_ADA_Slow_System_End_to_End.ipynb. La tabla adicional fold_reference contiene las etiquetas históricas y la decisión MAC 2 calculada con cada origen. El monitor compara los tres componentes en Alertamientos.

## Aproximación con dos referencias
En el notebook 10 selecciona REFERENCE_METHOD = "mad" o "percentiles". Para ambos métodos el puntual es el valor real. Los percentiles 2.5 y 97.5 usan solamente los cierres anteriores del mismo objetivo. La aproximación y la selección evalúan tres trayectorias. En Fast selecciona el identificador de publicación para inspeccionar sus etiquetas. Usa una preparación nueva al cambiar de método y comprueba la misma versión de Engine 1 y los mismos cortes si comparas métodos. Dentro de cada método puedes reutilizar PREPARATION_ID entre familias.

## Entrenar en GPU en ADA

Abre el notebook 10 con un kernel nuevo en una instancia NVIDIA. La celda de proyecto verifica un gradiente en CUDA antes de consultar Athena. Para 06_lightgbm también entrena un árbol sintético, comprueba el nombre del dispositivo OpenCL de NVIDIA y verifica que el motor transfirió grupos de variables densas a la GPU. Verás ambos nombres junto a «GPU de entrenamiento verificada».

PyTorch usa CUDA en las familias 01–05, 07 y 08. El wheel de LightGBM incluido usa OpenCL para los histogramas. La preparación de su matriz y parte del algoritmo usan CPU. Si ADA expone varias plataformas OpenCL, puedes indicar los índices de la GPU NVIDIA con las variables de entorno LIGHTGBM_GPU_PLATFORM_ID y LIGHTGBM_GPU_DEVICE_ID antes de ejecutar la celda del proyecto. Una imagen con CUDA requiere además el controlador OpenCL de NVIDIA visible desde el kernel para el perfil 06.

HPO y fit vuelven a verificar el backend. Cada checkpoint de aproximación registra training_backends para inferior, puntual y superior en ese orden. Para inspeccionarlo en una corrida propia:
```python
import torch
folder = project.path / "run" / "curvas" / "modelos"
path = next(folder.glob("*_FUTURO.pt"))
print(path.name, torch.load(path, map_location="cpu", weights_only=False)["training_backends"])
```

Inicia con PROJECT_PATH vacío para crear los checkpoints con evidencia GPU. En la misma carpeta runs puedes reutilizar una preparación compatible. El notebook Fast consulta las entregas publicadas.

## Configuración del entrenamiento

En el notebook 10, crea una corrida con PROJECT_PATH vacío. Para reproducir el experimento de 04 con 48 configuraciones completas por objetivo, usa:

```python
PROFILE = "04_residual_baseline"
TRIALS_PER_MODEL_INPUT = 12
HPO_FRACTION = 0.10
REFERENCE_METHOD = "percentiles"
```

| Parámetro | Efecto |
|---|---|
| TRIALS_PER_MODEL_INPUT | 6, 12, 15 o 20 evaluaciones COMPLETE por modelo × input compatible × objetivo. Cada estudio conserva su propio historial de TPE. |
| HPO_FRACTION | Fracción de entrenables por budget durante tune. Con 0.10 también se reduce el presupuesto de ventanas. Los finalistas se evalúan sobre el universo entrenable y el fit final utiliza toda la historia elegible. |
| REFERENCE_METHOD | mad o percentiles. Cambia las etiquetas inferior y superior. El puntual sigue siendo el valor contable. |
| PREPARATION_ID | new crea la preparación. Reutiliza su identificador para comparar perfiles con igual histórico, referencia y orígenes. |
| PROJECT_PATH | Una ruta existente reanuda esa configuración congelada. Una corrida nueva permite cambiar el preset. |
| DEVICE y PUBLISH_TO_ADA | GPU obligatoria en el notebook de entrenamiento. La bandera de publicación está activada en la celda de entrega a ADA. |

Cada trial ajusta tres trayectorias por fold. F1 y F2 guían TPE mediante el promedio del error escalado de las tres líneas, con igual peso para MAE y RMSE. La selección asigna seis ganadores por cuenta. F3 evalúa esas asignaciones congeladas. FUTURO incorpora toda la historia disponible. Horizonte y ventana están fijados en 20 cierres en esta configuración.

**Cómo se cuenta la paciencia.** Un trial PRUNED queda registrado y TPE continúa hasta alcanzar la cuota COMPLETE. Doce completos más tres podados suman quince intentos. Un fallo de ejecución detiene el proceso para conservar el diagnóstico. Al reanudar se consulta SQLite y se persiste el sampler. Los tiempos y ajustes mostrados en el plan son presupuestos para completos; el trabajo de los podados es adicional. La paciencia actual es de tres épocas consecutivas sin mejora, con min_delta cero y un completo previo en el grupo de referencia. El monitor combina los tres componentes al terminar el fold. Una poda en F1 puede ahorrar F2. Una poda en F2 ya consumió el entrenamiento de ambos folds.

## Elegir entre 6, 12, 15 y 20 trials completos

Cada columna indica cuántas configuraciones completas se evalúan **por objetivo**, sumando los estudios de esa familia. Multiplica por dos para contar saldo y variación. Cada estudio corresponde a un modelo con un input fijo.

| Perfil | Preset 6 | Preset 12 | Preset 15 | Preset 20 | LR en los cuatro presets (log) | Trials de arranque por estudio |
|---|---:|---:|---:|---:|---|---:|
| 01_lineales | 18 | 36 | 45 | 60 | 1e-05 a 0.003 | 3 |
| 02_bloques | 54 | 108 | 135 | 180 | 1e-05 a 0.003 | 2 |
| 03_encoder_decoder | 24 | 48 | 60 | 80 | 1e-05 a 0.003 | 3 |
| 04_residual_baseline | 24 | 48 | 60 | 80 | 1e-05 a 0.003 | 3 |
| 05_residual_aprendido | 24 | 48 | 60 | 80 | 1e-05 a 0.003 | 3 |
| 06_lightgbm | 24 | 48 | 60 | 80 | 0.03 a 0.15 | 3 |
| 07_encoder_sac | 96 | 192 | 240 | 320 | 1e-05 a 0.003 | 4 |
| 08_linear_mlp | 6 | 12 | 15 | 20 | 1e-05 a 0.003 | 3 |

Los cuatro presets usan hasta 15 épocas por fold en HPO (15 rondas para LightGBM). El ajuste operativo tiene un presupuesto de 75. Al pasar de 6 a 20, TPE evalúa más configuraciones en el mismo espacio. Mantener el rango permite atribuir la diferencia al presupuesto de búsqueda. Los podados se reponen.

Para una primera corrida de 04 usa 12. Son 48 completos por objetivo. Para 07, el mismo preset implica 192 por objetivo porque compiten cuatro variantes en cuatro inputs. Con 6, cada estudio de SAC tiene cuatro trials de arranque y, si todos completan, dos propuestas guiadas posteriores. Los presets 15 y 20 permiten profundizar en la misma búsqueda.

### Espacios que explora TPE

X0 usa la historia del objetivo; X1 añade calendario pasado, X2 calendario futuro y X3 ambos. El input queda fijo dentro de su estudio. Edita profiles/*.yaml para parámetros propios de una familia y private/training.json para los parámetros neuronales comunes, antes de crear el proyecto.

| Perfil | Inputs y estudios por objetivo | Qué cambia entre candidatos |
|---|---|---|
| 01_lineales | NLinear, DLinear, RLinear con X0, tres estudios | Activación y optimización. En DLinear también cambia la ventana de media móvil de 2 a 20, que separa tendencia y residuo. |
| 02_bloques | NBEATS con X0, NHITS y TiDE con X0–X3, nueve estudios | NBEATS explora bloques y pesos compartidos; NHITS explora bloques y pooling; TiDE explora profundidades y dimensiones de encoder y decoder. Cambian capacidad y escala temporal. |
| 03_encoder_decoder | X0–X3, cuatro estudios | MLP, GRU o TFT compacto; profundidad del encoder 2/3 y decoder 1/2, ancho 32/64/128 y activación ReLU/GELU/Tanh. |
| 04_residual_baseline | X0–X3, cuatro estudios | Espacio de 03 para la corrección. La base está fijada en último saldo o variación cero. |
| 05_residual_aprendido | X0–X3, cuatro estudios | Añade ancho 16/32/64 de la rama residual aprendida. El peso de la pérdida de base es fijo en 0.5. |
| 06_lightgbm | X0–X3, cuatro estudios | LR 0.03–0.15 log, hojas 15/31/63, mínimo por hoja 32/64/128 y lambda L2 0.001–10 log. Las hojas y el mínimo controlan la granularidad. Un árbol puede terminar con menos hojas efectivas si los datos no admiten divisiones. |
| 07_encoder_sac | Cuatro variantes con X0–X3, dieciséis estudios | Arquitectura del encoder y temperatura 0.005–0.5 log. Recompensa futura y replay definen la variante. |
| 08_linear_mlp | X0, un estudio | Ancho 32/64/128 de la corrección no lineal, LR y weight decay. GELU es fijo. |

**Rangos y arranque.** En redes, LR se explora en escala log entre 1e-5 y 3e-3, weight decay entre 1e-6 y 1e-2. El ajuste usa AdamW. Se acotó LR para que el presupuesto corto de 15 épocas permita distinguir candidatos; el ajuste final usa 75 épocas. Se acotó el extremo lento de LightGBM por la misma diferencia entre rondas de búsqueda y finales. Son hipótesis de trabajo. TPE arranca con 3 intentos por estudio, salvo bloques (2) y SAC (4). Con 6 completos la búsqueda es exploratoria; 12 da más margen a las propuestas guiadas. Examina run/curvas/hpo_trials.parquet (estado, parámetros y score) y scores.parquet (cuenta, objetivo, fold y componente). Revisa si los mejores completos se concentran en un extremo del rango y si su ventaja se sostiene en ambos folds antes de modificarlo. Reserva F3 para evaluar la configuración congelada.
