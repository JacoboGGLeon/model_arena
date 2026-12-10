# Model card — ADA Run All 0.1.10.1.post6

## Propósito y población

Pronosticar saldo y variación para el Observatorio y aplicar MAC sobre bandas
guardadas. Cada implementación/objetivo tiene una red global: comparte pesos
entre cuentas; cada cuenta aporta ventana, ancla y escala. Hay seis redes por
corte. No se impone que la variación predicha sea la diferencia de saldos predichos.

Se fija la carga vigente de Engine 1 y la última observación disponible por
cuenta/fecha hasta esa carga. Se lee toda la historia hasta el corte resuelto,
sin tope de cuentas/observaciones. El calendario autorizado debe cubrirla y
tener 20 cierres futuros. Entrenables aportan ajuste y selección; atípicas reciben
inferencia global. Otros tipos quedan fuera de este universo. No se imputan
ceros: participación por corte explica la elegibilidad. La clasificación vigente
no reconstruye las etiquetas que se conocían históricamente.

## Entradas y transformación

X3: L=20 valores y calendario histórico; calendario futuro conocido para H=20.
El calendario sigue binario. Ancla c: último saldo para saldo, cero para variación.
Escala s: máximo entre desviación poblacional de la ventana, 5% de la mediana
positiva de desviaciones de ventanas entrenables del corte y 1e-8.
Reconstrucción: ŷ=c+s·ẑ. Etiquetas y mínimo de escala solo usan datos hasta el
origen. Una salida lineal puede superar extremos históricos; no garantiza
anticipar cuándo ocurre un salto.

## Tres implementaciones

| Modelo | Configuración fija |
|---|---|
| DLinear | Darts 0.48.1; kernel 5, pesos no compartidos y covariables históricas/futuras |
| TiDE | NeuralForecast 3.1.2; encoder/decoder 1×32, temporal 32, salida temporal 8, GELU, dropout 0.1, sin LayerNorm |
| TFT-GRU compacto | GRU 1×32, atención 4 cabezas, head 1×32, GELU, dropout 0.1, LayerNorm |

El decoder es directo; no realimenta el pronóstico anterior. No se añaden familias.

## Aprendizaje y HPO

Loss: raíz de la media del error cuadrado en espacio afín, epsilon 1e-8.
AdamW, LR inicial fija 0.001, WD=0, clipping norma 1. Plateau: factor 0.5,
paciencia 5, mínimo 1e-6, sobre 512 ventanas fijas de entrenamiento.
Cada época visita todas las cuentas entrenables con ventanas y añade muestras
hasta un mínimo de 4096; batch 128, semilla 42.

Fijo: 24 ajustes F1/F2/F3/Final de 75 épocas.
HPO: seis estudios, 15 candidatos completos por estudio, tres folds por candidato
con 15 épocas. Se minimiza la media de RMSE normalizada F1–F3 en entrenables con
contexto y observado completos. Después se reentrena la configuración seleccionada
75 épocas por corte y Final. Persistencia solo es referencia de evaluación.

| Parámetro HPO | Espacio |
|---|---|
| LR | log uniforme 1e-4 a 3e-3 |
| Kernel DLinear | 3, 5, 7, 11 |
| Ancho TiDE/TFT-GRU | 32, 64 |
| Capas encoder y head | 1, 2, separadamente |
| Dropout TiDE/TFT-GRU | 0, 0.1, 0.2 |

GELU, WD, clipping, LayerNorm por modelo, X3 y L/H permanecen fijos.
Los presupuestos locales reducidos son pruebas de mecanismos, no entrenamiento ADA real.

## Bandas y alertamientos

EWMA es el default. Observado usa media/dispersión EWMA anteriores al cierre.
Winner/Baseline centran la banda en el puntual de cada paso. El ancho usa errores
ya observados al origen, span 20 y ±2 desviaciones. Si faltan errores, se identifica
el proxy de innovaciones históricas de media EWMA.

Percentiles es la única comparación del nuevo Run All. Observado usa Q2.5/Q97.5
móviles de niveles anteriores. Winner/Baseline suman al puntual los percentiles
de los últimos 20 errores anteriores disponibles; pueden ser asimétricos. Si
faltan errores, se identifica el proxy de innovaciones de mediana móvil.
No se aprenden límites en estas redes ni se modifica el puntual.

MAC 2 conserva reglas, confirmación entre objetivos y sobregiros. FX oficial:
S/M/entidad 74; MXP=1. FX ausente o ambiguo deja el cierre sin evaluar.
Horizonte queda NO_EVALUADO sin observado. Engine 2/3 usan el método activo.

## Evaluación

RMSE, MAE, sesgo, magnitud y dirección por cuenta, objetivo, divisa, corte y
horizonte, con desgloses de calendario. Fijo/HPO usan el mismo dataset y fechas.
F1–F3 son desarrollo/selección, no test independiente. No se atribuye cobertura
validada a las bandas. Menos alertas no equivale a mejor aproximación.
La preparación y los tests locales no equivalen a una corrida ya ejecutada en ADA real.
