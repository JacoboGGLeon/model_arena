# Model Arena SDK — 0.1.10.1.post6

Run All para ADA real, basado en 0.1.10. Ejecuta únicamente DLinear con covariables,
TiDE y TFT-GRU compacto con X3. Saldo y variación se entrenan por separado.
EWMA es el método predeterminado; Percentiles permite comparar. Fast conserva
Saldo, Variación, Timeline, miniaturas y sus cuatro composiciones.

## Dos recorridos

| Recorrido | Búsqueda | Ajustes completos |
|---|---|---|
| Sin HPO | Configuración fija de referencia | F1/F2/F3/Final: 24 ajustes de 75 épocas |
| Con HPO | 15 candidatos por modelo/objetivo; F1–F3 con 15 épocas: 90 candidatos y 270 ajustes | Configuración seleccionada: 24 ajustes de 75 épocas |

Ambos comparten snapshot y ventanas. Se entrena con todas las cuentas entrenables
que tengan ventanas completas y se pronostican entrenables y atípicas con contexto.
No hay tope de cuentas ni límite de 501 observaciones. Las atípicas no actualizan
pesos ni participan en la selección HPO.

## Instalar

    python -m pip install "model-arena-sdk==0.1.10.1.post6"

Esta actualización de la línea 0.1.10 se instala con versión exacta; no presupone
ser la versión más alta de las demás líneas publicadas. En ADA se conserva la
configuración corporativa de pip/Artifactory y el PyTorch compatible existente.
No se fuerzan índices ni una distribución CUDA.

## Entender y ejecutar

Los notebooks de notebooks/ada_0110 alternan explicación y llamadas a la librería:

1. 00_Instalar_y_entender_la_data: población, ingesta, cortes y ventanas reales.
2. 01_Run_All_Sin_HPO: recorrido completo fijo.
3. 02_Run_All_Con_HPO: búsqueda, selección y ajustes completos.
4. 03_Comparar_fijo_y_HPO: aproximación en cuentas y fechas comunes.
5. 04_Fast_solo_lectura: revisar resultados sin entrenar.
6. 05_Entender_las_tres_redes: clases reales y forward/backward ejecutable.

El bundle privado contiene la configuración del despliegue y el calendario
autorizado. GitHub/PyPI no incluyen cuentas, endpoints corporativos, credenciales,
snapshots ni modelos entrenados.

    from model_arena.ada import ADADataset, ADARun
    from model_arena.ada_config import ADAConfig
    cfg = ADAConfig.read("config_fixed.json")
    dataset = ADADataset.create(
        "datasets/ada_real", source=cfg.source,
        calendar_path="private/calendar_ada_exact.parquet",
    )
    run = ADARun.create("runs/ada_fixed", config=cfg, dataset=dataset)
    run.run_all()

CLI: model-arena-ada --config private/ada_run_all.json --mode fixed --stage all.
El mismo comando acepta --mode hpo.

## Qué se comprueba

Normalización afín por ventana: saldo anclado al último cierre, variación a cero.
Loss RMSE normalizada, puntual directo de 20 cierres y calendario pasado/futuro.
Plateau observa train fijo, WD=0 y clipping de norma 1. Checkpoints completos
guardan pesos, optimizador, scheduler y RNG y verifican datos/configuración/código.

Las bandas nunca cambian el puntual. EWMA y Percentiles usan información
anterior al origen. Falta de contexto/FX queda identificada. Horizonte no genera
alertas sin observado. Engine 2/3 usan los límites del método seleccionado.

Una loss menor no prueba mejor aproximación. F1–F3 son desarrollo y selección
HPO, no un test independiente. Las bandas no acreditan cobertura calibrada.
Consulta docs/MODEL_CARD_ADA_0110.md y docs/ADA_RUN_ALL.md.
