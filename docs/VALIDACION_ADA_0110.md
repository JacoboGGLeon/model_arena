# Validación local de 0.1.10.1.post6

La suite del SDK terminó con **135 pruebas aprobadas y 1 omitida**
en Windows. La omisión corresponde al runtime histórico POSIX, anterior a 0.1.5;
su recuperación permanece en el workflow Linux. No se interpreta como una
prueba de esa migración en Windows.

Los seis notebooks entregados ejecutaron sus celdas, incluidos los recorridos
fijo y HPO, con cinco cuentas sintéticas, una época y un candidato HPO. Es una
comprobación del mecanismo; no son los presupuestos productivos ni evidencia
de que haya mejorado la precisión del modelo. La instalación usa el wheel.

Se comprobaron entrenamiento solo de entrenables, inferencia de atípicas,
restauración de pesos/optimizador/scheduler/RNG, causalidad de ventanas/bandas,
las cuatro composiciones de Fast, FX ausente y publicación propia/idempotente.
Fast se verificó con Streamlit AppTest y los gráficos con sus trazas Plotly.
EWMA es el default; Percentiles es la comparación.

Athena UNLOAD y S3/Glue se validaron con mocks. Todavía no se ha ejecutado
la fuente real en ADA. Este informe se genera antes de publicar; el estado
de distribución se comprueba en el tag/release de GitHub y en PyPI.
Los datos reales y el despliegue privado quedan fuera del código público.

VALIDATION.json contiene versiones, alcance y hashes de los notebooks limpios.
