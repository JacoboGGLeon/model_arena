# Ejecutar y reanudar en ADA

1. Extraer el bundle en una carpeta nueva y abrir 00 con un kernel Python.
2. Revisar private/ada_run_all.json y el calendario; usar el rol de ADA.
3. Ejecutar 00 una vez para instalar y congelar datos/ventanas.
4. Run All en 01 para fijo y en 02 para HPO. El monitor se abre antes de entrenar.
5. 03 compara resultados; 04 abre Fast sin iniciar entrenamiento.

Se conserva todo Engine 1 elegible: no se fija 1000 series ni 501 observaciones.
Se validan clasificación, identidad, fechas, duplicados y valores. Monto y
variación se conservan como llegan de Engine 1; no se aplica otra convención
de signo/FX a la señal aprendida.

Las matrices y los índices se guardan en disco y solo los batches van a GPU.
La materialización inicial y el postproceso necesitan RAM/disco acordes al
universo real. No se reduce la población para caber en memoria.

Reanudar: abrir el mismo notebook/configuración y ejecutar otra vez.
Se verifican hashes y etapas completas. Las pendientes restauran pesos,
optimizador, scheduler y RNG de la última época completa. Datos, configuración
o implementación distintos requieren otra corrida.

Final usa toda la historia y emite 20 cierres. predict, postprocess y los
monitores no hacen HPO ni entrenan. Fast usa EWMA inicial y Percentiles para
comparar, con conteos, filtros, miniaturas, detalle y Timeline coherentes.
La salud HTTP se verifica antes de entregar el enlace; ADA usa el proxy
absoluto de JupyterHub existente y servidores en loopback.

La publicación escribe prefijos y tablas nuevos identificados por corrida,
modelo y método. Solo reutiliza contenido de igual hash/propietario.
COMMIT.json enumera entregas y marca EWMA como default. private, snapshots
y cuentas reales no se incluyen en GitHub/PyPI.
