# Publicar 0.1.10.1.post6

La rama preparada parte de v0.1.10. No reemplaza la rama local 0.1.24 ni las
corridas anteriores. Se instala con versión exacta.

Antes de publicar: tests, wheel/sdist, twine check, importación instalada,
notebooks sin outputs privados y verificación del manifiesto del bundle.
El bundle privado se distribuye aparte del código público.

Para una publicación autorizada:

    git push origin codex/0110-ada-run-all
    git tag v0.1.10.1.post6
    git push origin v0.1.10.1.post6

Crear una release de GitHub desde el tag con notas y paquetes revisados.
El workflow PyPI comprueba tag/versión, corre tests y usa Trusted Publishing
del entorno pypi. No se insertan tokens en notebooks.
La preparación local no significa que GitHub/PyPI ya se hayan actualizado
ni que se haya ejecutado una corrida de datos reales en ADA.
