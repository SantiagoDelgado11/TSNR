# TSNR — Topological Spaces for Null-Space Representation

Prueba de concepto: reconstruir un campo vectorial `x` definido en las aristas
de una malla periódica (toro) a partir de medidas incompletas `y = A x`,
separando el espacio nulo de `A` con la descomposición de Hodge:

    x_hat = A^+ y + sum_{j in {g,c,h}} P_N Pi_j G_j(A^+ y)

`Pi_g`, `Pi_c`, `Pi_h` son los proyectores de Hodge (gradiente, rotacional,
armónico), `P_N` el proyector al espacio nulo de `A`, y `G_j` las cabezas de una
red con tronco compartido. Es el paso siguiente a
[GSNR](https://github.com/yromariogh/GSNR): de señales en los nodos de un grafo
a señales en las aristas de un complejo celular.

## Documentos

- [`docs/ESPECIFICACION.md`](docs/ESPECIFICACION.md): especificación original.
- [`docs/INFORME_MEJORAS.md`](docs/INFORME_MEJORAS.md): informe de 27 puntos a mejorar.
- [`docs/PLAN_MEJORAS.md`](docs/PLAN_MEJORAS.md): plan por fases y decisiones tomadas.

## Instalación

El entorno debe tener ya PyTorch (con CUDA si se va a usar la GPU); el paquete
se instala sin tocar las dependencias:

    pip install -e . --no-deps

Probado con Python 3.14, torch 2.11 (cu128), numpy 2.4, pyyaml 6.0,
matplotlib 3.11 y pytest 9.2.

## Tests

    python -m pytest

Los tests de datos necesitan CIFAR-10 en `datasets/` (se descarga solo la
primera vez que se usa `tsnr.data.cifar`).
