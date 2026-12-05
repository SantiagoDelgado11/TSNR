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

## Uso

    python -m tsnr.data.cifar                      # descarga CIFAR-10 en datasets/
    python -m tsnr.diagnostics --n 16              # acoplamiento entre P_N y los proyectores de Hodge
    python coverage.py                             # curva de cobertura de la línea base GSNR (elige p)

    python train.py --config configs/T2.yaml       # una corrida (10 000 pasos, lote 32, 32 canales)
    python train.py --config configs/B1.yaml --set data.kind=coupled train.seed=1 data.n_train=1000
    python train.py --config configs/T2.yaml --resume   # continúa una corrida interrumpida

    python experiments.py --grid main --workers 4      # tabla principal (117 corridas, reanudable)
    python experiments.py --grid robust --workers 4    # otras máscaras, densidad variable y ruido
    python eval.py                                 # tabla final sobre test, curvas y ejemplos

Métodos (`method`): `B0` = `A^+ y`; `B1` = red de espacio nulo; `B2` = B1 con
proyección solenoidal solo en inferencia; `B3` = B1 entrenada con la proyección;
`T1` = TSNR con cabezas c y h; `T2` = TSNR con cabezas g, c y h; `G` = línea base
GSNR (predice los coeficientes de los modos nulos suaves). Todos los métodos
entrenados usan el mismo tronco y el mismo número de parámetros.

Conjuntos (`data.kind`): `sol` (a) solenoidal, `coupled` (b) mixto acoplado,
`indep` (c) mixto independiente. Particiones: 45 000 de entrenamiento, 5 000 de
validación (elige el mejor modelo) y 10 000 de test (solo `eval.py`).

Cada corrida se guarda en `results/runs/<nombre>/` con su configuración, el
mejor modelo por validación (`best.pt`), el historial, las curvas y un resumen;
el nombre lleva método, conjunto, tamaño, muestras, ancho, relleno, máscara y
semilla. Las tablas y figuras finales van a `docs/resultados/`.
