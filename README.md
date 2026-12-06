# TSNR — Topological Spaces for Null-Space Representation

Prueba de concepto: reconstruir un campo vectorial `x` definido en las aristas
de una malla periódica (toro) a partir de medidas incompletas `y = A x + w`,
separando el espacio nulo de `A` con la descomposición de Hodge:

    x_hat = A^+ y + sum_{j in {g,c,h}} P_N Pi_j G_j(A^T y)

`Pi_g`, `Pi_c`, `Pi_h` son los proyectores de Hodge (gradiente, rotacional,
armónico), `P_N` el proyector al espacio nulo de `A`, y `G_j` las cabezas de una
red con tronco compartido. Es el paso siguiente a
[GSNR](https://github.com/yromariogh/GSNR): de señales en los nodos de un grafo
a señales en las aristas de un complejo celular.

El **modelo directo** y la **red** son los de GSNR; la **resolución del problema
inverso** es la de TSNR (ver [Referencia GSNR](#referencia-gsnr)).

## Documentos

- [`docs/ESPECIFICACION.md`](docs/ESPECIFICACION.md): especificación original.
- [`docs/INFORME_MEJORAS.md`](docs/INFORME_MEJORAS.md): informe de 27 puntos a mejorar.
- [`docs/PLAN_MEJORAS.md`](docs/PLAN_MEJORAS.md): plan por fases y decisiones tomadas.

## Instalación

El entorno debe tener ya PyTorch (con CUDA si se va a usar la GPU); el paquete
se instala sin tocar las dependencias:

    pip install -e . --no-deps

Además de PyTorch hacen falta `numpy`, `pyyaml`, `matplotlib` y `tqdm` (la
barra de progreso), y `pytest` para los tests. Probado con Python 3.14, torch
2.11 (cu128), numpy 2.4, pyyaml 6.0, matplotlib 3.11, tqdm 4.70 y pytest 9.2.

## Tests

    python -m pytest

Los tests de datos necesitan CIFAR-10 en `datasets/` (se descarga solo la
primera vez que se usa `tsnr.data.cifar`).

## Uso

    python -m tsnr.data.cifar                      # descarga CIFAR-10 en datasets/
    python -m tsnr.diagnostics --n 16              # acoplamiento entre P_N y Hodge (super-resolución)
    python -m tsnr.diagnostics --operator mosaic   # ... o cs, blur, kspace, points
    python coverage.py                             # cobertura de la S de GSNR con la super-resolución (elige p)
    python coverage.py --set operator.type=cs      # ... con otro operador

    python train.py --config configs/T2.yaml       # una corrida (10 000 pasos, lote 32, 64 canales)
    python train.py --config configs/B1.yaml --set data.kind=coupled train.seed=1 data.n_train=1000
    python train.py --config configs/T2.yaml --set operator.type=mosaic
    python train.py --config configs/T2.yaml --set operator.type=blur operator.noise_std=0.05 operator.rcond=0.1
    python train.py --config configs/T2.yaml --resume   # continúa una corrida interrumpida

    python experiments.py --grid main --workers 2      # GSNR y TSNR, super-resolución x4 (54 corridas)
    python experiments.py --grid forward --workers 2   # GSNR y TSNR, mosaico y Hadamard (24)
    python experiments.py --grid blur --workers 2      # GSNR y TSNR, desenfoque con ruido (24)
    python experiments.py --grid forward --seeds 0 1 2 3 4   # con cinco semillas (40)
    python experiments.py --grid main --methods all    # la tabla completa, con B1, B3 y T1 (117)
    python eval.py                                 # GSNR frente a TSNR sobre test: tablas, curvas e imágenes
    python eval.py --methods all                   # ... con todos los métodos (B1, B2, B3, T1)

`eval.py` compara por defecto GSNR (`G`) con TSNR (`T2`, la ec. 2 con las tres
cabezas), más `A⁺y` como referencia sin red; los demás métodos entrenados son
variantes para aislar qué aporta cada pieza y entran con `--methods all`
(igual que `experiments.py` entrena por defecto solo esos dos). Deja en
`docs/resultados/`:

- `tabla_test.md`: NRMSE, PSNR, SSIM y el resto de métricas (media ±
  desviación entre semillas) y la diferencia TSNR − GSNR pareada por semilla,
  con su veredicto: en cuántas semillas gana TSNR, el intervalo de confianza
  del 95 % de la diferencia media de NRMSE (t de Student) y «TSNR mejor»,
  «GSNR mejor» o «no se distinguen» según el intervalo deje fuera el cero o
  no. Con tres semillas el intervalo mide 2,5 desviaciones a cada lado; con
  cinco, 1,2 (`experiments.py --seeds 0 1 2 3 4` entrena solo las que falten);
- `imagenes_<conjunto>.png`: la imagen de CIFAR-10 y la que se recupera de
  cada reconstrucción. El campo es `u = rot(ψ) + grad(φ)` con ψ la luminancia
  y φ la croma de la imagen, así que de un campo reconstruido se despejan otra
  vez ψ y φ y se enseñan como imagen, con su PSNR y su SSIM. Despejar el
  potencial pesa más las frecuencias bajas: el error fino del campo se nota
  menos ahí que en la figura siguiente;
- `comparacion_<conjunto>.png`: las dos componentes del campo, original y
  reconstrucciones, con el PSNR y el SSIM del campo;
- `curvas_<conjunto>.png` y `ejemplos_<conjunto>_*.png` (rotacional y
  divergencia del campo).

El PSNR y el SSIM toman
las dos componentes del campo como canales y, como rango, el del campo
verdadero de cada muestra (max − min), porque un campo no tiene un máximo
fijo como una imagen en [0, 1]; el SSIM usa la ventana gaussiana estándar de
11 × 11 sobre ventanas completas (definiciones en `tsnr/metrics.py`).

Las rejillas son reanudables: se puede repetir el comando hasta completarlas.
`train.py` enseña una barra con los pasos y la última validación;
`experiments.py`, una barra que cuenta corridas terminadas (el detalle de cada
una queda en `results/logs/`).
Para repetir una con el operador y la red anteriores (espacio k, relleno
periódico): `--extra operator.type=kspace model.padding=circular model.input=pinv
model.base_channel=32`.

Modelo directo (`operator.type`), `y = A x + w` con ruido blanco de desviación
`operator.noise_std` en las medidas:

| tipo | operador | claves | ¿conmuta con Hodge? |
|---|---|---|---|
| `sr` (por defecto) | super-resolución: media (o esquina) de cada bloque | `factor`, `sr_mode` | no |
| `mosaic` | una arista por sitio en tablero (demosaicing) | — | no |
| `cs` | primeras filas de Hadamard (compressed sensing) | `cs_ratio` | no |
| `blur` | desenfoque gaussiano periódico, el de `predict_sx.py`; sin espacio nulo exacto | `sigma`, `rcond` | sí |
| `kspace` | submuestreo en espacio k, el operador original de TSNR | `fraction`, `mask`, `mask_seed` | sí |
| `points` | aristas al azar | `fraction`, `mask_seed` | no |

Red (`model`): `base_channel` (64), `padding` (`zeros`, o `circular` para que
la red sea equivariante en el toro) e `input` (`adjoint` = `A^T y`, o `pinv` =
`A^+ y`).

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
el nombre lleva método, conjunto, tamaño, muestras, ancho, relleno, operador y
semilla. Las tablas y figuras finales van a `docs/resultados/`; `eval.py`
separa las corridas por operador y por red, así que las anteriores (espacio k,
32 canales, relleno periódico) siguen leyéndose y no se mezclan con las nuevas.

## Referencia GSNR

Del código de GSNR (`predict_sx.py`, `other_models.py`, `utils_sr.py`,
`SPC_UTILS_PredCov.py`, y `BlurFFT` de deepinv) se toma:

- **Modelo directo** `y = H x + w`, con el ruido en las medidas, y sus
  operadores: desenfoque gaussiano (`gaussian_blur(sigma)` con convolución
  circular), super-resolución por media de bloques, mosaico y Hadamard de
  Sylvester al 10 %. Cada uno se aplica por separado a las dos componentes del
  campo. `tests/test_blur.py` comprueba el desenfoque contra la matriz densa
  construida desde la definición y, con `GSNR_DIR=<carpeta de GSNR>`, contra la
  `Deblur_A_matrix_32_sigma_1.pt` que guarda GSNR (coinciden hasta 8e-8, la
  precisión de float32).
- **Red**: `UNetLeon(n_channels, base_channel=64)` tal cual (4 niveles, relleno
  de ceros, `MaxPool`, sobremuestreo por vecino más cercano, sin normalización),
  con los mismos nombres de parámetros. Solo cambia la última 1x1: saca 6
  canales (las tres cabezas) en vez de 2, 7 782 662 parámetros.
- **Entrada**: la retroproyección `x0 = H^T y`, como `spc_h.A_adjoint(y)`.
- **Entrenamiento**: Adam, tasa 1e-3, lote 32.
- **Línea base `G`**: su S, los `p` modos más suaves de `T = P_N L P_N`.

De TSNR se mantiene cómo se resuelve el problema inverso: la reconstrucción
`x_hat = A^+ y + sum_j P_N Pi_j G_j(x0)` en un solo paso (GSNR usa S dentro de
un algoritmo plug-and-play), las cabezas por modo de Hodge, la pérdida por
componente en el espacio nulo y la comparación B0-B3 / T1-T2 / G. También los
datos (campos de CIFAR-10 a 32 x 32) y el presupuesto (10 000 pasos, coseno).

Decisiones que hubo que tomar al juntar las dos cosas:

- **El desenfoque no tiene espacio nulo exacto.** Con `sigma = 1` la matriz de
  GSNR es invertible (su menor valor singular es 2e-4); su «espacio nulo» sale
  del umbral por defecto de `torch.linalg.pinv`. Aquí el corte es explícito:
  `A^+` es la SVD truncada en `operator.rcond` (0.05 por defecto: se miden el
  48 % de las frecuencias) y `P_N` son las frecuencias descartadas. Como es una
  máscara de Fourier igual en las dos componentes, conmuta con Hodge. Dos
  consecuencias: `A x_hat - y = A P_N (red - x)` ya no es cero, solo queda por
  debajo del corte; y `A^+` amplifica el ruido de las medidas hasta `1 / rcond`,
  y la ec. 2 no lo corrige (ver «Qué operador para qué tabla»).
- **Hadamard se normaliza** por `1 / sqrt(n)` (GSNR usa entradas ±1) para que
  `A A^T = I` y el ruido tenga la misma escala que en los demás operadores.
- **Relleno**: GSNR usa ceros; los campos viven en un toro y el desenfoque es
  periódico, así que `model.padding=circular` es la alternativa natural. El
  valor por defecto es el de GSNR.
- **La S del mosaico es todo el espacio nulo.** Los 4 vecinos de una arista no
  observada están todos observados, así que `P_N L P_N = 4 P_N`: un solo
  autovalor, y para cualquier `p` entran todos los modos. Con ese operador `G`
  no restringe nada (haría falta un grafo de 8 vecinos, que GSNR también tiene).

## Qué operador para qué tabla

La ec. 2 presupone un espacio nulo de verdad: información que las medidas no
tienen y que solo puede venir del conocimiento previo.

- **Tabla principal: super-resolución x4.** Espacio nulo exacto (`A x_hat = y`
  a precisión de máquina) y no conmuta con Hodge, que es donde las cabezas por
  modo pueden distinguirse de una red de espacio nulo sin estructura. Con un
  operador compatible, T2 y B1 son casi la misma función: solo cambia la última
  1x1. Sobre validación, el espacio nulo lleva el 77 % de la energía en (a) y el
  75 % en (b) y (c), y con `gsnr.p = 0.6` la S de la línea base cubre el 92-94 %
  de esa energía (`docs/resultados/cobertura_sr4.png`).
- **Mosaico y Hadamard** (rejilla `forward`): también con espacio nulo exacto.
- **Desenfoque: solo con ruido, y como tabla secundaria.** Sin ruido no hay
  nada que rellenar: lo que la SVD truncada descarta sigue en las medidas y un
  filtro inverso lo recupera entero (el NRMSE de `A^+ y` en (a) baja de 0.336
  a 0 al bajar el corte de 0.05 a 0). Una red que ve `A^T y` aprende sobre todo
  a deshacer el desenfoque: quitándole esas frecuencias de la entrada, su NRMSE
  en la parte nula pasa de 0.51 a 0.83 (3 000 pasos). Con ruido 0.05 lo que
  queda por debajo se pierde de verdad, pero entonces `A^+` amplifica el ruido
  de la parte medida y la ec. 2 no lo corrige. La rejilla `blur` usa dos cortes
  para ver ese reparto, y `eval.py` añade la fila **W**, el filtro de Wiener
  con el espectro cruzado del entrenamiento (`tsnr/spectral/wiener.py`): es lo
  que se consigue sin red, y la referencia que hay que superar.

  | corte | ruido amplificado | parte descartada | `A^+ y` | Wiener |
  |---|---|---|---|---|
  | 0.05 | 0.28 | 0.34 | 0.44 | 0.35 |
  | 0.1 | 0.14 | 0.44 | 0.46 | 0.35 |

  (NRMSE sobre validación de (a), ruido 0.05.)

Coste con la red de GSNR en una RTX 5050 de 8 GB: unos 35 pasos por segundo
(5 minutos por corrida de 10 000 pasos) y cerca de 1,3 GB de GPU por proceso.
