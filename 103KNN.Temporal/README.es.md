**Español** | [English](README.md)

# 103KNN.Temporal

Red de eventos perezosa multi-escala opt-in construida sobre `103KNN.Neuromorphic.Core` (API `GradedEvent`).

> **Vista previa de investigación / alcance honesto:** No se afirma superioridad frente a una MLP destilada o consciente de eventos hasta comparar a iso-precisión contra ese rival.

## Diseño

- **Solo la primera capa oculta** usa `K` compartimentos exponenciales unipolares log-espaciados (`K = 3` por defecto, `K` configurable vía `CreateLogSpacedLambdas`).
- **Pesos por sinapsis y por compartimento (`w[in, hidden, K]`)** para que cada neurona pueda asociar distintos canales de entrada a distintas escalas temporales.
- **Cero temporizadores, cero colas de retardo:** decaimiento perezoso exacto al tocar. En la capa 1 densa, `Exp(-dt * λ_k)` se calcula una vez por evento entrante y se reusa en todo el fanout cuando `dt` coincide con el timestamp del evento anterior compartido.
- **Disparo unilateral** igual al de `NeuromorphicEventNetwork` (verificado numéricamente exacto en `K = 1`).
- **Entropía cruzada en logits crudos + Adam perezoso** (`TrainEventsCrossEntropy`), `lr = 0,003` por defecto.
- **Inferencia congelada inmutable** (`Freeze()` → `FrozenTemporalModel` + `TemporalStreamState` aislado por stream) y persistencia binaria versionada (`103T`: `SaveBinary` / `LoadBinary`).

## Conteo de parámetros y memoria de estado

Para una red `I -> H -> O` con `K` compartimentos en la capa 1:
- **Parámetros entrenables:** `I * H * K + H + H * O + O`
  - Ejemplo (`5 -> 64 -> 4`, `K = 3`): `960 + 64 + 256 + 4 = 1.284` params.
  - Base iso-parámetro de un solo `τ` (`5 -> 128 -> 4`, `K = 1`): `640 + 128 + 512 + 4 = 1.284` params.
- **Estado de membrana oculta perezoso:** `H * K` floats por stream (más `3 * H` floats para umbrales, refractario y últimos timestamps).
  - Ejemplo (`H = 64, K = 3`): `192` floats de compartimento por stream (**iso-parámetro, NO iso-estado**: la base `H = 128` usa `128` floats de membrana frente a `192` floats de compartimento en `K = 3`).
- **Coste exclusivo de entrenamiento:** `m`/`v` de Adam y trazas de elegibilidad escalan con `ParameterCount`. La inferencia congelada no asigna esos buffers.

## Estado de verificación

- **Sintético iso-parámetro (`5 -> H -> 4`, `1.284` params, 5 semillas frescas):** `103KNN.Temporal K=3` (`H=64`, `192` floats de estado — **iso-parámetro, NO iso-estado**) alcanza **`70,5 ± 8,7%`** (`p50 = 6,90 µs`, silencio `0,0189 µs`, shuffle `29,0%`) frente a `Base CE+Adam H=128` (`128` floats de estado): `55,5 ± 17,5%` (`cap=32`, `7,86 µs`) / `58,6 ± 13,0%` (`cap=64`, `7,48 µs`).
- **Validación SHD (NO PASA en su configuración `tau=0,03/0,15/0,75 s`):** sobre SHD completo en bins de `100 ms` (`8.156` train+val, `1.688,2` eventos/muestra, `mini-batch=32`, `lr=1e-3`, 25 ep, semilla 11):
  - `Base CE+Adam H=64` (`K=1`, `tau=2,0 s`, `46.164` params, `64` floats): **`55,55%` @ ep 25** (sigue subiendo, shuffle **`6,56%`**, `−49,0 pp`, `p50 = 932,0 µs`, `200,0` ocultos/muestra, silencio `0,0459 µs`).
  - `Temporal K=3 H=64` (`tau=0,03/0,15/0,75 s`, `135.764` params, `192` floats): **`47,46%` @ ep 8** (sobreajusta a `37,22%` en ep 25, shuffle `14,35%`, `−33,1 pp`, `p50 = 640,3 µs`, `236,6→328,9` ocultos/muestra, silencio `0,0329 µs`).
  - `Temporal K=3 H=64` (`tau=0,1/0,5/2,0 s`, `WD=1e-4`): **`49,85%` @ ep 4** (sobreajusta a `41,94%` en ep 25, shuffle `9,26%`, `p50 = 770,8 µs`, silencio `0,0339 µs`; **`−5,70 pp` frente a `Base`**).
  - **Cierre:** `103KNN.Temporal` queda validado **solo en Orden+Hueco sintético iso-parámetro** y **no** supera a la base de un solo `τ` en SHD real. Como referencia, la base iso-parámetro `Base CE+Adam H=188` (`135.568` params, `tau=2,0 s`, `mini-batch=32`, época fija 12, 5 semillas) logra **`64,38 ± 1,86%`** en Val (`4/5` frente al Rival MLP `62,43 ± 2,19%`) y **`62,15 ± 2,24%`** en Test oficial (`5/5`, **`Δ = +9,99 ± 2,93 pp`** frente al Rival MLP `52,16 ± 0,80%`, shuffle `7,36%`), con silencio `0,054 µs` y `p50 = 1.327 µs` en ráfaga densa.
- **Tests unitarios:** equivalencia numérica exacta `K=1` frente a `NeuromorphicEventNetwork` (`maxDiff < 1e-5`, `0` dif. de eventos ocultos), `Freeze`, silencio (`0` SynOps / `0` ocultos) y round-trip `SaveBinary`/`LoadBinary`.
