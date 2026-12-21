[Español](README.es.md) | **English**

# 103KNN.Temporal

Opt-in multi-scale lazy event network on top of `103KNN.Neuromorphic.Core` (`GradedEvent` API).

> **Research preview / honest scope:** No superiority claims are made against a distilled or event-aware MLP until iso-accuracy comparisons are executed against that rival. SHD validation is pending until the dataset is available locally.

## Design

- **First hidden layer only** uses `K` log-spaced single-pole exponential compartments (`K = 3` default, `K` configurable via `CreateLogSpacedLambdas`).
- **Per-synapse, per-compartment weights (`w[in, hidden, K]`)** so each neuron can bind different input channels to different timescales.
- **Zero timers, zero delay queues:** exact lazy decay on touch. In dense layer 1, `Exp(-dt * λ_k)` is computed once per incoming event and reused across the fanout when `dt` matches the shared previous event timestamp.
- **Unilateral firing** matching `NeuromorphicEventNetwork` (verified numerically exact at `K = 1`).
- **Raw-logit Cross-Entropy + Lazy Adam** (`TrainEventsCrossEntropy`), default `lr = 0.003`.
- **Immutable frozen inference** (`Freeze()` → `FrozenTemporalModel` + isolated `TemporalStreamState`) and versioned binary persistence (`103T` format: `SaveBinary` / `LoadBinary`).

## Parameter & State Memory Accounting

For a `I -> H -> O` network with `K` compartments on layer 1:
- **Trainable parameters:** `I * H * K + H + H * O + O`
  - Example (`5 -> 64 -> 4`, `K = 3`): `960 + 64 + 256 + 4 = 1,284` params.
  - Iso-parameter single-`τ` base (`5 -> 128 -> 4`, `K = 1`): `640 + 128 + 512 + 4 = 1,284` params.
- **Lazy hidden membrane state:** `H * K` floats per stream (plus `3 * H` floats for thresholds, refractory timestamps, and last timestamps).
  - Example (`H = 64, K = 3`): `192` compartment floats per stream (**iso-parameter, NOT iso-state**: the `H = 128` base uses `128` membrane floats vs `192` compartment floats for `K = 3`).
- **Training-only overhead:** Adam `m`/`v` and eligibility traces scale with `ParameterCount`. Frozen inference does not allocate those buffers.

## Verification Status

- **Synthetic iso-parameter (`5 -> H -> 4`, `1,284` params, 5 fresh seeds):** `103KNN.Temporal K=3` (`H=64`, `192` state floats — **iso-parameter, NOT iso-state**) reaches **`70.5 ± 8.7%`** (`p50 = 6.90 µs`, silence `0.0189 µs`, shuffle `29.0%`) vs `Base CE+Adam H=128` (`128` state floats): `55.5 ± 17.5%` (`cap=32`, `7.86 µs`) / `58.6 ± 13.0%` (`cap=64`, `7.48 µs`).
- **SHD Validation (NOT PASSED in current `tau=0.03/0.15/0.75s` config):** on full-duration `100 ms` binned SHD (`8,156` train+val, `1,688.2` events/sample, `mini-batch=32`, `lr=1e-3`, 25 ep, seed 11, test untouched):
  - `Base CE+Adam H=64` (`K=1`, `tau=2.0s`, `46,164` params, `64` state floats): **`55.55%` @ ep 25** (still rising, shuffle **`6.56%`**, `−49.0 pp`, `p50 = 932.0 µs`, `200.0` hidden/sample, silence `0.0459 µs`).
  - `Temporal K=3 H=64` (`tau=0.03/0.15/0.75s`, `135,764` params, `192` state floats): **`47.46%` @ ep 8** (overfit to `37.22%` by ep 25, shuffle `14.35%`, `−33.1 pp`, `p50 = 640.3 µs`, `236.6→328.9` hidden/sample, silence `0.0329 µs`).
  - `Temporal K=3 H=64` (`tau=0.1/0.5/2.0s`, `WD=1e-4`): **`49.85%` @ ep 4** (overfit to `41.94%` by ep 25, shuffle `9.26%`, `p50 = 770.8 µs`, silence `0.0339 µs`; **`−5.70 pp` vs `Base`**).
  - **Closure:** `103KNN.Temporal` is validated **on synthetic Order+Gap iso-parameter only** and does **not** beat the single-`τ` core base on real SHD. For comparison, the iso-parameter core `Base CE+Adam H=188` (`135,568` params, `tau=2.0s`, `mini-batch=32`, fixed epoch 12, 5 seeds) achieves **`64.38 ± 1.86%`** on Val (`4/5` wins vs Rival MLP `62.43 ± 2.19%`) and **`62.15 ± 2.24%`** on Official Test (`5/5` wins, **`Δ = +9.99 ± 2.93 pp`** vs Rival MLP `52.16 ± 0.80%`, shuffle `7.36%`), with silence `0.054 µs` and dense-burst `p50 = 1,327 µs`.
- **Unit tests:** exact `K=1` numerical equivalence vs `NeuromorphicEventNetwork` (`maxDiff < 1e-5`, `0` hidden-count diff), `Freeze`, silence (`0` SynOps / `0` hidden), and `SaveBinary`/`LoadBinary` round-trip.
