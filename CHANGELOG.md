# Changelog

All notable changes to 103KNN Neuromorphic packages will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.1-alpha.10] - 2026-12-21

### Fixed
- **EN:** Added `<IsPackable>true</IsPackable>` to `Core`, `Recurrent`, `Convolutional`, `Reservoir`, and `Tasks` `.csproj` files (previously uncommitted) so all 7 packages are packed and published together to `nuget.org`.
- **ES:** Se añadió `<IsPackable>true</IsPackable>` a los `.csproj` de `Core`, `Recurrent`, `Convolutional`, `Reservoir` y `Tasks` (antes sin comitear) para que los 7 paquetes se empaqueten y publiquen juntos en `nuget.org`.

## [1.0.1-alpha.9] - 2026-12-21

### Fixed
- **EN:** First automated release packing all 7 packages explicitly (`Core`, `Recurrent`, `Convolutional`, `Reservoir`, `Temporal`, `Tasks`, `Meta`) with `103KNN.*` enabled in `nuget.org` Trusted Publishing.
- **ES:** Primera release automatizada empaquetando explícitamente los 7 paquetes (`Core`, `Recurrent`, `Convolutional`, `Reservoir`, `Temporal`, `Tasks`, `Meta`) con `103KNN.*` habilitado en Trusted Publishing de `nuget.org`.

## [1.0.1-alpha.8] - 2026-12-21

### Fixed
- **EN:** Switched `.github/workflows/release.yml` to `dotnet pack 103KNN.slnx` so the new opt-in `103KNN.Temporal` package is packed and published automatically via Trusted Publishing (it was omitted in `v1.0.1-alpha.7`).
- **ES:** Se cambió `.github/workflows/release.yml` a `dotnet pack 103KNN.slnx` para que el nuevo paquete opt-in `103KNN.Temporal` se empaquete y publique automáticamente vía Trusted Publishing (se omitió en `v1.0.1-alpha.7`).

## [1.0.1-alpha.7] - 2026-12-21

### Added
- **Opt-in package `103KNN.Temporal`** (unified version via `Directory.Build.props`, `$(NeuromorphicPackageVersion)` = `1.0.1-alpha.6`):
  - Multi-scale lazy event network (`TemporalMultiTauNetwork`, `FrozenTemporalModel`, `TemporalStreamState`) with `K` log-spaced single-pole exponential compartments on layer 1 only (`K = 3` default: `τ = 0.05 / 0.25 / 1.25`, `K` configurable), per-synapse per-compartment weights (`w[in, hidden, K]`), unilateral firing, shared `Exp` fast-path in dense fanout, raw-logit cross-entropy + lazy Adam training (`lr = 0.003`), and `.103t` binary persistence.
  - **Why & evidence (synthetic exact Order+Gap `5-H-4`, `2400/1000`, 5 fresh seeds `11, 29, 47, 83, 131`)**:
    - Phase 1 confirmed `TrainEventsCrossEntropy + Lazy Adam (lr=0.003)` lifts the `H=64` base from `34.4 ± 4.2%` (`MSE+SGD`) to `51.7 ± 11.6%` (`p50 = 4.50 µs`, silence `0.0207 µs`).
    - Phase 2B verified exact `K=1` numerical equivalence vs `NeuromorphicEventNetwork` (`maxDiff = 5.96E-08`, `0` hidden-count diff) and `K=1` accuracy `49.6 ± 7.9%`.
    - Iso-parameter control (`1,284` params exact): `103KNN.Temporal K=3` (`H=64`, **`192` state floats — iso-parameter, NOT iso-state**) reaches **`70.5 ± 8.7%`** (`p50 = 6.90 µs`, silence `0.0189 µs`, shuffle `29.0%`) vs `Base H=128` (`128` state floats): `55.5 ± 17.5%` (`cap=32`, `7.86 µs`) / `58.6 ± 13.0%` (`cap=64`, `7.48 µs`).
    - Ablations confirmed per-synapse-per-compartment weights are essential (`K=4` factored `w_ij·a_jk`: `44.1%`) and unilateral firing outperforms recalibrated bilateral (`K=4` bilateral `th=0.25`: `27.5%`, saturated at `cap=32`).
  - **SHD Validation closure (`mini-batch=32`, `lr=1e-3`, 25 ep, seed 11, test untouched)**:
    - Online `batch=1` collapsed on long SHD sequences (`1,688.2` events/sample, `100 ms` bins): `Base CE+Adam H=64` fell to `4.48%`, `Temporal K=3 H=64` fell `29.55% → 20.05%`.
    - **`mini-batch=32` rescued the core base by `+51.1 pp`**: `Base CE+Adam H=64` (`K=1`, `tau=2.0s`, `46,164` params, `64` state floats) climbed to **`55.55%` @ ep 25** (still rising; timestamp shuffle **`6.56%`, −49.0 pp**; `p50 = 932.0 µs`, `200.0` hidden/sample, silence `0.0459 µs`), surpassing the `MSE+SGD` reference (`51.18%`).
    - **`Base CE+Adam H=188` iso-parameter (`135,568` params vs `135,764` Rival MLP, `tau=2.0s`, `mini-batch=32`, `lr=1e-3`, 5 seeds) PASSED both SHD Val and Official Test** *(disclosure: `shd_test` was seen in the failed 2b run; this test run was a single frozen evaluation at fixed epoch 12 with no tuning afterwards)*:
      - **Val (same speakers, fixed ep 12, no selection bias)**: **`64.38 ± 1.86%`** (`65.17 / 66.58 / 64.99 / 64.13 / 61.01`), paired `Δ = +1.95 ± 3.81 pp` vs Rival MLP (`62.43 ± 2.19%`: `60.64 / 61.68 / 63.03 / 60.39 / 66.40`), **wins `4/5` seeds**. Best-epoch checkpoint (`1..16`): **`67.00 ± 1.14%`**, `Δ = +4.57 ± 2.18 pp`, **wins `5/5`**.
      - **Official Test (new speakers, fixed ep 12, frozen)**: **`62.15 ± 2.24%`** (`64.44 / 65.19 / 60.73 / 60.78 / 59.58`), paired **`Δ = +9.99 ± 2.93 pp`** vs Rival MLP (`52.16 ± 0.80%`: `51.86 / 50.93 / 53.22 / 51.99 / 52.78`), **wins `5/5` seeds** (`+6.80` to `+14.27 pp`). 103KNN dropped only `−2.23 pp` Val→Test vs `−10.27 pp` for the Rival MLP.
      - **Test controls**: timestamp shuffle collapsed to **`7.36%`** avg (`6.85–7.73%`, **`−54.79 pp`**), silence **`0.0542 µs`** avg (`0.0488–0.0600 µs`). Honest dense-stream trade-off: `Hidden = 369.0–395.7 / 512`, `p50 = 1,327.1 µs` avg (`1,215.7–1,491.9 µs`, higher than a static dense matrix pass).
    - Reference **`Base CE+Adam H=64`** (`46,164` params, `50 ep`, seed 11): **`56.77%` @ ep 45** (shuffle `9.01%`, `p50 = 478.8 µs`, silence `0.0358 µs`).
    - **`Temporal K=3 H=64` did NOT beat `Base` on SHD**: with `tau=0.03/0.15/0.75s` (`135,764` params, `192` state floats) it peaked at `47.46%` @ ep 8 (`37.22%` @ ep 25, `−8.09 pp` vs `Base H=64`); extending the bank to include `tau=2.0s` (`tau=0.1/0.5/2.0s`, `WD=1e-4`) improved it to **`49.85%` @ ep 4** (`41.94%` @ ep 25, shuffle `9.26%`, `p50 = 770.8 µs`, silence `0.0339 µs`), still **`−5.70 pp` vs `Base H=64`**. `103KNN.Temporal` is therefore closed as **validated on synthetic iso-parameter only**.
- **Opt-in native mini-batch API in `NeuromorphicEventNetwork`** (`BeginMiniBatch`, `AccumulateEventsCrossEntropy`, `ApplyMiniBatchAdam`): added because `mini-batch=32` lifted `Base CE+Adam` on long SHD sequences from `4.48%` to `55.55%`. Zero overhead on frozen inference and existing APIs.
- **Resumen en español (`[Unreleased]`)**:
  - **Paquete opt-in `103KNN.Temporal`** (`K=3` por defecto, `tau=0,05/0,25/1,25`, pesos `w[in, hidden, K]`, disparo unilateral, `Exp` compartido en fanout denso, persistencia binaria `103T`). Validado en sintético Orden+Hueco iso-parámetro (`1.284` params, `192` floats de estado vs `128` en la base — **iso-parámetro, NO iso-estado**): **`70,5 ± 8,7%`** frente a `55,5 ± 17,5%` (`cap=32`) / `58,6 ± 13,0%` (`cap=64`). No supera a la base de un solo `τ` en SHD real (`47,46%` con `0,03/0,15/0,75 s`; `49,85%` con `0,1/0,5/2,0 s` + `WD=1e-4`).
  - **API opt-in de `mini-batch` nativo en `NeuromorphicEventNetwork`** (`BeginMiniBatch`, `AccumulateEventsCrossEntropy`, `ApplyMiniBatchAdam`) + flags de ablación (`useMembraneDecayForTrace`, `activityPenalty`).
  - **SHD (`Base CE+Adam H=188`, `135.568` params vs Rival MLP `135.764` params, `tau=2,0 s`, `mini-batch=32`, `lr=1e-3`, época fija 12, 5 semillas)** — *divulgación: `shd_test` fue visto en la corrida fallida de 2b; evaluación única congelada sin ajuste posterior*:
    - **Val (mismos hablantes):** Rival `62,43 ± 2,19%` | 103KNN **`64,38 ± 1,86%`** | `Δ = +1,95 ± 3,81 pp` | gana `4/5` (mejor época `67,00 ± 1,14%`, `5/5`).
    - **Test oficial (hablantes nuevos):** Rival `52,16 ± 0,80%` | 103KNN **`62,15 ± 2,24%`** | **`Δ = +9,99 ± 2,93 pp`** | gana `5/5` (`+6,80` a `+14,27 pp`).
    - **Controles:** shuffle en test `7,36%` (`−54,79 pp`), silencio `0,0542 µs`, `p50` en ráfaga densa `1.327,1 µs` (mayor que un paso denso estático de MLP).
  - **Harness reproducible:** `benchmarks/ShdBenchmark/` (sin datasets en git).
- **Optional ablation flags on `NeuromorphicEventNetwork.TrainEventsCrossEntropy`**: added backwards-compatible `useMembraneDecayForTrace = true` and `activityPenalty = 0f` defaults.

## [1.0.1-alpha.6] - 2026-12-15

### Added
- **Lazy Graded-Event Engine (`NeuromorphicEventNetwork`, `GradedEvent`, `EventMetrics`)**:
  - Persistent per-neuron lazy state (`Voltages`, `Thresholds`, `LastTimestamps`, `RefractoryUntil`) updated only on incoming events (`dt = t - t_last`), achieving `0.100 µs` silence cost (`0` hidden ops) and `0 B` heap allocations in `PredictEvents`.
  - **`TryDecideEarly`**: event-by-event early exit returning `eventsConsumed` and `decisionTime` once output margin exceeds threshold (`0 B` allocs).
  - **Activity budget & homeostasis**: `MaxHiddenEventsPerStep` + adaptive `ThresholdAdaptationRate` capping burst activity (`24.0` vs `54.5` mean / `64.0` p95 unbudgeted).
  - **`TrainEvents`**: surrogate-gradient training sharing the exact lazy forward semantics of `PredictEvents`.
  - **`AdaptOnline`**: 3-factor local plasticity (`pre × post × modulatory error`) with optional `EligibilityDecayRate` (`0 B` allocs after lazy trace initialization).
  - **`FrozenEventModel` + `EventStreamState` (`FreezeTemporal()`) & `.103e` binary persistence**: immutable shared temporal model separated from per-stream state (`Snapshot` / `Restore` / `Reset`), thread-safe across distinct streams, and direct `FrozenEventModel.LoadBinary` without instantiating a trainable network.
- **Event benchmark suite (`BenchmarkRunner -- --events`)**: synthetic silence/burst stream, margin sweep, 5-seed partial concept drift/retention, and identity ablations.

### Measured Trade-offs & Scope Notes
- **Synthetic validation scope**: All `alpha.6` event benchmarks were measured on synthetic streams and constructed/trained tasks; real-world neuromorphic event datasets (e.g. N-MNIST / DVS Gesture) have not yet been evaluated.
- **Adaptation trade-off (locality & retention vs step latency)**: Under 5-seed partial concept drift, eligibility traces buy **+4.0 points of stable-concept retention** (`95.5% → 99.5%`) for **+76% p50 latency** (`17.8 µs → 31.4 µs`). Per-sample `TrainEvents` retrain is **3.3× faster** (`9.5 µs` vs `31.4 µs`) with the same `99.5%` on the new concept, but forgets more (`84.5%` vs `99.5%` retention). Thus `AdaptOnline` is justified by locality and retention, not per-step speed.
- **Multi-stream RAM savings (`FreezeTemporal`)**: With 1 stream, `FrozenEventModel + EventStreamState` (`941.5 KiB` dense / `215.4 KiB` sparse) uses virtually the same RAM as `NeuromorphicEventNetwork` (`944.9 KiB` / `218.9 KiB`). RAM savings come from sharing one immutable `FrozenEventModel` across $N$ concurrent streams (~49% dense / ~45% sparse with 2 streams; ~88% dense / ~80% sparse with 10 streams).
- **Test suite**: All **87/87** unit tests pass in Release (`86/86` fast tests in `620 ms` + `HybridVsStrictGeneralizationTests` `1/1` in `1 m 41 s`).

---

## [1.0.1-alpha.5] - 2026-12-15

### Added
- **`FrozenNeuromorphicNetwork` (`net.Freeze()`)**: Immutable, inference-only compiled snapshot that clones only forward inference weights/CSR arrays and biases, removing training buffers (`AdamM/V`, `GradW`, `Maps`, `Neurons`, dense `ConnectedTargets`), read-locks, and per-call `Interlocked` global counters. Reduces retained heap array footprint by **6.0×–9.4×** (`940.9 KiB` vs `8,823.3 KiB` on Large dense; `214.9 KiB` vs `1,311.0 KiB` on Large 10%) with **0 B/inference** in both single-thread and concurrent execution.

### Changed
- **Single-accumulator `membrane` integrator (`ForwardFast`) & `nosort` + `fused` encoding**:
  - Removed redundant per-layer `SortSpikesInline` (`Array.Sort`) from `ForwardFast`, eliminating `64–192 B/inference` allocations (now **0 B/inference** across all tested configurations, including `>32` spikes per layer).
  - Fused `GlobalScale` input encoding into a single pass.
  - Replaced the dual `net` + `voltages` hidden-layer projections with a single temporally decayed `membrane` (`voltages`) accumulator driving both firing and propagated amplitude in both `TrainStep` and `Predict`.
  - **Semantic / migration note**: Because hidden-layer propagated amplitudes now include `MembraneDecay` directly, models trained and saved as `.103k` / `.json` in `alpha.4` or earlier may produce slightly different outputs (`initPred` `0.469023` → `0.473708` on the reference XOR check) and should be retrained or re-calibrated for `alpha.5`.

---

## [1.0.1-alpha.4] - 2026-12-14

### Added
- **Compact CSR v2 binary persistence (`.103k`)**: Stores sparse layers with `RowOffsets` + `ushort` `ColIndices` (falling back to `int32` for `InputDim > 65535`), optional `int8` quantization, Adam optimizer state round-trip (`SaveBinaryCheckpoint`), and structural validation (remaining-byte bounds checks, monotonic offsets, strictly increasing in-range `ColIndices`, trailing-byte rejection; no cryptographic checksum).
- **Batch inference API (`PredictBatch`)**: Pre-validated batch inference over `float[][]` with optional `maxDegreeOfParallelism` (`-1` multi-core, `1` sequential). `PredictBatch` does not mutate global `Last*` metrics.
- **Reproducible benchmark & diagnostic CLI (`BenchmarkRunner`)**: Added `--pareto`, `--batch-size`, and `--temporal` (real Mackey-Glass $\tau=17$, NARMA-10, and Delayed XOR with Persistence/Mean/Static MLP baselines).

### Changed
- **Per-neuron vectorized LIF integrator (`ForwardFast`)**: Reformulated hidden-layer temporal decay to evaluate `val * decay^(T - t_i)` once per presynaptic spike and accumulate `net`/`voltages` via `Vector<float>` SIMD (dense) or branchless CSR (sparse), replacing per-synapse `MathF.Exp` and `dt` branching. Hidden spike timestamps `times[j]` are now derived from end-of-window membrane excess (`timeWindow * threshold / max(v, threshold)`), which slightly alters STDP timing trajectories during training while preserving inference behavior.
- **Zero-allocation inference API**: Added `Predict(ReadOnlySpan<float> input, Span<float> destination)` overloads.
- **Centralized NuGet versioning**: Unified all 6 packages to `1.0.1-alpha.4` via `Directory.Build.props`.

### Known Limitations (Experimental)
- **Temporal benchmarks (`--temporal`) not yet closed**: NARMA-10 (`NRMSE > 1`) and Delayed XOR `d=14` (`~50%`) remain unsolved with current defaults/BPTT setup; Mackey-Glass 1-step (`Euler dt=1`) beats static MLP and Reservoir but does not beat Persistence (`9.15x` Persistence MSE); Reservoir temporal defaults/protocol require reconciliation.
- **Long generalization test suite**: `HybridVsStrictGeneralizationTests` is excluded from the fast CI/local test filter due to execution time.

---

## [1.0.1-alpha.3] - 2026-12-13

### Fixed
- **API hygiene & validation**: `stdpRate` default set to `0f` in feedforward `TrainStep`, added `NeuromorphicLossType` (`Mse`, `BinaryCrossEntropy`), protected `GetLayerActivations` against invalid/non-finite inputs and concurrent reads, unified `config: null` defaults with `new CognitiveConfig()`, and hardened JSON persistence (`InvalidDataException` on empty/missing connections).
- **Reservoir & Recurrent baseline fixes**: Fixed `NaN` in `TrainRidge` with default `lambda` and enabled recurrent hidden state memory (`ResetState` and `RecurrenceType` wiring).

---

## [1.0.1-alpha.2] - 2026-12-07

### Fixed
- **Full modular NuGet alignment**: Bumped all 6 packages (`Core`, `Recurrent`, `Convolutional`, `Reservoir`, `Tasks`, and `103KNN.Neuromorphic` meta-package) to `1.0.1-alpha.2` so all dependencies resolve cleanly together on NuGet.org
- **Symbol packages (`.snupkg`)**: Switched `<DebugType>` from `embedded` to `portable` across all 6 packages, resolving `NU5017` on `103KNN.Neuromorphic.Core`
- **Documentation & READMEs**: Added explicit experimental/alpha pre-release notices, `--prerelease` install commands, and `.NET 8.0 / 9.0 / 10.0` target alignment across root and package READMEs
- **Repository & CI**: Fixed `.gitignore` rule that excluded `103KNN.Neuromorphic.Meta/`, ignored temporary `nupkgs*/` folders, and updated `.github/workflows/ci.yml` to support `master`

---

## [1.0.1-alpha.1] - 2026-12-06

### Added
- **Modular package architecture**: Split monolithic library into 6 NuGet packages:
  - `103KNN.Neuromorphic.Core` - Feedforward SNN (TTFS, LIF, STDP, Surrogate-Gradient, Adam)
  - `103KNN.Neuromorphic.Recurrent` - Recurrent SNN with BPTT (truncated, surrogate gradients)
  - `103KNN.Neuromorphic.Convolutional` - Conv1D & Conv2D SNN (sparse, weight-sharing, STDP)
  - `103KNN.Neuromorphic.Reservoir` - LSM/ESN Reservoir Computing (Ridge Regression, RLS online)
  - `103KNN.Neuromorphic.Tasks` - 7 task-specific factories (Anomaly, Forecasting, KWS, Gesture, etc.)
  - `103KNN.Neuromorphic` (meta) - Installs all above
- **Multi-target framework**: net8.0, net9.0, net10.0
- **Training for Conv1D/Conv2D**: Surrogate-gradient backprop through sparse convolution with weight-sharing gradient accumulation
- **Reservoir online learning**: Recursive Least Squares (RLS) for streaming readout updates
- **Symbol packages** (.snupkg) with SourceLink for debugging
- **XML documentation** for IntelliSense
- **Deterministic builds** with ContinuousIntegrationBuild

### Known Limitations (Experimental)
- **Conv1D/Conv2D training**: Gradient accumulation on weight-sharing paths needs more validation on diverse architectures; STDP modulation in backprop is approximate
- **Reservoir spectral radius**: Power iteration estimation may be inaccurate for very large reservoirs (>5000 neurons)
- **Recurrent BPTT**: Truncation length fixed at construction; no adaptive truncation yet
- **STDP in Conv backprop**: Temporal modulation heuristics; not biologically validated
- **API stability**: Breaking changes possible in minor versions (1.0.x → 1.1.x) based on feedback
- **Numerical edge cases**: Very sparse inputs or extreme sparsity configs may produce NaN gradients

### Experimental Features
- Hybrid execution modes (`StrictSpiking` vs `Hybrid`) in all architectures
- STDP modulation during surrogate-gradient backprop (Conv, Recurrent)
- Online RLS readout updates in Reservoir (streaming/continual learning)
- Thread-local scratch buffers for parallel batch training

### Fixed
- PackageId collision resolved: legacy monolithic renamed to `103KNN.Neuromorphic.Legacy` (non-packable)
- Version unification across all 6 packages
- Multi-target framework support (net8.0;net9.0;net10.0)

---

## [1.0.0] - 2024-2025 (Legacy Monolithic)

### Added
- Initial neuromorphic engine: Feedforward SNN, TTFS, LIF, STDP, Surrogate-Gradient
- WPF Studio for architecture design, training, benchmarking
- 9-architecture comparator (Neuromorphic, Nowral, NewNow, LibQuid, FastTree, FastForest, MLP, ResNet, LSTM)
- Dataset loading (CSV/Parquet), Min/Max normalization, model persistence

---

## Release Process

### Versioning Strategy
- **Alpha** (`-alpha.N`): Internal validation, API flux expected
- **Beta** (`-beta.N`): Feature complete, API stabilizing, seeking feedback
- **RC** (`-rc.N`): Release candidate, only bug fixes
- **Stable** (`1.x.y`): SemVer guarantees, production-ready

### Pre-release Channel
Packages published with `-alpha`/`-beta`/`-rc` suffixes are **pre-release** on NuGet.
Consumers must opt-in: `dotnet add package 103KNN.Neuromorphic --prerelease`

### Support Policy
| Channel | Support |
|---------|---------|
| Alpha/Beta | Best effort, GitHub Issues only |
| RC | Critical bugs only |
| Stable (1.x) | Full support per licensing |