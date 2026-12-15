# Changelog

All notable changes to 103KNN Neuromorphic packages will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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