# Changelog

All notable changes to 103KNN Neuromorphic packages will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.1-alpha.4] - 2026-12-13

### Changed
- **Per-neuron vectorized LIF integrator (`ForwardFast`)**: Reformulated hidden-layer temporal decay to evaluate `val * decay^(T - t_i)` once per presynaptic spike and accumulate `net`/`voltages` via `Vector<float>` SIMD (dense) or branchless CSR (sparse), replacing per-synapse `MathF.Exp` and `dt` branching. Hidden spike timestamps `times[j]` are now derived from end-of-window membrane excess (`timeWindow * threshold / max(v, threshold)`), which slightly alters STDP timing trajectories during training while preserving inference behavior.
- **Compact CSR sparse storage & binary persistence (`.103k`)**: Sparse layers now allocate `RawWeights`, `AdamM`, `AdamV`, and `GradW` sized strictly to `ActiveConnectionCount`; added `SaveBinary`, `SaveBinaryCheckpoint`, and `LoadBinary` (with optional `int8` quantization).
- **Zero-allocation inference API**: Added `Predict(ReadOnlySpan<float> input, Span<float> destination)` overloads.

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