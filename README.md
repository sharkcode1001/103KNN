[Español](README.es.md) | **English**

# 103KNN Neural Studio

![NuGet Version](https://img.shields.io/nuget/vpre/103KNN.Neuromorphic?label=NuGet%20Pre-release)
![NuGet Downloads](https://img.shields.io/nuget/dt/103KNN.Neuromorphic)
![License](https://img.shields.io/badge/license-GPLv3%20%2F%20Commercial-blue)
![.NET](https://img.shields.io/badge/.NET-8.0%20%7C%209.0%20%7C%2010.0-purple)

**A native .NET 10 Neuromorphic Computing & Multi-Architecture Neural Network Studio.**

`103KNN` combines a **100% pure C# event-driven Spiking Neural Network (SNN) engine** (`103KNN.Neuromorphic`) with an interactive WPF studio for designing sparse topologies, training models on CSV/Parquet datasets, and benchmarking neuromorphic architectures side-by-side against `TorchSharp`-based static, dynamic, and liquid neural networks.

---

> ⚠️ **EXPERIMENTAL PHASE / ALPHA PRE-RELEASE (`1.0.1-alpha.10`)**
>
> **This project and the `103KNN.Neuromorphic.*` / `103KNN.Temporal` NuGet packages are currently in an experimental phase (pre-release `1.0.1-alpha.10`).**
> They implement novel neuromorphic architectures under active development.
>
> - **API Stability**: Breaking changes may occur in minor versions (`1.0.x` → `1.1.x`)
> - **Numerical Validation**: Core algorithms benchmarked; edge cases may exist
> - **Production Use**: Recommended for research, prototyping, and non-critical systems
> - **Known Limitations**: See [CHANGELOG.md](CHANGELOG.md#known-limitations-experimental) and [GitHub Issues](https://github.com/sharkcode1001/103KNN/issues)
>
> Install pre-release: `dotnet add package 103KNN.Neuromorphic --prerelease`

---

## Key Highlights

- **Pure C# Neuromorphic Engine (`103KNN.Neuromorphic`):**
  - Zero third-party dependencies — runs natively on CPU without Python or `libtorch`.
  - **Time-to-First-Spike (TTFS)** temporal encoding & **Leaky Integrate-and-Fire (LIF)** neurons.
  - Hybrid **Surrogate-Gradient + Causal STDP + Adam** learning rule.
  - **Sparse Adjacency & Multi-Core CPU Parallelism** (`Parallel.For` with thread-local scratchpads), eliminating dense matrix overhead and native FFI marshaling.
- **Interactive Architecture Designer:**
  - Visual topology canvas with smooth Bezier connections; click any two adjacent neurons to enable or disable individual synapses.
  - Customize layer structure, activation functions (`ReLU`, `Sigmoid`, `LeakyReLU`), learning rate, batch size, optimizer (`Adam`, `SGD`, `RMSprop`), and STDP rate.
- **Multi-Architecture Trainer & Live Evaluation:**
  - Supports **9 architectures** in one unified workflow: **103KNN Neuromorphic**, **Nowral (Static)**, **NewNow (Dynamic)**, **LibQuid (Liquid ODE)**, **FastTree (GBDT)**, **FastForest (Random Forest)**, **Standard MLP (PyTorch)**, **ResNet-Tabular (Skip)**, and **LSTM (Recurrent)**.
  - Real-time MSE convergence chart, CSV & Parquet data loaders with automatic Min-Max normalization/denormalization, model persistence (`.json` / `.weights.bin`), and live manual inference.
- **Side-by-Side Architecture Comparator:**
  - Evaluates multiple architectures on the exact same topology and dataset, measuring **Final MSE**, **Epochs**, **Total Training Time**, **ms/Epoch**, **Single-Sample Inference Latency (µs/sample)**, and **Ops / Spikes per sample**.
- **Modern Bilingual UI & Local HTTP API:**
  - Instant **Light / Dark Theme** toggle and **English / Spanish** switcher.
  - Built-in local HTTP API (`http://localhost:5000/`) for remote design, training control, progress polling, and prediction (`/status`, `/design`, `/build`, `/train/start`, `/train/load-data`, `/train/execute`, `/train/progress`, `/train/stop`, `/predict`).

---

## Measured Benchmarks (`1.0.1-alpha.6` – `1.0.1-alpha.10`)

### 0. Real-Data Audio Benchmark: Spiking Heidelberg Digits (SHD, 5 Seeds, Frozen Epoch 12)

> "At iso-parameters, 103KNN outperforms the multi-tau kernel MLP on SHD: +2 pp on validation and +10 pp with new speakers, nearly free silence; dense-burst latency is still higher."

Reproducible harness: [`benchmarks/ShdBenchmark`](benchmarks/ShdBenchmark/README.md) (`100 ms` full-duration binning, `mini-batch = 32`, `lr = 1e-3`, `tau = 2.0 s`, fixed epoch `12`).  
**Disclosure:** `shd_test` was previously seen in the failed 2b run; this test run was a single frozen evaluation with no post-test tuning.

- `103KNN Base CE+Adam H=188`: `135,568` params (`700 → 188 → 20`), `188` state floats.
- `Rival MLP`: `135,764` params (`2100 → 64 → 20`) on 3-`τ` exponential-weighted channel counts (`τ = 0.03 / 0.15 / 0.75 s`).

| Seed | Rival Val % | 103KNN Val % | Δ Val | Rival Test % | 103KNN Test % | Δ Test | Test Shuf % | p50 (µs) | Sil (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 60.64 | 65.17 | +4.54 | 51.86 | 64.44 | +12.59 | 7.60 | 1,491.9 | 0.0580 |
| 29 | 61.68 | 66.58 | +4.90 | 50.93 | 65.19 | +14.27 | 7.33 | 1,215.7 | 0.0503 |
| 47 | 63.03 | 64.99 | +1.96 | 53.22 | 60.73 | +7.51 | 7.73 | 1,220.6 | 0.0488 |
| 83 | 60.39 | 64.13 | +3.74 | 51.99 | 60.78 | +8.79 | 7.29 | 1,226.3 | 0.0540 |
| 131 | 66.40 | 61.01 | −5.40 | 52.78 | 59.58 | +6.80 | 6.85 | 1,480.9 | 0.0600 |

- **Val (same speakers, fixed ep 12):** Rival `62.43 ± 2.19%` | 103KNN `64.38 ± 1.86%` | `Δ = +1.95 ± 3.81 pp` | Wins `4/5`.
- **Official Test (new speakers, fixed ep 12):** Rival `52.16 ± 0.80%` | 103KNN `62.15 ± 2.24%` | `Δ = +9.99 ± 2.93 pp` | Wins `5/5`.
- **Controls:** test timestamp shuffle `7.36%` (`−54.79 pp`), silence `0.0542 µs` (`0` hidden ops), dense-burst `p50 = 1,327.1 µs` (higher than a static dense MLP pass).

---

Reproducible C# benchmarks in `benchmarks/BenchmarkRunner` (`dotnet run -c Release --project benchmarks/BenchmarkRunner -- --pareto`, `--batch-size`, and `--events`), run on **Windows x64 (.NET 10.0, 8 logical CPU cores)**.

### 1. Large Crossover (`784-256-128-10`, Single-Thread Interleaved A/B/A/B, `0 B/infer` across all rows)

Synthetic regression (`70/15/15` split, shared seeds `103, 202, 307`, validation-tuned LR over `[0.002, 0.005, 0.01]`, `C#` pure SIMD/CSR MLP baselines; `Frozen` calls `FrozenNeuromorphicNetwork.Predict` without locks or training buffers):

| Input Sparsity | Architecture | Test MSE (mean ± std) | Eff. SynOps | LIF Fired | Model KB | B=1 Med (µs) | B=1 p95 (µs) |
|---|---|---:|---:|---:|---:|---:|---:|
| **0% (Dense)** | C# SIMD MLP (100%) | 0.00061 ± 0.00001 | 235,146 | - | 918.5 | 82.40 | 159.70 |
| **0% (Dense)** | C# CSR MLP (10%) | 0.00056 ± 0.00001 | 24,234 | - | 189.3 | 51.30 | 67.40 |
| **0% (Dense)** | 103KNN Hybrid (100%) | 0.00054 ± 0.00003 | 234,740 | 37 | 918.6 | 107.60 | 153.50 |
| **0% (Dense)** | 103KNN Frozen Hybrid (10%) | 0.00054 ± 0.00002 | 23,839 | 142 | **142.9** | **45.00** | **62.90** |
| **50% Sparse** | C# SIMD MLP (100%) | 0.00275 ± 0.00010 | 235,146 | - | 918.5 | 82.60 | 149.40 |
| **50% Sparse** | C# CSR MLP (10%) | 0.00278 ± 0.00001 | 24,234 | - | 189.3 | 51.60 | 78.40 |
| **50% Sparse** | 103KNN Hybrid (100%) | 0.00274 ± 0.00006 | 134,281 | 58 | 918.6 | 70.70 | 112.30 |
| **50% Sparse** | 103KNN Frozen Hybrid (100%) | 0.00274 ± 0.00006 | 134,281 | 58 | 918.6 | 56.20 | 92.80 |
| **50% Sparse** | 103KNN Frozen Hybrid (10%) | 0.00286 ± 0.00002 | 13,635 | 169 | **142.9** | **33.00** | **42.50** |
| **80% Sparse** | C# SIMD MLP (100%) | 0.00747 ± 0.00023 | 235,146 | - | 918.5 | 83.20 | 134.90 |
| **80% Sparse** | C# CSR MLP (30%) | 0.00756 ± 0.00002 | 70,874 | - | 553.7 | 143.30 | 188.40 |
| **80% Sparse** | C# CSR MLP (10%) | 0.00766 ± 0.00004 | 24,234 | - | 189.3 | 51.00 | 61.30 |
| **80% Sparse** | 103KNN Hybrid (10%) | 0.00798 ± 0.00001 | **7,542** | 128 | **142.9** | 29.50 | 41.80 |
| **80% Sparse** | 103KNN Frozen Strict (30%) | 0.00802 ± 0.00010 | 16,276 | 144 | 416.2 | 32.00 | 43.90 |
| **80% Sparse** | 103KNN Frozen Hybrid (10%) | 0.00798 ± 0.00001 | **7,542** | 128 | **142.9** | **22.30** | **28.30** |
| **95% Sparse** | C# SIMD MLP (100%) | 0.03521 ± 0.00012 | 235,146 | - | 918.5 | 102.30 | 222.80 |
| **95% Sparse** | C# CSR MLP (10%) | 0.03885 ± 0.00047 | 24,234 | - | 189.3 | 61.10 | 105.70 |
| **95% Sparse** | 103KNN Frozen Strict (30%) | 0.03779 ± 0.00143 | 6,883 | 156 | 416.2 | 18.90 | 33.20 |
| **95% Sparse** | 103KNN Frozen Hybrid (10%) | 0.04306 ± 0.00066 | **4,500** | 65 | **142.9** | **16.50** | **27.50** |

- **Synthetic task scope:** On this synthetic `784-256-128-10` benchmark, single-accumulator `membrane` + `nosort` + `fused` achieves `0 B/infer` across all configurations and beats `C# SIMD MLP` from **50% input sparsity upward** even with locked `Predict`, while `FrozenNeuromorphicNetwork` (`Freeze()`) beats `C# CSR MLP (10%)` at **0%, 50%, 80%, and 95% sparsity** (e.g., **2.3× faster** at 80% and **3.7× faster** at 95%, with `3.2×–5.4×` fewer effective SynOps). On Small (`8-32-16-1` Concrete), `C# CSR MLP (10%)` remains faster (`0.60 µs` vs `1.30 µs` Frozen Hybrid 10% / `0.90 µs` Frozen Strict 30%).

### 2. Retained Heap Footprint (`Large 784-256-128-10`, measured reachable arrays after 1 `Predict`)

| Config | Trainable Net | Frozen Net (`Freeze()`) | Reduction | `.103k` v2 Float32 |
|---|---:|---:|---:|---:|
| Hybrid (100%) | 8,823.3 KiB (1,256 arrays) | **940.9 KiB** (19 arrays) | **9.4×** | 918.6 KiB |
| Strict (30%) | 3,487.9 KiB (1,271 arrays) | **579.3 KiB** (25 arrays) | **6.0×** | 416.2 KiB |
| Hybrid (10%) | 1,311.0 KiB (1,271 arrays) | **214.9 KiB** (25 arrays) | **6.1×** | 142.9 KiB |

### 3. Compact CSR v2 Binary Format (`.103k`, `784-256-128-10` @ 10% density)

`ActiveConns = 23,840`, `Biases = 394` (backward-compatible with `.103k` v1 reader):

| Format | Exact Bytes | Size (KB) |
|---|---:|---:|
| `.103k` v1 (`int32` Src/Dst pairs, `float32`) | 287,755 | 281.01 |
| `.103k` v2 (CSR `ushort` ColIdx, `float32`) | **146,303** | **142.87** |
| `.103k` v2 (CSR `ushort` ColIdx, `int8`) | **74,795** | **73.04** |
| CSR MLP raw payload (`ushort` ColIdx, `float32`, no header) | 146,204 | 142.78 |

### 4. `PredictBatch` Scaling (`Large 784-256-128-10`, 80% Sparse Input, µs/sample)

| Batch | 103KNN Strict30 Seq (1T) | 103KNN Strict30 Batch (8T) | 103KNN Hybrid Batch (8T) | SIMD MLP (1T) | CSR MLP 30% (1T) |
|---:|---:|---:|---:|---:|---:|
| 1 | 95.70 | 95.10 | 182.40 | 125.70 | 136.10 |
| 16 | 56.19 | **30.34** | 39.08 | 100.15 | 110.04 |
| 64 | 60.52 | **23.47** | 44.77 | 96.72 | 93.30 |
| 256 | 48.11 | **24.21** | 31.13 | 238.67 | 271.09 |

### 5. Lazy Graded-Event Engine (`--events`, Synthetic Stream & Ablation Benchmarks)

*(Scope: all results below are measured on **synthetic event streams and tasks**, not yet on real-world event datasets such as N-MNIST or DVS Gesture.)*

- **Silence + Sparse Burst Stream (`64-32-16-2 @ 20%`, 2,000 windows: 95% silence, 100 8-event bursts, `0 B/win`):**
  - `103KNN` Lazy Event (`PredictEvents`): **99.0% acc** | Global Avg `0.35 µs` | Burst-Only p95 **`7.00 µs`** | AvgSynOps **`5.1`**
  - `103KNN` Frozen Temporal (`FrozenEventModel`): **99.0% acc** | Global Avg **`0.34 µs`** | Burst-Only p95 **`7.00 µs`** | AvgSynOps **`5.1`**
  - `Event-Aware CSR MLP` (zero-skip, 20%): **100.0% acc** | Global Avg `0.68 µs` | Burst-Only p95 `13.80 µs` | AvgSynOps `27.3`
  - **Early-Exit (`TryDecideEarly`, `margin=0.55`, 1,000 windows):** **100.0% acc** while consuming **`4.38 / 8.0`** events (`-45%`), `p95 = 0.40 µs`, `AvgSynOps = 2.9` (`0 B`).
- **5-Seed Partial Concept Drift & Retention (Concept A stable + Concept B flipped `0→1`):**
  - **3-Factor Online (`AdaptOnline` with traces):** Post-Drift B **`99.5%`**, Retention on A **`99.5%`**, `AdaptOnline` p50/p95 `31.40 / 40.50 µs`.
  - **Ablation (No Eligibility Traces):** Post-Drift B `99.5%`, Retention on A `95.5%`, p50/p95 `17.80 / 22.10 µs`.
  - **Full `TrainEvents` Retrain:** Post-Drift B `99.5%`, Retention on A `84.5%`, p50/p95 `9.50 / 14.70 µs`.
  - **Trade-off note:** Traces buy **+4.0 points of retention** (`95.5% → 99.5%`) for **+76% p50 cost** (`17.8 µs → 31.4 µs`), and `TrainEvents` is **3.3× faster** per sample with the same `99.5%` on the new concept (at lower retention `84.5%`); `AdaptOnline` is justified by locality and retention, not step cost.
  - **Ablation (No 3rd Factor / Frozen):** `28.5%` / `0.0%` Post-Drift B.
- **Multi-Stream Temporal Freeze (`FreezeTemporal`):** For 1 stream, `FrozenEventModel + EventStreamState` (`918.8 + 22.7 KiB` dense / `192.7 + 22.7 KiB` sparse) uses almost the same RAM as `NeuromorphicEventNetwork` (`944.9` / `218.9 KiB`); sharing one immutable `FrozenEventModel` across concurrent streams saves **~49% dense / ~45% sparse** with 2 streams and **~88% dense / ~80% sparse** with 10 streams.
- **Temporal Identity Ablations (`TrainEvents`, 3–5 seeds):** Order-only `100.0% ± 0.0%` drops to `47.2%` (shuffled timestamps) and `50.0%` (equal canonical timestamps / no-state); Amplitude-only `100.0% ± 0.0%` drops to `50.0%` (`amp=1`).

### Known Limitations (Experimental)
- **Event engine validation scope**: `NeuromorphicEventNetwork` / `FrozenEventModel` benchmarks are synthetic; real-world neuromorphic event datasets remain future work.
- **Temporal benchmarks (`--temporal`)**: `BenchmarkRunner -- --temporal` includes real generated Mackey-Glass ($\tau=17$), NARMA-10, and Delayed XOR ($d=4, 14$) diagnostics. While `Recurrent` reaches `100%` on Delayed XOR `d=4`, **NARMA-10 (`NRMSE > 1`) and Delayed XOR `d=14` (`~50%`) are not yet solved**, Mackey-Glass 1-step does not beat Persistence, and Reservoir temporal defaults remain under investigation.
- **Long generalization test suite**: `HybridVsStrictGeneralizationTests` passes in `1 m 41 s` (Release) and is excluded from fast test runs (`--filter "FullyQualifiedName!~HybridVsStrictGeneralizationTests"`).

---

## Solution Structure

- **Modular Neuromorphic NuGet Suite (`1.0.1-alpha.10`, `.NET 8.0 / 9.0 / 10.0`, zero dependencies):**
  - `103KNN.Neuromorphic.Core/` — Core pure-C# neuromorphic engine (`NeuromorphicFeedforwardNetwork`, `NeuromorphicTrainableNetwork`, `NeuromorphicModelPersistence`, `CognitiveLifNeuron`, `TimeToFirstSpikeEncoder`, `StdpSynapticTrainer`, plus cognitive `Reasoning/`, `Associative/`, and `Text/` modules).
  - `103KNN.Neuromorphic.Recurrent/` — Recurrent SNN (`NeuromorphicRecurrentNetwork`, `NeuromorphicRecurrentBPTT`, experimental: readout + finite-difference recurrent training).
  - `103KNN.Neuromorphic.Convolutional/` — Sparse 1D & 2D Convolutional SNN (`NeuromorphicConv1DNetwork`, `NeuromorphicConv2DNetwork`).
  - `103KNN.Neuromorphic.Reservoir/` — Liquid State Machine / Echo State Network (`NeuromorphicReservoirNetwork`) with Ridge Regression and online RLS readout learning.
  - `103KNN.Neuromorphic.Tasks/` — Task-specific network factories (`NeuromorphicTasks`: Anomaly Detection, Forecasting, Keyword Spotting, Gesture Classification, Tabular Classification, Regression, Edge Classifier).
  - `103KNN.Neuromorphic.Meta/` — Meta-package (`103KNN.Neuromorphic`) referencing all 5 modular packages.
  - `legacy/103KNN.Neuromorphic/` — Legacy monolithic project (`103KNN.Neuromorphic.Legacy`, non-packable, kept for reference).
- `103KNN/` — WPF Studio application (`.NET 10`, `MainWindow`, `InteractiveNetCanvas`, `TrainingLossChart`, `BenchmarkBarChart`, `ModelTrainerEngine`, `TabularTreeEnsemble`, `NeuralApiServer`).
- `103KNN.Neuromorphic.Tests/` — xUnit test suite covering Core, Recurrent, Convolutional, Reservoir, and Tasks.
- `benchmarks/` — BenchmarkDotNet suite (`BenchmarkRunner/`, `run_benchmarks.cs`).
- `datasets/` — Sample & public UCI/Kaggle CSV datasets (including `datasets/standard/` for classification, regression, and temporal benchmarks).
- `docs/` — User Guides ([English](docs/USER_GUIDE_EN.md) | [Español](docs/USER_GUIDE_ES.md)) and scientific evaluation papers ([English](docs/PAPER_EN.md) | [Español](docs/PAPER_ES.md)).
- `NowLib/` — Shared topology (`ConnectionMap`) and activation interfaces (`IActivation`).
- `Nowral/` — Static masked feedforward network (`TorchSharp`).
- `NewNow/` — Dynamic mini-batch masked network (`TorchSharp`).
- `LibQuid/` — Liquid time-constant ODE network (`TorchSharp`).

---

## Sample Datasets (`datasets/`) & How It Works

The `datasets/` folder includes 6 ready-to-use `.csv` files for testing both static/tabular and sequential (`LibQuid`) architectures:

| File | Rows | Inputs → Outputs | Suggested Structure | Description |
|---|---:|---|---|---|
| `2 in 1 out.csv` | 4 | `2 → 1` | `2 8 1` | 2-input binary truth table |
| `2 in 1 out liquid.csv` | 9 | `2 → 1` | `2 8 1` | Sequential ramp for temporal / liquid testing |
| `4 in 2 out.csv` | 16 | `4 → 2` | `4 16 8 2` | 4-bit binary combinations (`2⁴` rows) |
| `4 in 2 out - liquid.csv` | 401 | `4 → 2` | `4 16 8 2` | Continuous 401-step time series (ideal for `LibQuid`) |
| `7 in 3 out.csv` | 128 | `7 → 3` | `7 24 8 3` | 7-bit binary combinations (`2⁷` rows) |
| `8 in 2 out.csv` | 256 | `8 → 2` | `8 32 8 2` | 8-bit binary combinations (`2⁸` rows) |

### How CSV Loading & Training Works
1. **Set the matching topology:** In **Architecture Designer**, enter a structure whose first number matches the dataset's input columns and last number matches its output columns (for example, `8 32 8 2` for `8 in 2 out.csv`) and click **Apply Structure**.
2. **Load the dataset:** In **Trainer & Evaluation** or **Architecture Comparator**, click **Load CSV** and select a file from `datasets/`.
   - Each row is parsed automatically (comma, semicolon, or tab separated; optional non-numeric header row is skipped).
   - The first `InputCount` columns are used as inputs and the remaining `OutputCount` columns as targets.
   - All inputs and targets are **Min-Max normalized to `[0, 1]`** during training, and **automatically denormalized** back to the original scale when running **Live Inference** (`Run Prediction`).
3. **Train or Benchmark:** Start training to watch the real-time MSE curve, or run **Architecture Comparator** to benchmark **103KNN Neuromorphic** against all 9 supported architectures (`Nowral`, `NewNow`, `LibQuid`, `FastTree`, `FastForest`, `Standard MLP`, `ResNet-Tabular`, and `LSTM`) on the exact same dataset.

---

## Requirements & Build

- **OS:** Windows (x64)
- **SDK:** [.NET 10 SDK](https://dotnet.microsoft.com/)

```bash
git clone https://github.com/sharkcode1001/103KNN.git
cd 103KNN
dotnet build 103KNN.slnx
dotnet run --project 103KNN/103KNN.csproj
```

---

## Quick Start: Using `103KNN.Neuromorphic` from C# Code

`103KNN.Neuromorphic` has zero external dependencies and can be embedded directly into any `.NET 8.0 / 9.0 / 10.0` service, API, or edge application:

```bash
dotnet add package 103KNN.Neuromorphic --prerelease
```

```csharp
using _103KNN.Neuromorphic.Training;

// 1. Define topology (e.g. 8 -> 12 -> 4 -> 1)
var maps = new List<NeuromorphicLayerMap>
{
    new(8, 12),
    new(12, 4),
    new(4, 1)
};

var net = new NeuromorphicFeedforwardNetwork(maps);

// 2. Train on normalized [0, 1] mini-batches
float mse = net.TrainStep(batchInputs, batchTargets, learningRate: 0.005f, stdpRate: 0f);

// 3. Save compact binary CSR v2 model (.103k)
NeuromorphicModelPersistence.SaveBinary(net, "my_model.103k", minIn, maxIn, minOut, maxOut);

// 4. Load in production and run zero-allocation or batch inference
using var loaded = NeuromorphicModelPersistence.LoadBinary("my_model.103k");
Span<float> output = stackalloc float[1];
loaded.Predict(normalizedInput, output);
```

---

## Potential Use Cases & Target Environments

Because `103KNN.Neuromorphic` compiles to **~87 KB** with **zero external dependencies** and achieves **15–60 µs single-sample inference** on CPU, it is especially suited for:

- **Edge & Industrial IoT:** Predictive maintenance, vibration/temperature anomaly detection, and sensor fusion on industrial PCs, gateways, and ARM/Raspberry Pi boards running .NET without Python or `libtorch`.
- **Real-Time Control & Robotics:** Fast closed-loop inference where deterministic microsecond latency and sparse spike computation matter more than heavy GPU batch throughput.
- **High-Frequency Telemetry & Local Services:** Embedded scoring inside ASP.NET Core / gRPC / desktop microservices without shipping 240+ MB of native ML runtimes.
- **Game AI & Simulation (Unity / Godot C#):** Lightweight adaptive agents with low per-frame CPU overhead.
- **Combinatorial & Non-Linear Signal Processing:** Tasks with complex feature interactions where orthogonal decision trees struggle.

### Share Your Use Case or Feedback
Have an idea, benchmark, or real-world application using `103KNN.Neuromorphic`? Open an issue or discussion in the [GitHub Repository](https://github.com/sharkcode1001/103KNN/issues) — community feedback and new use-case proposals are very welcome!

---

## Development Note

AI coding assistants were used to accelerate implementation and refactoring; the architecture design, experimental methodology, and verification through reproducible tests and benchmarks remain the responsibility of the author.

---

## Licensing

`103KNN` and `103KNN.Neuromorphic` are released under a **Dual-Licensing Model** (see [LICENSE](LICENSE) and [LICENSING.md](LICENSING.md)):

1. **Open Source & Academic Use:** Licensed under the **GNU General Public License v3.0 (GPLv3)**.
2. **Commercial & Closed-Source Use:** A **Private Commercial License** from the author is required for proprietary or closed-source products.

---

## Contact

- **Author:** Erisnel Lora Sugve  
- **Email:** `lorasugve@gmail.com`  
- **Location:** Santiago de Cuba, Cuba
