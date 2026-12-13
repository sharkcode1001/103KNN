# 103KNN Neural Studio

![NuGet Version](https://img.shields.io/nuget/vpre/103KNN.Neuromorphic?label=NuGet%20Pre-release)
![NuGet Downloads](https://img.shields.io/nuget/dt/103KNN.Neuromorphic)
![License](https://img.shields.io/badge/license-GPLv3%20%2F%20Commercial-blue)
![.NET](https://img.shields.io/badge/.NET-8.0%20%7C%209.0%20%7C%2010.0-purple)

**A native .NET 10 Neuromorphic Computing & Multi-Architecture Neural Network Studio.**

`103KNN` combines a **100% pure C# event-driven Spiking Neural Network (SNN) engine** (`103KNN.Neuromorphic`) with an interactive WPF studio for designing sparse topologies, training models on CSV/Parquet datasets, and benchmarking neuromorphic architectures side-by-side against `TorchSharp`-based static, dynamic, and liquid neural networks.

---

> ⚠️ **EXPERIMENTAL PHASE / ALPHA PRE-RELEASE (`1.0.1-alpha.2`)**
>
> **This project and the `103KNN.Neuromorphic.*` NuGet packages are currently in an experimental phase (pre-release `1.0.1-alpha.2`).**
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

## Observed Benchmark Example

Tested on a non-linear 8-input, 4-output sinusoidal regression dataset (`240` samples, topology `8-32-8-4`, `544` connections, `LR = 0.005`, target `MSE <= 0.0001`, max `4000` epochs):

| Architecture | Final MSE | Epochs | Total Time | ms / Epoch | Inference (µs/sample) | Ops / Spikes | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| **103KNN Neuromorphic** | **0.000099** | **2,324** | 11,254.1 ms | 4.84 ms | **23.6 µs** | **35** | **Lowest MSE** |
| **NewNow (Dynamic)** | 0.000418 | 4,000 | 19,994.4 ms | 5.00 ms | 117.5 µs | 544 | Completed |
| **Nowral (Static)** | 0.002571 | 4,000 | 5,082.1 ms | 1.27 ms | 173.0 µs | 544 | Fastest (did not reach target) |

- **7.3× faster single-sample inference** than `Nowral` and **5.0× faster** than `NewNow` (~42,300 inferences/sec on CPU).
- **Sparse event activity:** `35` spike events per sample (vs. `544` dense synaptic connections in `NewNow`/`Nowral`).
- **Only architecture** to reach the target `MSE <= 0.0001` on this non-linear task.
- *(Note: This table reflects a standalone 3-architecture run at `max 4,000` epochs; see [docs/PAPER_EN.md](docs/PAPER_EN.md) for full 6- and 8-architecture runs including `FastTree`, `FastForest`, `Standard MLP`, and `ResNet-Tabular` at `3,000` and `2,000` epochs.)*

---

## Solution Structure

- **Modular Neuromorphic NuGet Suite (`1.0.1-alpha.2`, `.NET 8.0 / 9.0 / 10.0`, zero dependencies):**
  - `103KNN.Neuromorphic.Core/` — Core pure-C# neuromorphic engine (`NeuromorphicFeedforwardNetwork`, `NeuromorphicTrainableNetwork`, `NeuromorphicModelPersistence`, `CognitiveLifNeuron`, `TimeToFirstSpikeEncoder`, `StdpSynapticTrainer`, plus cognitive `Reasoning/`, `Associative/`, and `Text/` modules).
  - `103KNN.Neuromorphic.Recurrent/` — Recurrent SNN (`NeuromorphicRecurrentNetwork`, `NeuromorphicRecurrentBPTT`, experimental: readout + finite-difference recurrent training).
  - `103KNN.Neuromorphic.Convolutional/` — Sparse 1D & 2D Convolutional SNN (`NeuromorphicConv1DNetwork`, `NeuromorphicConv2DNetwork`).
  - `103KNN.Neuromorphic.Reservoir/` — Liquid State Machine / Echo State Network (`NeuromorphicReservoirNetwork`) with Ridge Regression and online RLS readout learning.
  - `103KNN.Neuromorphic.Tasks/` — Task-specific network factories (`NeuromorphicTasks`: Anomaly Detection, Forecasting, Keyword Spotting, Gesture Classification, Tabular Classification, Regression, Edge Classifier).
  - `103KNN.Neuromorphic.Meta/` — Meta-package (`103KNN.Neuromorphic`) referencing all 5 modular packages.
  - `103KNN.Neuromorphic/` — Legacy monolithic project (`103KNN.Neuromorphic.Legacy`, non-packable, kept for reference).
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

var net = new NeuromorphicTrainableNetwork(maps);

// 2. Train on normalized [0, 1] mini-batches
float mse = net.TrainStep(batchInputs, batchTargets, learningRate: 0.005f, stdpRate: 0.002f);

// 3. Save model (including Min/Max normalization scales for production)
NeuromorphicModelPersistence.Save(net, "my_model.json", minIn, maxIn, minOut, maxOut);

// 4. Load in production and run ultra-fast raw inference (~25-40 us)
var loaded = NeuromorphicModelPersistence.Load("my_model.json");
float[] prediction = loaded.PredictRaw(rawInputVector);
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

## Licensing

`103KNN` and `103KNN.Neuromorphic` are released under a **Dual-Licensing Model** (see [LICENSE](LICENSE) and [LICENSING.md](LICENSING.md)):

1. **Open Source & Academic Use:** Licensed under the **GNU General Public License v3.0 (GPLv3)**.
2. **Commercial & Closed-Source Use:** A **Private Commercial License** from the author is required for proprietary or closed-source products.

---

## Contact

- **Author:** Erisnel Lora Sugve  
- **Email:** `lorasugve@gmail.com`  
- **Location:** Santiago de Cuba, Cuba
