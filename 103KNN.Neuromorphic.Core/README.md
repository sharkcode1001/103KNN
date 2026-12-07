# 103KNN.Neuromorphic.Core

> ⚠️ **EXPERIMENTAL / ALPHA PRE-RELEASE (`1.0.1-alpha.2`)**: The `103KNN` project and `103KNN.Neuromorphic.*` NuGet packages are in an experimental alpha phase. APIs may change in minor versions and edge cases may exist. Recommended for research, prototyping, and non-critical systems. See [CHANGELOG.md](https://github.com/sharkcode1001/103KNN/blob/master/CHANGELOG.md#known-limitations-experimental).

Core neuromorphic engine: Feedforward Spiking Neural Network (SNN) with LIF neurons, TTFS encoding, STDP/Surrogate-Gradient training, and JSON persistence.

## Installation

```bash
dotnet add package 103KNN.Neuromorphic.Core --prerelease
```

## Quick Start

```csharp
using _103KNN.Neuromorphic.Training;

// Define topology: 8 -> 32 -> 16 -> 4
var maps = new List<NeuromorphicLayerMap>
{
    new(8, 32),
    new(32, 16),
    new(16, 4)
};

var net = new NeuromorphicFeedforwardNetwork(maps);

// Train on normalized [0,1] data
float mse = net.TrainStep(batchInputs, batchTargets, learningRate: 0.005f, stdpRate: 0.002f);

// Save model (includes Min/Max normalization scales)
NeuromorphicModelPersistence.Save(net, "model.json", minIn, maxIn, minOut, maxOut);

// Load and predict in original scale
var loaded = NeuromorphicModelPersistence.Load("model.json");
float[] prediction = loaded.PredictRaw(rawInput);
```

## Key Features

- **Zero dependencies** - Pure C#, runs on .NET 8.0 / 9.0 / 10.0
- **Event-driven sparse inference** - ~25µs per sample, 15× fewer ops than dense
- **Hybrid learning** - Surrogate-Gradient + STDP + Adam
- **TTFS encoding** - Temporal coding, spikes carry information in timing
- **JSON persistence** - Save/load with embedded normalization scales
- **Thread-safe** - Concurrent predictions supported

## Architecture

```
Input (TTFS) → Hidden Layers (LIF + Surrogate-Gradient) → Output (Sigmoid)
                    ↑
               Recurrent STDP
```

## Types

| Type | Description |
|------|-------------|
| `NeuromorphicFeedforwardNetwork` | Main feedforward SNN |
| `NeuromorphicLayerMap` | Layer topology definition |
| `CognitiveConfig` | Hyperparameters (threshold, decay, STDP, etc.) |
| `NeuromorphicModelPersistence` | Save/Load with Min/Max scales |
| `TimeToFirstSpikeEncoder` | TTFS/Rank-Order encoding |
| `StdpSynapticTrainer` | Unsupervised STDP learning |

## Requirements

- .NET 8.0 / 9.0 / 10.0
- Windows/Linux/macOS (x64)

## License

Dual-licensed: GPLv3 (open source) / Commercial (proprietary use)