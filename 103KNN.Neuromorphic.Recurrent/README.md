# 103KNN.Neuromorphic.Recurrent

> ⚠️ **EXPERIMENTAL / ALPHA PRE-RELEASE (`1.0.1-alpha.2`)**: The `103KNN` project and `103KNN.Neuromorphic.*` NuGet packages are in an experimental alpha phase. APIs may change in minor versions and edge cases may exist. Recommended for research, prototyping, and non-critical systems. See [CHANGELOG.md](https://github.com/sharkcode1001/103KNN/blob/master/CHANGELOG.md#known-limitations-experimental).

Recurrent Spiking Neural Network for sequential/temporal processing with BPTT training.

## Installation

```bash
dotnet add package 103KNN.Neuromorphic.Recurrent --prerelease
dotnet add package 103KNN.Neuromorphic.Core --prerelease  # Required
```

## Quick Start

```csharp
using _103KNN.Neuromorphic.Recurrent;

// Create: input=4, hidden=64, output=2 (forecasting 2 steps ahead)
var net = new NeuromorphicRecurrentNetwork(
    inputSize: 4,
    hiddenSize: 64,
    outputSize: 2,
    recurrenceType: RecurrenceType.Sparse,
    recurrentSparsity: 0.1f
);

// Train on sequences
var inputs = new float[][] { /* time steps */ };
var targets = new float[][] { /* next steps */ };
float mse = net.TrainSequence(inputs, targets, learningRate: 0.005f);

// Predict next step
var next = net.Step(currentInput);

// Or process full sequence
var predictions = net.ProcessSequence(inputSequence);
```

## Architecture

```
Input → [Feedforward: Input→Hidden] → Hidden State (+Recurrent) → [Feedforward: Hidden→Output] → Output
                    ↑                                                    │
                    └────────────── Recurrent Connections ──────────────┘
```

## Key Types

| Type | Description |
|------|-------------|
| `NeuromorphicRecurrentNetwork` | Main recurrent SNN |
| `RecurrenceType` | Full / Sparse / OutputFeedback |
| `NeuromorphicRecurrentBPTT` | BPTT trainer with surrogate gradients |
| `NeuromorphicRecurrentPersistence` | Save/Load support |

## Training

- **BPTT with surrogate gradients** - Approximates gradients through time
- **Truncated BPTT** - Configurable truncation length
- **Adam optimizer** - Adaptive learning rates
- **STDP modulation** - Optional spike-timing dependent plasticity

## Use Cases

- Time series forecasting
- Sequential classification
- Temporal pattern recognition
- Control systems with memory

## Requirements

- .NET 8.0 / 9.0 / 10.0
- Zero external third-party dependencies (requires `103KNN.Neuromorphic.Core`)

## License

Dual-licensed: GPLv3 (open source) / Commercial (proprietary use)