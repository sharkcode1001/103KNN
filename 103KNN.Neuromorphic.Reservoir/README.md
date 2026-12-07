# 103KNN.Neuromorphic.Reservoir

> ⚠️ **EXPERIMENTAL / ALPHA PRE-RELEASE (`1.0.1-alpha.2`)**: The `103KNN` project and `103KNN.Neuromorphic.*` NuGet packages are in an experimental alpha phase. APIs may change in minor versions and edge cases may exist. Recommended for research, prototyping, and non-critical systems. See [CHANGELOG.md](https://github.com/sharkcode1001/103KNN/blob/master/CHANGELOG.md#known-limitations-experimental).

Liquid State Machine / Echo State Network (Reservoir Computing) with spiking neurons.
Zero-backprop training - only readout layer is trained.

## Installation

```bash
dotnet add package 103KNN.Neuromorphic.Reservoir --prerelease
dotnet add package 103KNN.Neuromorphic.Core --prerelease  # Required
```

## Quick Start

```csharp
using _103KNN.Neuromorphic.Reservoir;

// Create: 10 inputs, 500 reservoir neurons, 3 outputs
var net = new NeuromorphicReservoirNetwork(
    inputSize: 10,
    reservoirSize: 500,
    outputSize: 3,
    spectralRadius: 0.9f,    // Echo state property
    sparsity: 0.1f,          // 10% connectivity
    inputScaling: 0.5f,      // Input weight scaling
    leakingRate: 0.3f        // Leaky integrator
);

// Train readout ONLY (Ridge Regression - no backprop!)
var inputs = new float[][] { /* training sequences */ };
var targets = new float[][] { /* target outputs */ };
float mse = net.TrainReadout(inputs, targets, ridgeLambda: 1e-6f);

// Online learning (RLS)
net.UpdateReadoutOnline(newInput, newTarget, forgettingFactor: 0.99f);

// Predict
var prediction = net.Step(input);
var sequence = net.ProcessSequence(inputSequence);
```

## Architecture

```
Input (scaled) → Random Fixed Reservoir (Sparse LIF) → Trained Readout (Linear)
                      ↑
              Echo State Property
              (Spectral Radius < 1)
```

## Key Concepts

| Parameter | Typical Range | Description |
|-----------|---------------|-------------|
| `spectralRadius` | 0.8 - 0.99 | Controls memory depth (must be < 1) |
| `sparsity` | 0.05 - 0.2 | Reservoir connectivity % |
| `inputScaling` | 0.1 - 1.0 | Input weight magnitude |
| `leakingRate` | 0.1 - 0.5 | Leaky integrator rate |

## Training Methods

| Method | Description | Use Case |
|--------|-------------|----------|
| `TrainReadout()` | Ridge Regression (closed-form) | Batch training |
| `UpdateReadoutOnline()` | RLS (Recursive Least Squares) | Online/adaptive |

## Key Types

| Type | Description |
|------|-------------|
| `NeuromorphicReservoirNetwork` | Main reservoir network |
| `NeuromorphicReservoirPersistence` | Save/Load with readout weights |

## Advantages

- **Zero backprop** - Only linear readout trained
- **Ultra-fast training** - Milliseconds for 1000s of samples
- **Fixed reservoir** - Random weights, no gradient issues
- **Online learning** - RLS adapts to concept drift
- **Edge-ready** - Minimal compute at inference

## Use Cases

- Time series forecasting
- Anomaly detection (autoencoder mode)
- Motor control / robotics
- Signal classification (radar, sonar)
- Edge deployment (microcontrollers)

## Requirements

- .NET 8.0 / 9.0 / 10.0
- Zero external third-party dependencies (requires `103KNN.Neuromorphic.Core`)

## License

Dual-licensed: GPLv3 (open source) / Commercial (proprietary use)