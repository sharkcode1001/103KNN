# 103KNN.Neuromorphic (Meta-Package)

> ⚠️ **EXPERIMENTAL / ALPHA PRE-RELEASE (`1.0.1-alpha.2`)**: The `103KNN` project and `103KNN.Neuromorphic.*` NuGet packages are in an experimental alpha phase. APIs may change in minor versions and edge cases may exist. Recommended for research, prototyping, and non-critical systems. See [CHANGELOG.md](https://github.com/sharkcode1001/103KNN/blob/master/CHANGELOG.md#known-limitations-experimental).

Complete neuromorphic suite - install this to get everything, or pick individual packages for minimal footprint.

## Installation

```bash
# Everything (recommended for exploration)
dotnet add package 103KNN.Neuromorphic --prerelease

# Or pick only what you need:
dotnet add package 103KNN.Neuromorphic.Core --prerelease           # Feedforward SNN only (~109 KB)
dotnet add package 103KNN.Neuromorphic.Recurrent --prerelease      # +Recurrent SNN (~12 KB)
dotnet add package 103KNN.Neuromorphic.Convolutional --prerelease  # +Conv1D/2D SNN (~14 KB)
dotnet add package 103KNN.Neuromorphic.Reservoir --prerelease      # +Reservoir Computing (~14 KB)
dotnet add package 103KNN.Neuromorphic.Tasks --prerelease          # +Task factories (~12 KB)
```

## Package Sizes

| Package | Size | Dependencies |
|---------|------|--------------|
| Core | ~109 KB | None |
| Recurrent | ~12 KB | Core |
| Convolutional | ~14 KB | Core |
| Reservoir | ~14 KB | Core |
| Tasks | ~12 KB | Core + all above |
| **Meta (all)** | **~161 KB** | **None** |

## What's Included

| Package | Key Types |
|---------|-----------|
| **Core** | `NeuromorphicFeedforwardNetwork`, `CognitiveConfig`, `TimeToFirstSpikeEncoder`, `StdpSynapticTrainer`, `NeuromorphicModelPersistence` |
| **Recurrent** | `NeuromorphicRecurrentNetwork`, `NeuromorphicRecurrentBPTT`, `RecurrenceType` |
| **Convolutional** | `NeuromorphicConv1DNetwork`, `NeuromorphicConv2DNetwork`, `Conv1DLayerConfig`, `Conv2DLayerConfig` |
| **Reservoir** | `NeuromorphicReservoirNetwork`, `NeuromorphicReservoirPersistence` |
| **Tasks** | `NeuromorphicTasks` factories (AnomalyDetector, Forecaster, KeywordSpotter, etc.) |

## Quick Start

```csharp
using _103KNN.Neuromorphic.Tasks;

// One-liner task-specific networks
var detector = NeuromorphicTasks.CreateAnomalyDetector(12);
var forecaster = NeuromorphicTasks.CreateForecaster(4, horizon: 3);
var spotter = NeuromorphicTasks.CreateKeywordSpotter(13, 100, new[] { "yes", "no" });

// Or build custom
using _103KNN.Neuromorphic.Training;
var net = new NeuromorphicFeedforwardNetwork(
    new List<NeuromorphicLayerMap> { new(10, 32), new(32, 3) }
);
```

## Requirements

- .NET 8.0 / 9.0 / 10.0
- Zero external dependencies
- Runs on Windows/Linux/macOS (x64)

## License

Dual-licensed: GPLv3 (open source) / Commercial (proprietary use)

## Links

- [GitHub](https://github.com/sharkcode1001/103KNN)
- [Documentation](https://github.com/sharkcode1001/103KNN/tree/master/docs)
- [NuGet](https://www.nuget.org/packages/103KNN.Neuromorphic)