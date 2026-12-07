# 103KNN.Neuromorphic.Convolutional

> ⚠️ **EXPERIMENTAL / ALPHA PRE-RELEASE (`1.0.1-alpha.2`)**: The `103KNN` project and `103KNN.Neuromorphic.*` NuGet packages are in an experimental alpha phase. APIs may change in minor versions and edge cases may exist. Recommended for research, prototyping, and non-critical systems. See [CHANGELOG.md](https://github.com/sharkcode1001/103KNN/blob/master/CHANGELOG.md#known-limitations-experimental).

Convolutional Spiking Neural Networks (1D & 2D) for signal and image processing.

## Installation

```bash
dotnet add package 103KNN.Neuromorphic.Convolutional --prerelease
dotnet add package 103KNN.Neuromorphic.Core --prerelease  # Required
```

## Quick Start - Conv1D (Audio/Signals)

```csharp
using _103KNN.Neuromorphic.Convolutional;

// 1D: 1 channel, 16000 samples (1 second @ 16kHz)
var configs = new List<Conv1DLayerConfig>
{
    new(1, 32, kernelSize: 7, stride: 2),   // 16000 → 8000
    new(32, 64, kernelSize: 5, stride: 2),  // 8000 → 4000
    new(64, 10, kernelSize: 3, stride: 1)   // 4000 → 3998, 10 classes
};

var net = new NeuromorphicConv1DNetwork(1, 16000, configs);

// Predict on audio frame
float[] audioFrame = GetAudioFrame(); // 16000 samples
float[] logits = net.Predict(audioFrame);
int predictedClass = Array.IndexOf(logits, logits.Max());
```

## Quick Start - Conv2D (Images)

```csharp
// 2D: 1 channel (grayscale), 28x28 (MNIST)
var configs = new List<Conv2DLayerConfig>
{
    new(1, 16, 3, 3, 1, 1),  // 28x28 → 26x26
    new(16, 32, 3, 3, 2, 2), // 26x26 → 12x12
    new(32, 10, 1, 1, 1, 1)  // 12x12 → 12x12, 10 classes
};

var net = new NeuromorphicConv2DNetwork(1, 28, 28, configs);

float[] image = LoadMNISTImage(); // 784 pixels
float[] logits = net.Predict(image);
int digit = Array.IndexOf(logits, logits.Max());
```

## Architecture

### Conv1D
```
Input (C×L) → TTFS Encoding → Conv1D Layers (Sparse, Weight Sharing) → Output
```

### Conv2D
```
Input (C×H×W) → TTFS Encoding → Conv2D Layers (Sparse, Weight Sharing) → Output
```

## Key Types

| Type | Description |
|------|-------------|
| `NeuromorphicConv1DNetwork` | 1D Conv SNN for signals |
| `NeuromorphicConv2DNetwork` | 2D Conv SNN for images |
| `Conv1DLayerConfig` | 1D layer specification |
| `Conv2DLayerConfig` | 2D layer specification |
| `NeuromorphicConv1DPersistence` / `NeuromorphicConv2DPersistence` | Save/Load |

## Features

- **Sparse event-driven** - Only active spikes propagate
- **Weight sharing** - Convolutional parameter efficiency
- **Configurable** - Kernel, stride, dilation, padding
- **TTFS encoding** - Temporal coding for spike conversion
- **Save/Load** - Full model persistence with scales

## Use Cases

### Conv1D
- Audio classification (keyword spotting, genre)
- Vibration analysis (predictive maintenance)
- ECG/EEG classification
- Time series classification

### Conv2D
- Image classification (MNIST, CIFAR-like)
- Gesture recognition from video
- Medical imaging (small models)
- Edge vision (ultra-low latency)

## Requirements

- .NET 8.0 / 9.0 / 10.0
- Zero external third-party dependencies (requires `103KNN.Neuromorphic.Core`)

## License

Dual-licensed: GPLv3 (open source) / Commercial (proprietary use)