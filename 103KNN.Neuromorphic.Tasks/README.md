# 103KNN.Neuromorphic.Tasks

> ⚠️ **EXPERIMENTAL / ALPHA PRE-RELEASE (`1.0.1-alpha.2`)**: The `103KNN` project and `103KNN.Neuromorphic.*` NuGet packages are in an experimental alpha phase. APIs may change in minor versions and edge cases may exist. Recommended for research, prototyping, and non-critical systems. See [CHANGELOG.md](https://github.com/sharkcode1001/103KNN/blob/master/CHANGELOG.md#known-limitations-experimental).

Pre-configured neuromorphic networks for common tasks. One-line factory methods with sensible defaults.

## Installation

```bash
dotnet add package 103KNN.Neuromorphic.Tasks --prerelease
dotnet add package 103KNN.Neuromorphic.Core --prerelease  # Required
```

## Quick Start

```csharp
using _103KNN.Neuromorphic.Tasks;

// Anomaly Detection (unsupervised, autoencoder)
var detector = NeuromorphicTasks.CreateAnomalyDetector(inputDim: 12);
detector.TrainReadout(normalData, normalData); // Train on normal data only
float anomalyScore = detector.Step(newSample).Max(); // High = anomaly

// Time Series Forecasting
var forecaster = NeuromorphicTasks.CreateForecaster(
    inputDim: 4,     // features per timestep
    horizon: 3,      // predict 3 steps ahead
    lookback: 10,    // use 10 past steps
    hiddenSize: 64
);
forecaster.TrainSequence(trainingSequences, targets);

// Keyword Spotting (audio)
var spotter = NeuromorphicTasks.CreateKeywordSpotter(
    inputChannels: 13,      // MFCC features
    inputLength: 100,       // time frames
    keywords: new[] { "yes", "no", "up", "down" }
);

// Gesture Classification (IMU)
var gesture = NeuromorphicTasks.CreateGestureClassifier(
    inputChannels: 6,   // accel + gyro
    inputLength: 50,    // time window
    numClasses: 8
);

// Tabular Classification
var classifier = NeuromorphicTasks.CreateTabularClassifier(
    inputDim: 20,
    numClasses: 5,
    hiddenSizes: new[] { 64, 32 }
);

// Regression
var regressor = NeuromorphicTasks.CreateRegressor(
    inputDim: 10,
    outputDim: 3,
    hiddenSizes: new[] { 64, 32 }
);

// Ultra-fast Edge Classifier (Reservoir - no backprop!)
var edgeClassifier = NeuromorphicTasks.CreateEdgeClassifier(
    inputDim: 12,
    numClasses: 4
);
edgeClassifier.TrainReadout(inputs, targets); // Ridge regression only!
```

## Factory Methods

| Method | Network Type | Use Case |
|--------|--------------|----------|
| `CreateAnomalyDetector()` | Reservoir (autoencoder) | Unsupervised anomaly detection |
| `CreateForecaster()` | Recurrent SNN | Time series forecasting |
| `CreateKeywordSpotter()` | Conv1D SNN | Audio keyword spotting |
| `CreateGestureClassifier()` | Conv1D SNN | IMU gesture recognition |
| `CreateTabularClassifier()` | Feedforward SNN | Standard classification |
| `CreateRegressor()` | Feedforward SNN | Continuous value prediction |
| `CreateEdgeClassifier()` | Reservoir | Ultra-fast edge deployment |

## Common Parameters

| Parameter | Description |
|-----------|-------------|
| `inputDim` | Number of input features |
| `numClasses` | Output classes for classification |
| `outputDim` | Output dimensions for regression |
| `hiddenSizes` | Hidden layer sizes (feedforward) |
| `hiddenSize` | Hidden size (recurrent) |
| `horizon` | Forecast steps ahead |
| `lookback` | History window size |

## Task-Specific Tips

### Anomaly Detection
- Train ONLY on normal data
- Score = reconstruction error (MSE)
- Threshold via validation set quantile

### Forecasting
- Normalize data to [0,1] range
- Use `TrainSequence` with sequences
- Horizon=1 for next-step, >1 for multi-step

### Keyword/Gesture (Conv1D)
- Input: MFCC (audio) or raw IMU (gesture)
- Length: 50-200 time steps typical
- Use stride=2 for downsampling

### Edge Classifier (Reservoir)
- Zero backprop = fastest training
- `TrainReadout()` uses Ridge regression
- `UpdateReadoutOnline()` for adaptation

## Complete Example: Anomaly Detection

```csharp
// 1. Create detector
var detector = NeuromorphicTasks.CreateAnomalyDetector(10);

// 2. Train on normal data only
var normalData = LoadNormalSensorData(); // float[][]
detector.TrainReadout(normalData, normalData);

// 3. Detect anomalies in production
float threshold = 0.05f; // Calibrate on validation set
foreach (var sample in productionStream)
{
    var reconstruction = detector.Step(sample);
    float mse = reconstruction.Zip(sample, (r, s) => (r - s) * (r - s)).Average();
    
    if (mse > threshold)
        AlertAnomaly(sample, mse);
}
```

## Requirements

- .NET 8.0 / 9.0 / 10.0
- Zero external third-party dependencies (references Core, Recurrent, Convolutional, Reservoir)

## License

Dual-licensed: GPLv3 (open source) / Commercial (proprietary use)