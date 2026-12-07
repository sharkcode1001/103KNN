using System;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Training;
using _103KNN.Neuromorphic.Recurrent;
using _103KNN.Neuromorphic.Convolutional;
using _103KNN.Neuromorphic.Reservoir;

namespace _103KNN.Neuromorphic.Tasks;

/// <summary>
/// Factory methods for task-specific neuromorphic networks with sensible defaults.
/// </summary>
public static class NeuromorphicTasks
{
    /// <summary>
    /// Creates an unsupervised anomaly detector using a Reservoir Network.
    /// Trains on normal data only; detects anomalies via reconstruction error.
    /// </summary>
    /// <param name="inputDim">Input feature dimension</param>
    /// <param name="reservoirSize">Reservoir size (default: 10x input)</param>
    /// <param name="contamination">Expected anomaly fraction (default: 0.01)</param>
    public static NeuromorphicReservoirNetwork CreateAnomalyDetector(
        int inputDim,
        int? reservoirSize = null,
        float contamination = 0.01f)
    {
        if (inputDim <= 0) throw new ArgumentOutOfRangeException(nameof(inputDim));
        if (contamination <= 0f || contamination >= 1f) throw new ArgumentOutOfRangeException(nameof(contamination));
        int rSize = reservoirSize ?? Math.Max(100, inputDim * 10);
        
        var config = new CognitiveConfig
        {
            BaseThreshold = 0.3f,
            MembraneDecay = 0.95f,
            TimeWindow = 1.0f,
            ExecutionMode = NeuromorphicExecutionMode.Hybrid
        };

        return new NeuromorphicReservoirNetwork(
            inputSize: inputDim,
            reservoirSize: rSize,
            outputSize: inputDim,  // Autoencoder: reconstruct input
            config: config,
            spectralRadius: 0.9f,
            sparsity: 0.1f,
            inputScaling: 0.5f,
            leakingRate: 0.1f
        );
    }

    /// <summary>
    /// Creates a time series forecaster using Recurrent SNN.
    /// </summary>
    /// <param name="inputDim">Number of input features per time step</param>
    /// <param name="horizon">Forecast horizon (steps ahead)</param>
    /// <param name="lookback">Number of past steps to consider</param>
    /// <param name="hiddenSize">Hidden layer size</param>
    public static NeuromorphicRecurrentNetwork CreateForecaster(
        int inputDim,
        int horizon = 1,
        int lookback = 10,
        int hiddenSize = 64)
    {
        if (inputDim <= 0) throw new ArgumentOutOfRangeException(nameof(inputDim));
        if (horizon <= 0) throw new ArgumentOutOfRangeException(nameof(horizon));
        if (lookback <= 0) throw new ArgumentOutOfRangeException(nameof(lookback));
        var config = new CognitiveConfig
        {
            BaseThreshold = 0.25f,
            MembraneDecay = 0.9f,
            TimeWindow = 1.0f,
            ExecutionMode = NeuromorphicExecutionMode.Hybrid
        };

        return new NeuromorphicRecurrentNetwork(
            inputSize: inputDim,
            hiddenSize: hiddenSize,
            outputSize: horizon * inputDim,
            config: config,
            recurrenceType: RecurrenceType.Sparse,
            recurrentSparsity: 0.1f
        );
    }

    /// <summary>
    /// Creates a keyword spotter for audio using 1D ConvSNN.
    /// </summary>
    /// <param name="inputChannels">Audio channels (e.g., 1 for mono, 40 for MFCC)</param>
    /// <param name="inputLength">Time steps per sample (e.g., 100 frames)</param>
    /// <param name="keywords">Keyword labels</param>
    public static NeuromorphicConv1DNetwork CreateKeywordSpotter(
        int inputChannels,
        int inputLength,
        string[] keywords)
    {
        int numClasses = keywords.Length;
        
        var layerConfigs = new List<Conv1DLayerConfig>
        {
            new Conv1DLayerConfig(inputChannels, 32, kernelSize: 5, stride: 1),
            new Conv1DLayerConfig(32, 64, kernelSize: 3, stride: 2),
            new Conv1DLayerConfig(64, 128, kernelSize: 3, stride: 2),
            new Conv1DLayerConfig(128, numClasses, kernelSize: 1, stride: 1)
        };

        var config = new CognitiveConfig
        {
            BaseThreshold = 0.2f,
            MembraneDecay = 0.85f,
            TimeWindow = 1.0f,
            ExecutionMode = NeuromorphicExecutionMode.StrictSpiking
        };

        return new NeuromorphicConv1DNetwork(inputChannels, inputLength, layerConfigs, config);
    }

    /// <summary>
    /// Creates a gesture classifier for IMU/sensor data using ConvSNN.
    /// </summary>
    /// <param name="inputChannels">Sensor channels (e.g., 6 for accel+gyro)</param>
    /// <param name="inputLength">Time window length</param>
    /// <param name="numClasses">Number of gesture classes</param>
    public static NeuromorphicConv1DNetwork CreateGestureClassifier(
        int inputChannels,
        int inputLength,
        int numClasses)
    {
        var layerConfigs = new List<Conv1DLayerConfig>
        {
            new Conv1DLayerConfig(inputChannels, 24, kernelSize: 7, stride: 1),
            new Conv1DLayerConfig(24, 48, kernelSize: 5, stride: 2),
            new Conv1DLayerConfig(48, 96, kernelSize: 3, stride: 2),
            new Conv1DLayerConfig(96, numClasses, kernelSize: 1, stride: 1)
        };

        var config = new CognitiveConfig
        {
            BaseThreshold = 0.25f,
            MembraneDecay = 0.9f,
            TimeWindow = 1.0f,
            ExecutionMode = NeuromorphicExecutionMode.Hybrid
        };

        return new NeuromorphicConv1DNetwork(inputChannels, inputLength, layerConfigs, config);
    }

    /// <summary>
    /// Creates a standard feedforward classifier for tabular data.
    /// </summary>
    /// <param name="inputDim">Input features</param>
    /// <param name="numClasses">Output classes</param>
    /// <param name="hiddenSizes">Hidden layer sizes (default: [64, 32])</param>
    public static NeuromorphicFeedforwardNetwork CreateTabularClassifier(
        int inputDim,
        int numClasses,
        int[]? hiddenSizes = null)
    {
        hiddenSizes ??= new[] { 64, 32 };

        var maps = new List<NeuromorphicLayerMap> { new NeuromorphicLayerMap(inputDim, hiddenSizes[0]) };
        for (int i = 1; i < hiddenSizes.Length; i++)
            maps.Add(new NeuromorphicLayerMap(hiddenSizes[i - 1], hiddenSizes[i]));
        maps.Add(new NeuromorphicLayerMap(hiddenSizes[^1], numClasses));

        var config = new CognitiveConfig
        {
            BaseThreshold = 0.25f,
            MembraneDecay = 0.9f,
            TimeWindow = 1.0f,
            ExecutionMode = NeuromorphicExecutionMode.Hybrid
        };

        return new NeuromorphicFeedforwardNetwork(maps, config);
    }

    /// <summary>
    /// Creates a regressor for continuous value prediction.
    /// </summary>
    public static NeuromorphicFeedforwardNetwork CreateRegressor(
        int inputDim,
        int outputDim,
        int[]? hiddenSizes = null)
    {
        hiddenSizes ??= new[] { 64, 32 };

        var maps = new List<NeuromorphicLayerMap> { new NeuromorphicLayerMap(inputDim, hiddenSizes[0]) };
        for (int i = 1; i < hiddenSizes.Length; i++)
            maps.Add(new NeuromorphicLayerMap(hiddenSizes[i - 1], hiddenSizes[i]));
        maps.Add(new NeuromorphicLayerMap(hiddenSizes[^1], outputDim));

        var config = new CognitiveConfig
        {
            BaseThreshold = 0.25f,
            MembraneDecay = 0.9f,
            TimeWindow = 1.0f,
            ExecutionMode = NeuromorphicExecutionMode.Hybrid
        };

        return new NeuromorphicFeedforwardNetwork(maps, config);
    }

    /// <summary>
    /// Creates an ultra-fast edge classifier using Reservoir (no backprop).
    /// </summary>
    public static NeuromorphicReservoirNetwork CreateEdgeClassifier(
        int inputDim,
        int numClasses,
        int? reservoirSize = null)
    {
        int rSize = reservoirSize ?? Math.Max(200, inputDim * 20);

        var config = new CognitiveConfig
        {
            BaseThreshold = 0.3f,
            MembraneDecay = 0.95f,
            TimeWindow = 1.0f,
            ExecutionMode = NeuromorphicExecutionMode.Hybrid
        };

        return new NeuromorphicReservoirNetwork(
            inputSize: inputDim,
            reservoirSize: rSize,
            outputSize: numClasses,
            config: config,
            spectralRadius: 0.95f,
            sparsity: 0.05f,
            inputScaling: 1.0f,
            leakingRate: 0.3f
        );
    }
}