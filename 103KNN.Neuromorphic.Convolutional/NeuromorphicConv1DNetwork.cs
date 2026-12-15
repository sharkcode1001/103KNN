using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Training;

namespace _103KNN.Neuromorphic.Convolutional;

/// <summary>
/// 1D Convolutional Spiking Neural Network for temporal signal processing.
/// Uses sparse event-driven convolution with weight sharing.
/// </summary>
public sealed partial class NeuromorphicConv1DNetwork : IDisposable
{
    private readonly List<Conv1DLayer> _layers;
    private readonly CognitiveConfig _config;
    private readonly ThreadLocal<ConvScratch> _scratchLocal;
    private ThreadLocal<ConvTrainScratch>? _trainScratchLocal;
    private int _adamStep;
    private bool _disposed;

    public int AdamStep => _adamStep;

    partial void InitializeTraining();

    public int InputChannels => _layers[0].InputChannels;
    public int InputLength => _layers[0].InputLength;
    public int OutputChannels => _layers[^1].OutputChannels;
    public int OutputLength => _layers[^1].OutputLength;
    public IReadOnlyList<Conv1DLayer> Layers => _layers;
    public CognitiveConfig Config => _config;
    public float[]? MinIn { get; set; }
    public float[]? MaxIn { get; set; }
    public float[]? MinOut { get; set; }
    public float[]? MaxOut { get; set; }

    public NeuromorphicConv1DNetwork(
        int inputChannels,
        int inputLength,
        IReadOnlyList<Conv1DLayerConfig> layerConfigs,
        CognitiveConfig? config = null,
        int seed = 103)
    {
        if (layerConfigs.Count == 0)
            throw new ArgumentException("At least one layer config required.");

        _config = config ?? new CognitiveConfig
        {
            BaseThreshold = 0.25f,
            MembraneDecay = 0.90f,
            LateralInhibitionFactor = 0.05f,
            ThresholdAdaptationRate = 0.02f,
            TimeWindow = 1.0f
        };

        _layers = new List<Conv1DLayer>();
        var rng = new Random(seed);
        int currentChannels = inputChannels;
        int currentLength = inputLength;

        foreach (var lc in layerConfigs)
        {
            if (lc.InputChannels != currentChannels)
                throw new ArgumentException($"Layer input channels ({lc.InputChannels}) must match previous output ({currentChannels})");

            var layer = new Conv1DLayer(lc, currentLength, _config, rng);
            _layers.Add(layer);
            currentChannels = lc.OutputChannels;
            currentLength = layer.OutputLength;
        }

        _scratchLocal = new ThreadLocal<ConvScratch>(() => new ConvScratch(_layers), trackAllValues: true);
        InitializeTraining();
    }

    /// <summary>
    /// Forward pass for a single 1D signal (channels x length).
    /// </summary>
    public float[] Predict(ReadOnlySpan<float> input)
    {
        ThrowIfDisposed();
        int expectedSize = InputChannels * InputLength;
        if (input.Length != expectedSize)
            throw new ArgumentException($"Input must be {expectedSize} elements ({InputChannels} channels x {InputLength} length)");

        var scratch = _scratchLocal.Value!;
        return ForwardFast(input, scratch);
    }

    /// <summary>
    /// Forward pass with automatic Min/Max denormalization.
    /// </summary>
    public float[] PredictRaw(ReadOnlySpan<float> rawInput)
        => MinMaxScalingHelper.PredictWithScaling(
            rawInput,
            InputChannels * InputLength,
            OutputChannels * OutputLength,
            MinIn,
            MaxIn,
            MinOut,
            MaxOut,
            scaled => Predict(scaled));

    private float[] ForwardFast(ReadOnlySpan<float> input, ConvScratch scratch)
    {
        // TTFS encoding for input
        int inSize = InputChannels * InputLength;
        float maxVal = 0.00001f;
        for (int i = 0; i < inSize; i++)
        {
            float abs = MathF.Abs(input[i]);
            if (abs > maxVal) maxVal = abs;
        }

        var inputSpikes = scratch.InputSpikes;
        int spikeCount = 0;
        float timeWindow = _config.TimeWindow;

        for (int c = 0; c < InputChannels; c++)
        {
            for (int t = 0; t < InputLength; t++)
            {
                int idx = c * InputLength + t;
                float val = input[idx];
                if (val == 0f) continue;

                float normalized = MathF.Abs(val) / maxVal;
                float ts = timeWindow * (1.0f - normalized);
                int polarity = val >= 0 ? 1 : -1;
                inputSpikes[spikeCount++] = new Spike(idx, ts, normalized, polarity);
            }
        }

        // Sort spikes by time
        Array.Sort(inputSpikes, 0, spikeCount, SpikeComparer.Instance);

        // Process through conv layers
        var currentSpikes = inputSpikes;
        int currentSpikeCount = spikeCount;

        for (int l = 0; l < _layers.Count; l++)
        {
            var layer = _layers[l];
            bool isLast = (l == _layers.Count - 1);
            currentSpikeCount = layer.Forward(currentSpikes, currentSpikeCount, scratch, l, isLast);
            currentSpikes = scratch.LayerSpikes[l];
        }

        // Read output from last layer
        var outputLayer = _layers[^1];
        var output = scratch.LayerActivations[_layers.Count - 1];
        var result = new float[OutputChannels * OutputLength];
        Array.Copy(output, result, result.Length);
        return result;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _scratchLocal.Dispose();
    }

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(NeuromorphicConv1DNetwork));
    }

    // --- Internal Layer ---
    public sealed partial class Conv1DLayer
    {
        public int InputChannels { get; }
        public int OutputChannels { get; }
        public int KernelSize { get; }
        public int Stride { get; }
        public int Dilation { get; }
        public int InputLength { get; }
        public int OutputLength { get; }
        public float[] Weights { get; }  // [outCh, inCh, kernelSize]
        public float[] Biases { get; }   // [outCh]
        public int[][] InputToOutputMap { get; }  // For each input position, list of output indices
        public float[][] WeightMap { get; }       // Parallel to InputToOutputMap: weights for each connection
        private readonly CognitiveConfig _config;

        public float[][]? AdamMW { get; set; }
        public float[][]? AdamVW { get; set; }
        public float[][]? AdamMB { get; set; }
        public float[][]? AdamVB { get; set; }

        partial void InitializeTraining();

        public Conv1DLayer(Conv1DLayerConfig config, int inputLength, CognitiveConfig globalConfig, Random rng)
        {
            InputChannels = config.InputChannels;
            OutputChannels = config.OutputChannels;
            KernelSize = config.KernelSize;
            Stride = config.Stride;
            Dilation = config.Dilation;
            InputLength = inputLength;
            OutputLength = (InputLength - Dilation * (KernelSize - 1) - 1) / Stride + 1;

            _config = globalConfig;

            int weightCount = OutputChannels * InputChannels * KernelSize;
            Weights = new float[weightCount];
            Biases = new float[OutputChannels];

            // Build sparse connectivity with weight sharing
            int inputPositions = InputChannels * InputLength;
            var targetLists = new List<int>[inputPositions];
            var weightLists = new List<float>[inputPositions];
            for (int i = 0; i < inputPositions; i++)
            {
                targetLists[i] = new List<int>();
                weightLists[i] = new List<float>();
            }

            for (int oc = 0; oc < OutputChannels; oc++)
            {
                for (int ol = 0; ol < OutputLength; ol++)
                {
                    int inStart = ol * Stride;
                    for (int ic = 0; ic < InputChannels; ic++)
                    {
                        for (int k = 0; k < KernelSize; k++)
                        {
                            int il = inStart + k * Dilation;
                            if (il < InputLength)
                            {
                                int inIdx = ic * InputLength + il;
                                int outIdx = oc * OutputLength + ol;
                                int weightIdx = (oc * InputChannels + ic) * KernelSize + k;
                                
                                targetLists[inIdx].Add(outIdx);
                                weightLists[inIdx].Add(Weights[weightIdx]);
                            }
                        }
                    }
                }
            }

            InputToOutputMap = new int[inputPositions][];
            WeightMap = new float[inputPositions][];
            for (int i = 0; i < inputPositions; i++)
            {
                InputToOutputMap[i] = targetLists[i].ToArray();
                WeightMap[i] = weightLists[i].ToArray();
            }

            // He initialization with weight sharing
            float stdDev = MathF.Sqrt(2.0f / (InputChannels * KernelSize));
            for (int oc = 0; oc < OutputChannels; oc++)
            {
                for (int ic = 0; ic < InputChannels; ic++)
                {
                    for (int k = 0; k < KernelSize; k++)
                    {
                        int weightIdx = (oc * InputChannels + ic) * KernelSize + k;
                        Weights[weightIdx] = (float)((rng.NextDouble() * 2.0 - 1.0) * stdDev);
                    }
                }
            }

            // Sync WeightMap with initialized weights
            for (int oc = 0; oc < OutputChannels; oc++)
            {
                for (int ol = 0; ol < OutputLength; ol++)
                {
                    int inStart = ol * Stride;
                    for (int ic = 0; ic < InputChannels; ic++)
                    {
                        for (int k = 0; k < KernelSize; k++)
                        {
                            int il = inStart + k * Dilation;
                            if (il < InputLength)
                            {
                                int inIdx = ic * InputLength + il;
                                int outIdx = oc * OutputLength + ol;
                                int weightIdx = (oc * InputChannels + ic) * KernelSize + k;
                                
                                // Find and update in WeightMap
                                var targets = InputToOutputMap[inIdx];
                                for (int t = 0; t < targets.Length; t++)
                                {
                                    if (targets[t] == outIdx)
                                    {
                                        WeightMap[inIdx][t] = Weights[weightIdx];
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            InitializeTraining();
        }

        public int Forward(Spike[] inputSpikes, int inputSpikeCount, ConvScratch scratch, int layerIdx, bool isLastLayer)
        {
            var outputSpikes = scratch.LayerSpikes[layerIdx];
            var outputActivations = scratch.LayerActivations[layerIdx];
            int outputSize = OutputChannels * OutputLength;
            Array.Clear(outputActivations, 0, outputSize);

            float baseThresh = _config.BaseThreshold;
            float timeWindow = _config.TimeWindow;
            bool strictSpiking = _config.ExecutionMode == NeuromorphicExecutionMode.StrictSpiking;

            // Process spikes through sparse convolution
            for (int s = 0; s < inputSpikeCount; s++)
            {
                var sp = inputSpikes[s];
                int inIdx = sp.FeatureIndex;
                if (inIdx >= InputToOutputMap.Length) continue;

                var targets = InputToOutputMap[inIdx];
                var weights = WeightMap[inIdx];

                for (int t = 0; t < targets.Length; t++)
                {
                    int outIdx = targets[t];
                    float weight = weights[t];
                    float current = weight * sp.Magnitude * sp.Polarity;
                    outputActivations[outIdx] += current;
                }
            }

            // Generate output spikes
            int outputSpikeCount = 0;
            for (int j = 0; j < outputSize; j++)
            {
                float act = outputActivations[j] + Biases[j % OutputChannels];
                if (act >= baseThresh)
                {
                    outputSpikes[outputSpikeCount++] = new Spike(j, timeWindow, MathF.Abs(act), act >= 0 ? 1 : -1);
                }
            }

            return outputSpikeCount;
        }
    }

    // --- Scratch Buffers ---
    public sealed class ConvScratch
    {
        public Spike[] InputSpikes { get; }
        public Spike[][] LayerSpikes { get; }
        public float[][] LayerActivations { get; }

        public ConvScratch(List<Conv1DLayer> layers)
        {
            int maxInput = layers[0].InputChannels * layers[0].InputLength;
            InputSpikes = new Spike[maxInput];
            
            LayerSpikes = new Spike[layers.Count][];
            LayerActivations = new float[layers.Count][];
            
            for (int i = 0; i < layers.Count; i++)
            {
                int outSize = layers[i].OutputChannels * layers[i].OutputLength;
                LayerSpikes[i] = new Spike[outSize];
                LayerActivations[i] = new float[outSize];
            }
        }
    }

    private sealed class SpikeComparer : IComparer<Spike>
    {
        public static readonly SpikeComparer Instance = new();
        public int Compare(Spike x, Spike y) => x.Timestamp.CompareTo(y.Timestamp);
    }
}

/// <summary>
/// Configuration for a 1D convolutional layer.
/// </summary>
public sealed class Conv1DLayerConfig
{
    public int InputChannels { get; init; }
    public int OutputChannels { get; init; }
    public int KernelSize { get; init; } = 3;
    public int Stride { get; init; } = 1;
    public int Dilation { get; init; } = 1;

    public Conv1DLayerConfig(int inputChannels, int outputChannels, int kernelSize = 3, int stride = 1, int dilation = 1)
    {
        InputChannels = inputChannels;
        OutputChannels = outputChannels;
        KernelSize = kernelSize;
        Stride = stride;
        Dilation = dilation;
    }
}