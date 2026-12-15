using System;
using System.Collections.Generic;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Training;

namespace _103KNN.Neuromorphic.Convolutional;

/// <summary>
/// 2D Convolutional Spiking Neural Network for image processing.
/// Uses sparse event-driven convolution with weight sharing.
/// </summary>
public sealed partial class NeuromorphicConv2DNetwork : IDisposable
{
    private readonly List<Conv2DLayer> _layers;
    private readonly CognitiveConfig _config;
    private readonly ThreadLocal<Conv2DScratch> _scratchLocal;
    private ThreadLocal<Conv2DTrainScratch>? _trainScratchLocal;
    private int _adamStep;
    private bool _disposed;

    public int AdamStep => _adamStep;

    partial void InitializeTraining();

    public int InputChannels => _layers[0].InputChannels;
    public int InputHeight => _layers[0].InputHeight;
    public int InputWidth => _layers[0].InputWidth;
    public int OutputChannels => _layers[^1].OutputChannels;
    public int OutputHeight => _layers[^1].OutputHeight;
    public int OutputWidth => _layers[^1].OutputWidth;
    public IReadOnlyList<Conv2DLayer> Layers => _layers;
    public CognitiveConfig Config => _config;
    public float[]? MinIn { get; set; }
    public float[]? MaxIn { get; set; }
    public float[]? MinOut { get; set; }
    public float[]? MaxOut { get; set; }

    public NeuromorphicConv2DNetwork(
        int inputChannels,
        int inputHeight,
        int inputWidth,
        IReadOnlyList<Conv2DLayerConfig> layerConfigs,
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

        _layers = new List<Conv2DLayer>();
        var rng = new Random(seed);
        int currentChannels = inputChannels;
        int currentHeight = inputHeight;
        int currentWidth = inputWidth;

        foreach (var lc in layerConfigs)
        {
            if (lc.InputChannels != currentChannels)
                throw new ArgumentException($"Layer input channels ({lc.InputChannels}) must match previous output ({currentChannels})");

            var layer = new Conv2DLayer(lc, currentHeight, currentWidth, _config, rng);
            _layers.Add(layer);
            currentChannels = lc.OutputChannels;
            currentHeight = layer.OutputHeight;
            currentWidth = layer.OutputWidth;
        }

        _scratchLocal = new ThreadLocal<Conv2DScratch>(() => new Conv2DScratch(_layers), trackAllValues: true);
        InitializeTraining();
    }

    /// <summary>
    /// Forward pass for a single 2D image (channels x height x width).
    /// </summary>
    public float[] Predict(ReadOnlySpan<float> input)
    {
        ThrowIfDisposed();
        int expectedSize = InputChannels * InputHeight * InputWidth;
        if (input.Length != expectedSize)
            throw new ArgumentException($"Input must be {expectedSize} elements ({InputChannels} channels x {InputHeight}x{InputWidth})");

        var scratch = _scratchLocal.Value!;
        return ForwardFast(input, scratch);
    }

    /// <summary>
    /// Forward pass with automatic Min/Max denormalization.
    /// </summary>
    public float[] PredictRaw(ReadOnlySpan<float> rawInput)
        => MinMaxScalingHelper.PredictWithScaling(
            rawInput,
            InputChannels * InputHeight * InputWidth,
            OutputChannels * OutputHeight * OutputWidth,
            MinIn,
            MaxIn,
            MinOut,
            MaxOut,
            scaled => Predict(scaled));

    private float[] ForwardFast(ReadOnlySpan<float> input, Conv2DScratch scratch)
    {
        // TTFS encoding for input
        int inSize = InputChannels * InputHeight * InputWidth;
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
            for (int h = 0; h < InputHeight; h++)
            {
                for (int w = 0; w < InputWidth; w++)
                {
                    int idx = (c * InputHeight + h) * InputWidth + w;
                    float val = input[idx];
                    if (val == 0f) continue;

                    float normalized = MathF.Abs(val) / maxVal;
                    float ts = timeWindow * (1.0f - normalized);
                    int polarity = val >= 0 ? 1 : -1;
                    inputSpikes[spikeCount++] = new Spike(idx, ts, normalized, polarity);
                }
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
        var result = new float[OutputChannels * OutputHeight * OutputWidth];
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
        if (_disposed) throw new ObjectDisposedException(nameof(NeuromorphicConv2DNetwork));
    }

    // --- Internal Layer ---
    public sealed partial class Conv2DLayer
    {
        public int InputChannels { get; }
        public int OutputChannels { get; }
        public int KernelHeight { get; }
        public int KernelWidth { get; }
        public int StrideHeight { get; }
        public int StrideWidth { get; }
        public int DilationHeight { get; }
        public int DilationWidth { get; }
        public int InputHeight { get; }
        public int InputWidth { get; }
        public int OutputHeight { get; }
        public int OutputWidth { get; }
        public float[] Weights { get; }  // [outCh, inCh, kH, kW]
        public float[] Biases { get; }   // [outCh]
        public int[][] InputToOutputMap { get; }  // For each input position, list of output indices
        public float[][] WeightMap { get; }       // Parallel to InputToOutputMap: weights for each connection

        public float[][]? AdamMW { get; set; }
        public float[][]? AdamVW { get; set; }
        public float[][]? AdamMB { get; set; }
        public float[][]? AdamVB { get; set; }

        private readonly CognitiveConfig _config;

        partial void InitializeTraining();

        public Conv2DLayer(Conv2DLayerConfig config, int inputHeight, int inputWidth, CognitiveConfig globalConfig, Random rng)
        {
            InputChannels = config.InputChannels;
            OutputChannels = config.OutputChannels;
            KernelHeight = config.KernelHeight;
            KernelWidth = config.KernelWidth;
            StrideHeight = config.StrideHeight;
            StrideWidth = config.StrideWidth;
            DilationHeight = config.DilationHeight;
            DilationWidth = config.DilationWidth;
            InputHeight = inputHeight;
            InputWidth = inputWidth;

            OutputHeight = (InputHeight - DilationHeight * (KernelHeight - 1) - 1) / StrideHeight + 1;
            OutputWidth = (InputWidth - DilationWidth * (KernelWidth - 1) - 1) / StrideWidth + 1;

            _config = globalConfig;

            int weightCount = OutputChannels * InputChannels * KernelHeight * KernelWidth;
            Weights = new float[weightCount];
            Biases = new float[OutputChannels];

            // Build sparse connectivity with weight sharing
            int inputPositions = InputChannels * InputHeight * InputWidth;
            var targetLists = new List<int>[inputPositions];
            var weightLists = new List<float>[inputPositions];
            for (int i = 0; i < inputPositions; i++)
            {
                targetLists[i] = new List<int>();
                weightLists[i] = new List<float>();
            }

            for (int oc = 0; oc < OutputChannels; oc++)
            {
                for (int oh = 0; oh < OutputHeight; oh++)
                {
                    for (int ow = 0; ow < OutputWidth; ow++)
                    {
                        int inHStart = oh * StrideHeight;
                        int inWStart = ow * StrideWidth;
                        for (int ic = 0; ic < InputChannels; ic++)
                        {
                            for (int kh = 0; kh < KernelHeight; kh++)
                            {
                                for (int kw = 0; kw < KernelWidth; kw++)
                                {
                                    int ih = inHStart + kh * DilationHeight;
                                    int iw = inWStart + kw * DilationWidth;
                                    if (ih < InputHeight && iw < InputWidth)
                                    {
                                        int inIdx = (ic * InputHeight + ih) * InputWidth + iw;
                                        int outIdx = (oc * OutputHeight + oh) * OutputWidth + ow;
                                        int weightIdx = ((oc * InputChannels + ic) * KernelHeight + kh) * KernelWidth + kw;
                                        
                                        targetLists[inIdx].Add(outIdx);
                                        weightLists[inIdx].Add(Weights[weightIdx]);
                                    }
                                }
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
            float stdDev = MathF.Sqrt(2.0f / (InputChannels * KernelHeight * KernelWidth));
            for (int oc = 0; oc < OutputChannels; oc++)
            {
                for (int ic = 0; ic < InputChannels; ic++)
                {
                    for (int kh = 0; kh < KernelHeight; kh++)
                    {
                        for (int kw = 0; kw < KernelWidth; kw++)
                        {
                            int weightIdx = ((oc * InputChannels + ic) * KernelHeight + kh) * KernelWidth + kw;
                            Weights[weightIdx] = (float)((rng.NextDouble() * 2.0 - 1.0) * stdDev);
                        }
                    }
                }
            }

            // Sync WeightMap with initialized weights
            for (int oc = 0; oc < OutputChannels; oc++)
            {
                for (int oh = 0; oh < OutputHeight; oh++)
                {
                    for (int ow = 0; ow < OutputWidth; ow++)
                    {
                        int inHStart = oh * StrideHeight;
                        int inWStart = ow * StrideWidth;
                        for (int ic = 0; ic < InputChannels; ic++)
                        {
                            for (int kh = 0; kh < KernelHeight; kh++)
                            {
                                for (int kw = 0; kw < KernelWidth; kw++)
                                {
                                    int ih = inHStart + kh * DilationHeight;
                                    int iw = inWStart + kw * DilationWidth;
                                    if (ih < InputHeight && iw < InputWidth)
                                    {
                                        int inIdx = (ic * InputHeight + ih) * InputWidth + iw;
                                        int outIdx = (oc * OutputHeight + oh) * OutputWidth + ow;
                                        int weightIdx = ((oc * InputChannels + ic) * KernelHeight + kh) * KernelWidth + kw;
                                        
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
                }
            }
            InitializeTraining();
        }

        public int Forward(Spike[] inputSpikes, int inputSpikeCount, Conv2DScratch scratch, int layerIdx, bool isLastLayer)
        {
            var outputSpikes = scratch.LayerSpikes[layerIdx];
            var outputActivations = scratch.LayerActivations[layerIdx];
            int outputSize = OutputChannels * OutputHeight * OutputWidth;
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
    public sealed class Conv2DScratch
    {
        public Spike[] InputSpikes { get; }
        public Spike[][] LayerSpikes { get; }
        public float[][] LayerActivations { get; }

        public Conv2DScratch(List<Conv2DLayer> layers)
        {
            int maxInput = layers[0].InputChannels * layers[0].InputHeight * layers[0].InputWidth;
            InputSpikes = new Spike[maxInput];
            
            LayerSpikes = new Spike[layers.Count][];
            LayerActivations = new float[layers.Count][];
            
            for (int i = 0; i < layers.Count; i++)
            {
                int outSize = layers[i].OutputChannels * layers[i].OutputHeight * layers[i].OutputWidth;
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
/// Configuration for a 2D convolutional layer.
/// </summary>
public sealed class Conv2DLayerConfig
{
    public int InputChannels { get; init; }
    public int OutputChannels { get; init; }
    public int KernelHeight { get; init; } = 3;
    public int KernelWidth { get; init; } = 3;
    public int StrideHeight { get; init; } = 1;
    public int StrideWidth { get; init; } = 1;
    public int DilationHeight { get; init; } = 1;
    public int DilationWidth { get; init; } = 1;

    public Conv2DLayerConfig(int inputChannels, int outputChannels, 
        int kernelHeight = 3, int kernelWidth = 3,
        int strideHeight = 1, int strideWidth = 1,
        int dilationHeight = 1, int dilationWidth = 1)
    {
        InputChannels = inputChannels;
        OutputChannels = outputChannels;
        KernelHeight = kernelHeight;
        KernelWidth = kernelWidth;
        StrideHeight = strideHeight;
        StrideWidth = strideWidth;
        DilationHeight = dilationHeight;
        DilationWidth = dilationWidth;
    }
}