using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using _103KNN.Neuromorphic.Core;

namespace _103KNN.Neuromorphic.Convolutional;

public sealed partial class NeuromorphicConv2DNetwork
{
    partial void InitializeTraining()
    {
        _trainScratchLocal = new ThreadLocal<Conv2DTrainScratch>(() => new Conv2DTrainScratch(_layers), trackAllValues: true);
    }

    public float TrainStep(float[][] batchInputs, float[][] batchTargets, float learningRate = 0.005f, float stdpRate = 0.002f)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(batchInputs);
        ArgumentNullException.ThrowIfNull(batchTargets);
        if (batchInputs.Length != batchTargets.Length)
            throw new ArgumentException($"batchInputs ({batchInputs.Length}) y batchTargets ({batchTargets.Length}) deben tener la misma cantidad de muestras.");
        if (!float.IsFinite(learningRate) || learningRate <= 0f)
            throw new ArgumentOutOfRangeException(nameof(learningRate), learningRate, "learningRate debe ser finito y mayor que 0.");
        if (!float.IsFinite(stdpRate) || stdpRate < 0f)
            throw new ArgumentOutOfRangeException(nameof(stdpRate), stdpRate, "stdpRate debe ser finito y >= 0.");

        int batchSize = batchInputs.Length;
        if (batchSize == 0) return 0f;

        int expectedIn = InputChannels * InputHeight * InputWidth;
        int expectedOut = OutputChannels * OutputHeight * OutputWidth;
        for (int b = 0; b < batchSize; b++)
        {
            if (batchInputs[b] == null)
                throw new ArgumentNullException(nameof(batchInputs), $"La muestra de entrada {b} es nula.");
            if (batchTargets[b] == null)
                throw new ArgumentNullException(nameof(batchTargets), $"La muestra objetivo {b} es nula.");
            if (batchInputs[b].Length != expectedIn)
                throw new ArgumentException($"La muestra de entrada {b} tiene {batchInputs[b].Length} valores; se esperaban {expectedIn}.", nameof(batchInputs));
            if (batchTargets[b].Length != expectedOut)
                throw new ArgumentException($"La muestra objetivo {b} tiene {batchTargets[b].Length} valores; se esperaban {expectedOut}.", nameof(batchTargets));
            ValidateFiniteValues(batchInputs[b], nameof(batchInputs));
            ValidateFiniteValues(batchTargets[b], nameof(batchTargets));
        }

        if (batchSize >= 8 && Environment.ProcessorCount > 1)
        {
            Parallel.For(0, batchSize, b =>
            {
                ProcessTrainSample(batchInputs[b], batchTargets[b], stdpRate, _trainScratchLocal!.Value!);
            });
        }
        else
        {
            var scratch = _trainScratchLocal!.Value!;
            for (int b = 0; b < batchSize; b++)
            {
                ProcessTrainSample(batchInputs[b], batchTargets[b], stdpRate, scratch);
            }
        }

        _adamStep++;
        const float beta1 = 0.9f;
        const float beta2 = 0.999f;
        const float eps = 1e-8f;
        float bc1 = 1.0f - MathF.Pow(beta1, _adamStep);
        float bc2 = 1.0f - MathF.Pow(beta2, _adamStep);
        float invBatch = 1.0f / batchSize;
        float lrCorrected = learningRate * MathF.Sqrt(bc2) / bc1;

        float totalMse = 0f;

        foreach (var s in _trainScratchLocal!.Values)
        {
            if (s.MseSum == 0f && s.SpikesSum == 0) continue;
            totalMse += s.MseSum;

            for (int l = 0; l < _layers.Count; l++)
            {
                var layer = _layers[l];
                int weightCount = layer.Weights.Length;

                float[] gw = s.GradW[l];
                float[] gb = s.GradB[l];

                for (int w = 0; w < weightCount; w++)
                {
                    layer.AdamMW![l][w] = beta1 * layer.AdamMW![l][w] + (1f - beta1) * gw[w] * invBatch;
                    layer.AdamVW![l][w] = beta2 * layer.AdamVW![l][w] + (1f - beta2) * gw[w] * gw[w] * invBatch * invBatch;
                    float mHat = layer.AdamMW![l][w] / bc1;
                    float vHat = layer.AdamVW![l][w] / bc2;
                    layer.Weights[w] -= lrCorrected * mHat / (MathF.Sqrt(vHat) + eps);
                }

                for (int c = 0; c < layer.OutputChannels; c++)
                {
                    layer.AdamMB![l][c] = beta1 * layer.AdamMB![l][c] + (1f - beta1) * gb[c] * invBatch;
                    layer.AdamVB![l][c] = beta2 * layer.AdamVB![l][c] + (1f - beta2) * gb[c] * gb[c] * invBatch * invBatch;
                    float mHat = layer.AdamMB![l][c] / bc1;
                    float vHat = layer.AdamVB![l][c] / bc2;
                    layer.Biases[c] -= lrCorrected * mHat / (MathF.Sqrt(vHat) + eps);
                }
            }
        }

        return totalMse / (batchSize * expectedOut);
    }

    private void ProcessTrainSample(float[] input, float[] target, float stdpRate, Conv2DTrainScratch scratch)
    {
        int layerCount = _layers.Count;
        scratch.Clear();

        // Forward pass with spike time recording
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

        Array.Sort(inputSpikes, 0, spikeCount, SpikeComparer.Instance);

        var currentSpikes = inputSpikes;
        int currentSpikeCount = spikeCount;

        for (int l = 0; l < layerCount; l++)
        {
            var layer = _layers[l];
            bool isLast = (l == layerCount - 1);
            currentSpikeCount = layer.ForwardTrain(currentSpikes, currentSpikeCount, scratch, l, isLast);
            currentSpikes = scratch.LayerSpikes[l];
        }

        // Compute output error and MSE
        var outputActivations = scratch.LayerActivations[layerCount - 1];
        var outputSpikeTimes = scratch.LayerSpikeTimes[layerCount - 1];
        var outputFired = scratch.NeuronFired[layerCount - 1];
        int outputSize = OutputChannels * OutputHeight * OutputWidth;

        var delta = scratch.DeltaBuffers[layerCount - 1];
        Array.Clear(delta, 0, outputSize);

        for (int j = 0; j < outputSize; j++)
        {
            float err = outputActivations[j] - target[j];
            scratch.MseSum += err * err;

            float act = outputActivations[j];
            bool fired = outputFired[j];
            float surrogate = fired
                ? (act > 0f ? 1.0f : 0.1f)
                : (0.25f / (1.0f + 0.5f * MathF.Abs(act)));
            delta[j] = (2.0f * err / outputSize) * surrogate;
        }

        // Backward pass through layers
        for (int l = layerCount - 1; l >= 0; l--)
        {
            var layer = _layers[l];
            var prevActivations = (l == 0) ? null : scratch.LayerActivations[l - 1];
            var prevSpikeTimes = (l == 0) ? null : scratch.LayerSpikeTimes[l - 1];
            var prevFired = (l == 0) ? null : scratch.NeuronFired[l - 1];
            var prevDelta = (l == 0) ? null : scratch.DeltaBuffers[l - 1];

            int inChannels = layer.InputChannels;
            int inHeight = layer.InputHeight;
            int inWidth = layer.InputWidth;
            int outChannels = layer.OutputChannels;
            int outHeight = layer.OutputHeight;
            int outWidth = layer.OutputWidth;
            int layerInSize = inChannels * inHeight * inWidth;
            int layerOutSize = outChannels * outHeight * outWidth;

            var gw = scratch.GradW[l];
            var gb = scratch.GradB[l];
            var weightMap = layer.WeightMap;
            var inputToOutputMap = layer.InputToOutputMap;

            // Accumulate bias gradients
            for (int j = 0; j < layerOutSize; j++)
            {
                int oc = j % outChannels;
                gb[oc] += delta[j];
            }

            // Accumulate weight gradients (with weight sharing)
            for (int j = 0; j < layerOutSize; j++)
            {
                float dJ = delta[j];
                if (dJ == 0f) continue;

                int oc = j / (outHeight * outWidth);
                int spatialIdx = j % (outHeight * outWidth);
                int oh = spatialIdx / outWidth;
                int ow = spatialIdx % outWidth;

                int inHStart = oh * layer.StrideHeight;
                int inWStart = ow * layer.StrideWidth;
                for (int ic = 0; ic < inChannels; ic++)
                {
                    for (int kh = 0; kh < layer.KernelHeight; kh++)
                    {
                        for (int kw = 0; kw < layer.KernelWidth; kw++)
                        {
                            int ih = inHStart + kh * layer.DilationHeight;
                            int iw = inWStart + kw * layer.DilationWidth;
                            if (ih >= inHeight || iw >= inWidth) continue;

                            int inIdx = (ic * inHeight + ih) * inWidth + iw;
                            if (inIdx >= inputToOutputMap.Length) continue;

                            var targets = inputToOutputMap[inIdx];
                            var weights = weightMap[inIdx];

                            for (int t = 0; t < targets.Length; t++)
                            {
                                if (targets[t] == j)
                                {
                                    float prevAct = (l == 0) ? input[inIdx] : prevActivations![inIdx];
                                    if (prevAct == 0f) continue;

                                    float g = dJ * prevAct;

                                    // STDP modulation
                                    if (stdpRate > 0f && l > 0 && prevSpikeTimes != null)
                                    {
                                        float tPost = outputSpikeTimes[j];
                                        float tPre = prevSpikeTimes[inIdx];
                                        if (!float.IsPositiveInfinity(tPost) && !float.IsPositiveInfinity(tPre))
                                        {
                                            float dt = tPost - tPre;
                                            if (dt > 0f)
                                                g *= 1.0f + stdpRate * MathF.Exp(-dt / 0.25f);
                                            else if (dt < 0f && _config.EnableStdpDepression)
                                                g *= MathF.Max(0.1f, 1.0f - stdpRate * 0.5f * MathF.Exp(dt / 0.25f));
                                        }
                                    }

                                    int weightIdx = ((oc * inChannels + ic) * layer.KernelHeight + kh) * layer.KernelWidth + kw;
                                    gw[weightIdx] += g;

                                    // Propagate delta to previous layer
                                    if (l > 0 && prevDelta != null)
                                    {
                                        prevDelta[inIdx] += dJ * weights[t];
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            // Apply surrogate gradient to previous layer deltas
            if (l > 0 && prevDelta != null && prevActivations != null && prevFired != null)
            {
                for (int i = 0; i < layerInSize; i++)
                {
                    float z = prevActivations[i];
                    bool fired = prevFired[i];
                    float surrogate = fired
                        ? (z > 0f ? 1.0f : 0.1f)
                        : (0.25f / (1.0f + 0.5f * MathF.Abs(z)));
                    prevDelta[i] *= surrogate;
                }
            }

            delta = prevDelta!;
            outputSpikeTimes = prevSpikeTimes!;
        }
    }

    private static void ValidateFiniteValues(ReadOnlySpan<float> values, string paramName)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!float.IsFinite(values[i]))
                throw new ArgumentOutOfRangeException(paramName, values[i], $"El elemento en el índice {i} contiene NaN o Infinito.");
        }
    }
}

// Extended scratch for training with gradient accumulation and spike time tracking
public sealed class Conv2DTrainScratch
{
    public Spike[] InputSpikes { get; }
    public Spike[][] LayerSpikes { get; }
    public float[][] LayerActivations { get; }
    public float[][] LayerSpikeTimes { get; }
    public bool[][] NeuronFired { get; }
    public float[][] DeltaBuffers { get; }
    public float[][] GradW { get; }
    public float[][] GradB { get; }
    public float MseSum { get; set; }
    public long SpikesSum { get; set; }

    public Conv2DTrainScratch(List<NeuromorphicConv2DNetwork.Conv2DLayer> layers)
    {
        int layerCount = layers.Count;
        int maxInput = layers[0].InputChannels * layers[0].InputHeight * layers[0].InputWidth;
        InputSpikes = new Spike[maxInput];

        LayerSpikes = new Spike[layerCount][];
        LayerActivations = new float[layerCount][];
        LayerSpikeTimes = new float[layerCount][];
        NeuronFired = new bool[layerCount][];
        DeltaBuffers = new float[layerCount][];
        GradW = new float[layerCount][];
        GradB = new float[layerCount][];

        for (int i = 0; i < layerCount; i++)
        {
            var layer = layers[i];
            int outSize = layer.OutputChannels * layer.OutputHeight * layer.OutputWidth;
            int weightCount = layer.Weights.Length;

            LayerSpikes[i] = new Spike[outSize];
            LayerActivations[i] = new float[outSize];
            LayerSpikeTimes[i] = new float[outSize];
            NeuronFired[i] = new bool[outSize];
            DeltaBuffers[i] = new float[outSize];
            GradW[i] = new float[weightCount];
            GradB[i] = new float[layer.OutputChannels];
        }
    }

    public void Clear()
    {
        MseSum = 0f;
        SpikesSum = 0;
        for (int l = 0; l < LayerActivations.Length; l++)
        {
            Array.Clear(LayerActivations[l]);
            Array.Clear(LayerSpikeTimes[l]);
            Array.Clear(NeuronFired[l]);
            Array.Clear(DeltaBuffers[l]);
            Array.Clear(GradW[l]);
            Array.Clear(GradB[l]);
        }
    }
}

// Extended Conv2DLayer with training support
public sealed partial class NeuromorphicConv2DNetwork
{
    public sealed partial class Conv2DLayer
    {
        partial void InitializeTraining()
        {
            int weightCount = Weights.Length;
            AdamMW = new float[1][];
            AdamVW = new float[1][];
            AdamMB = new float[1][];
            AdamVB = new float[1][];
            AdamMW[0] = new float[weightCount];
            AdamVW[0] = new float[weightCount];
            AdamMB[0] = new float[OutputChannels];
            AdamVB[0] = new float[OutputChannels];
        }

        public int ForwardTrain(Spike[] inputSpikes, int inputSpikeCount, Conv2DTrainScratch scratch, int layerIdx, bool isLastLayer)
        {
            var outputSpikes = scratch.LayerSpikes[layerIdx];
            var outputActivations = scratch.LayerActivations[layerIdx];
            var outputSpikeTimes = scratch.LayerSpikeTimes[layerIdx];
            var outputFired = scratch.NeuronFired[layerIdx];
            int outputSize = OutputChannels * OutputHeight * OutputWidth;

            Array.Clear(outputActivations, 0, outputSize);
            Array.Clear(outputSpikeTimes, 0, outputSize);
            Array.Clear(outputFired, 0, outputSize);

            float baseThresh = _config.BaseThreshold;
            float timeWindow = _config.TimeWindow;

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

            int outputSpikeCount = 0;
            for (int j = 0; j < outputSize; j++)
            {
                float act = outputActivations[j] + Biases[j % OutputChannels];
                if (act >= baseThresh)
                {
                    outputSpikes[outputSpikeCount++] = new Spike(j, timeWindow, MathF.Abs(act), act >= 0 ? 1 : -1);
                    outputSpikeTimes[j] = timeWindow;
                    outputFired[j] = true;
                }
                else
                {
                    outputSpikeTimes[j] = float.PositiveInfinity;
                    outputFired[j] = false;
                }
            }

            return outputSpikeCount;
        }
    }
}