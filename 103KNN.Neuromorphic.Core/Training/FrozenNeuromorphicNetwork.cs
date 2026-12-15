using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using _103KNN.Neuromorphic.Core;

namespace _103KNN.Neuromorphic.Training;

/// <summary>
/// Instantánea inmutable y compacta de solo inferencia compilada mediante <see cref="NeuromorphicFeedforwardNetwork.Freeze"/>.
/// No retiene buffers de entrenamiento ni mapas de conectividad, ni usa locks o métricas globales por llamada.
/// </summary>
public sealed class FrozenNeuromorphicNetwork : IDisposable
{
    internal sealed class FrozenLayer
    {
        public readonly int InputDim;
        public readonly int OutputDim;
        public readonly bool IsFullyConnected;
        public readonly float[]? WeightsT;
        public readonly int[]? ForwardOffsets;
        public readonly int[]? ForwardTargets;
        public readonly float[]? ForwardWeights;
        public readonly float[] Biases;

        public FrozenLayer(
            int inputDim,
            int outputDim,
            bool isFullyConnected,
            float[]? weightsT,
            int[]? forwardOffsets,
            int[]? forwardTargets,
            float[]? forwardWeights,
            float[] biases)
        {
            InputDim = inputDim;
            OutputDim = outputDim;
            IsFullyConnected = isFullyConnected;
            WeightsT = weightsT != null ? (float[])weightsT.Clone() : null;
            ForwardOffsets = forwardOffsets != null ? (int[])forwardOffsets.Clone() : null;
            ForwardTargets = forwardTargets != null ? (int[])forwardTargets.Clone() : null;
            ForwardWeights = forwardWeights != null ? (float[])forwardWeights.Clone() : null;
            Biases = (float[])biases.Clone();
        }
    }

    private sealed class FrozenScratch
    {
        public readonly float[][] LayerActs;
        public readonly float[] Accumulator;
        public int[] ActiveIndicesA;
        public int[] ActiveIndicesB;
        public float[] ActiveTimesA;
        public float[] ActiveTimesB;

        public FrozenScratch(FrozenLayer[] layers)
        {
            int count = layers.Length;
            LayerActs = new float[count + 1][];
            LayerActs[0] = new float[layers[0].InputDim];
            int maxDim = layers[0].InputDim;
            int maxOut = 0;
            for (int l = 0; l < count; l++)
            {
                int outD = layers[l].OutputDim;
                LayerActs[l + 1] = new float[outD];
                if (outD > maxDim) maxDim = outD;
                if (outD > maxOut) maxOut = outD;
            }
            Accumulator = new float[maxOut];
            ActiveIndicesA = new int[maxDim];
            ActiveIndicesB = new int[maxDim];
            ActiveTimesA = new float[maxDim];
            ActiveTimesB = new float[maxDim];
        }
    }

    private readonly FrozenLayer[] _layers;
    private readonly float _timeWindow;
    private readonly float _baseThreshold;
    private readonly float _decay;
    private readonly float _logDecay;
    private readonly float[] _decayLut;
    private readonly float _lutInvStep;
    private readonly bool _strictSpiking;
    private readonly bool _useGlobalScale;
    private readonly float _invGlobalScale;
    private readonly float[]? _minIn;
    private readonly float[]? _maxIn;
    private readonly float[]? _minOut;
    private readonly float[]? _maxOut;
    private readonly ThreadLocal<FrozenScratch> _scratchLocal;
    private bool _disposed;

    public int InputDim => _layers[0].InputDim;
    public int OutputDim => _layers[^1].OutputDim;
    public int LayerCount => _layers.Length;

    internal FrozenNeuromorphicNetwork(
        FrozenLayer[] layers,
        CognitiveConfig config,
        float[] decayLut,
        float lutInvStep,
        float[]? minIn,
        float[]? maxIn,
        float[]? minOut,
        float[]? maxOut)
    {
        _layers = layers;

        _timeWindow = config.TimeWindow;
        _baseThreshold = config.BaseThreshold;
        _decay = config.MembraneDecay;
        _logDecay = _decay > 0f ? MathF.Log(_decay) : float.NegativeInfinity;
        _decayLut = (float[])decayLut.Clone();
        _lutInvStep = lutInvStep;
        _strictSpiking = config.ExecutionMode == NeuromorphicExecutionMode.StrictSpiking;
        _useGlobalScale = config.EncodingMode == TimeToFirstSpikeMode.GlobalScale;
        _invGlobalScale = 1.0f / MathF.Max(config.GlobalEncodingScale, 1e-6f);
        _minIn = minIn != null ? (float[])minIn.Clone() : null;
        _maxIn = maxIn != null ? (float[])maxIn.Clone() : null;
        _minOut = minOut != null ? (float[])minOut.Clone() : null;
        _maxOut = maxOut != null ? (float[])maxOut.Clone() : null;
        _scratchLocal = new ThreadLocal<FrozenScratch>(() => new FrozenScratch(_layers));
    }

    public float[] Predict(ReadOnlySpan<float> input)
    {
        var result = new float[OutputDim];
        Predict(input, result);
        return result;
    }

    /// <summary>
    /// Ejecuta inferencia congelada sin asignaciones en heap, sin locks ni métricas globales.
    /// El llamador garantiza valores finitos y ausencia de <see cref="Dispose"/> concurrente.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Predict(ReadOnlySpan<float> input, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (input.Length != _layers[0].InputDim)
            throw new ArgumentException($"Dimensión de entrada inválida: se esperaban {_layers[0].InputDim} valores y se recibieron {input.Length}.", nameof(input));
        if (destination.Length < _layers[^1].OutputDim)
            throw new ArgumentException($"El buffer de destino debe tener longitud >= {_layers[^1].OutputDim}.", nameof(destination));

        var scratch = _scratchLocal.Value!;
        ForwardFrozen(input, scratch);
        scratch.LayerActs[_layers.Length].AsSpan(0, _layers[^1].OutputDim).CopyTo(destination);
    }

    public void PredictBatch(float[][] inputs, float[][] destinations, int maxDegreeOfParallelism = -1)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(destinations);
        if (maxDegreeOfParallelism == 0 || maxDegreeOfParallelism < -1)
            throw new ArgumentOutOfRangeException(nameof(maxDegreeOfParallelism));
        if (destinations.Length != inputs.Length)
            throw new ArgumentException("destinations debe coincidir en longitud con inputs.");
        if (inputs.Length == 0) return;

        int inD = InputDim;
        int outD = OutputDim;
        for (int i = 0; i < inputs.Length; i++)
        {
            if (inputs[i] == null) throw new ArgumentNullException(nameof(inputs));
            if (destinations[i] == null) throw new ArgumentNullException(nameof(destinations));
            if (inputs[i].Length != inD) throw new ArgumentException($"Muestra {i} inválida.", nameof(inputs));
            if (destinations[i].Length < outD) throw new ArgumentException($"Destino {i} insuficiente.", nameof(destinations));
        }

        if (maxDegreeOfParallelism != 1 && inputs.Length >= 16 && Environment.ProcessorCount > 1)
        {
            var opts = new ParallelOptions { MaxDegreeOfParallelism = maxDegreeOfParallelism };
            Parallel.For(0, inputs.Length, opts, i =>
            {
                var scratch = _scratchLocal.Value!;
                ForwardFrozen(inputs[i], scratch);
                scratch.LayerActs[_layers.Length].AsSpan(0, outD).CopyTo(destinations[i]);
            });
        }
        else
        {
            var scratch = _scratchLocal.Value!;
            for (int i = 0; i < inputs.Length; i++)
            {
                ForwardFrozen(inputs[i], scratch);
                scratch.LayerActs[_layers.Length].AsSpan(0, outD).CopyTo(destinations[i]);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ForwardFrozen(ReadOnlySpan<float> input, FrozenScratch scratch)
    {
        float[] inputBuf = scratch.LayerActs[0];
        int[] activeIdx = scratch.ActiveIndicesA;
        float[] activeTimes = scratch.ActiveTimesA;
        int[] nextIdx = scratch.ActiveIndicesB;
        float[] nextTimes = scratch.ActiveTimesB;
        int activeCount = 0;
        float timeWindow = _timeWindow;

        if (_useGlobalScale)
        {
            float invScale = _invGlobalScale;
            for (int i = 0; i < input.Length; i++)
            {
                float val = input[i];
                inputBuf[i] = val;
                if (val == 0f) continue;
                float norm = Math.Clamp(MathF.Abs(val) * invScale, 0f, 1f);
                activeIdx[activeCount] = i;
                activeTimes[activeCount] = timeWindow * (1.0f - norm);
                activeCount++;
            }
        }
        else
        {
            float maxVal = 0.00001f;
            for (int i = 0; i < input.Length; i++)
            {
                float v = input[i];
                inputBuf[i] = v;
                float abs = MathF.Abs(v);
                if (abs > maxVal) maxVal = abs;
            }
            float invScale = 1.0f / maxVal;
            for (int i = 0; i < input.Length; i++)
            {
                float val = inputBuf[i];
                if (val == 0f) continue;
                float norm = Math.Clamp(MathF.Abs(val) * invScale, 0f, 1f);
                activeIdx[activeCount] = i;
                activeTimes[activeCount] = timeWindow * (1.0f - norm);
                activeCount++;
            }
        }

        float[] currentValues = inputBuf;
        float[] acc = scratch.Accumulator;
        int vecLen = Vector<float>.Count;
        int layerCount = _layers.Length;

        for (int l = 0; l < layerCount; l++)
        {
            var layer = _layers[l];
            int inDim = layer.InputDim;
            int outDim = layer.OutputDim;
            bool isOutputLayer = (l == layerCount - 1);
            float[] act = scratch.LayerActs[l + 1];
            float[]? wTArr = layer.WeightsT;
            bool useSimdDense = wTArr != null && Vector.IsHardwareAccelerated && outDim >= vecLen;

            Array.Clear(acc, 0, outDim);

            if (isOutputLayer && useSimdDense)
            {
                for (int s = 0; s < activeCount; s++)
                {
                    int pre = activeIdx[s];
                    float val = currentValues[pre];
                    int rowT = pre * outDim;
                    var vVal = new Vector<float>(val);
                    int j = 0;
                    for (; j <= outDim - vecLen; j += vecLen)
                        (new Vector<float>(acc, j) + new Vector<float>(wTArr!, rowT + j) * vVal).CopyTo(acc, j);
                    for (; j < outDim; j++)
                        acc[j] += wTArr![rowT + j] * val;
                }
            }
            else if (useSimdDense)
            {
                for (int s = 0; s < activeCount; s++)
                {
                    int pre = activeIdx[s];
                    float decayedVal = currentValues[pre] * ComputeTimeDecay(timeWindow - activeTimes[s]);
                    int rowT = pre * outDim;
                    var vDec = new Vector<float>(decayedVal);
                    int j = 0;
                    for (; j <= outDim - vecLen; j += vecLen)
                        (new Vector<float>(acc, j) + new Vector<float>(wTArr!, rowT + j) * vDec).CopyTo(acc, j);
                    for (; j < outDim; j++)
                        acc[j] += wTArr![rowT + j] * decayedVal;
                }
            }
            else if (wTArr != null)
            {
                for (int s = 0; s < activeCount; s++)
                {
                    int pre = activeIdx[s];
                    float effVal = isOutputLayer
                        ? currentValues[pre]
                        : currentValues[pre] * ComputeTimeDecay(timeWindow - activeTimes[s]);
                    int rowT = pre * outDim;
                    for (int j = 0; j < outDim; j++)
                        acc[j] += wTArr[rowT + j] * effVal;
                }
            }
            else
            {
                int[] fOffsets = layer.ForwardOffsets!;
                int[] fTargets = layer.ForwardTargets!;
                float[] fWeights = layer.ForwardWeights!;
                for (int s = 0; s < activeCount; s++)
                {
                    int pre = activeIdx[s];
                    float effVal = isOutputLayer
                        ? currentValues[pre]
                        : currentValues[pre] * ComputeTimeDecay(timeWindow - activeTimes[s]);
                    int fStart = fOffsets[pre];
                    int fEnd = fOffsets[pre + 1];
                    for (int k = fStart; k < fEnd; k++)
                        acc[fTargets[k]] += fWeights[k] * effVal;
                }
            }

            float[] biases = layer.Biases;
            if (isOutputLayer)
            {
                for (int j = 0; j < outDim; j++)
                {
                    float z = acc[j] + biases[j];
                    float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(z, -20f, 20f)));
                    act[j] = 1.2f * sig - 0.1f;
                }
            }
            else
            {
                int nextCount = 0;
                float baseThresh = _baseThreshold;
                if (_strictSpiking)
                {
                    for (int j = 0; j < outDim; j++)
                    {
                        float v = acc[j] + biases[j];
                        if (v >= baseThresh)
                        {
                            float a = v > 0f ? v : 0.1f * v;
                            act[j] = a;
                            if (MathF.Abs(a) > 1e-4f)
                            {
                                nextIdx[nextCount] = j;
                                nextTimes[nextCount] = timeWindow * Math.Clamp(baseThresh / MathF.Max(v, baseThresh), 0f, 1f);
                                nextCount++;
                            }
                        }
                        else
                        {
                            act[j] = 0f;
                        }
                    }
                }
                else
                {
                    for (int j = 0; j < outDim; j++)
                    {
                        float v = acc[j] + biases[j];
                        bool fired = v >= baseThresh;
                        float a = fired
                            ? (v > 0f ? v : 0.1f * v)
                            : (v > 0f ? 0.25f * v : 0.05f * v);
                        act[j] = a;
                        if (MathF.Abs(a) > 1e-4f)
                        {
                            nextIdx[nextCount] = j;
                            nextTimes[nextCount] = fired
                                ? timeWindow * Math.Clamp(baseThresh / MathF.Max(v, baseThresh), 0f, 1f)
                                : timeWindow;
                            nextCount++;
                        }
                    }
                }

                activeCount = nextCount;
                (activeIdx, nextIdx) = (nextIdx, activeIdx);
                (activeTimes, nextTimes) = (nextTimes, activeTimes);
                currentValues = act;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private float ComputeTimeDecay(float dt)
    {
        if (dt <= 0f || _decay >= 1f) return 1f;
        if (_decay <= 0f) return 0f;
        if (dt < _timeWindow)
        {
            float fIdx = dt * _lutInvStep;
            int idx = (int)fIdx;
            float frac = fIdx - idx;
            return _decayLut[idx] + frac * (_decayLut[idx + 1] - _decayLut[idx]);
        }
        return MathF.Exp(dt * _logDecay);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _scratchLocal.Dispose();
    }
}
