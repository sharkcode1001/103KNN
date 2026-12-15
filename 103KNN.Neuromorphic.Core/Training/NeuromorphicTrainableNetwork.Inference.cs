using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using _103KNN.Neuromorphic.Core;

namespace _103KNN.Neuromorphic.Training;

public partial class NeuromorphicFeedforwardNetwork
{
    private float[] PredictInternal(ReadOnlySpan<float> input, out NeuromorphicInferenceMetrics metrics)
    {
        var scratch = _scratchLocal.Value!;
        long spikes = ForwardFast(input, scratch, out metrics);
        Interlocked.Exchange(ref _lastSpikesProcessed, spikes);
        Interlocked.Exchange(ref _lastLifFiredCount, metrics.LifFiredCount);
        Interlocked.Exchange(ref _lastPropagatedEventCount, metrics.PropagatedEventCount);
        Interlocked.Exchange(ref _lastSynapticOpsCount, metrics.SynapticOpsCount);
        return (float[])scratch.LayerActs[_layers.Count].Clone();
    }

    public float[] Predict(ReadOnlySpan<float> input) => Predict(input, out _);

    /// <summary>
    /// Ejecuta inferencia sin asignaciones en heap escribiendo el resultado directamente en <paramref name="destination"/>.
    /// </summary>
    public void Predict(ReadOnlySpan<float> input, Span<float> destination) => Predict(input, destination, out _);

    /// <summary>
    /// Ejecuta inferencia sin asignaciones en heap escribiendo el resultado directamente en <paramref name="destination"/>
    /// y devolviendo las métricas independientes de esta llamada.
    /// </summary>
    public void Predict(ReadOnlySpan<float> input, Span<float> destination, out NeuromorphicInferenceMetrics metrics)
    {
        ThrowIfDisposed();
        int expectedIn = _layers[0].InputDim;
        int expectedOut = _layers[^1].OutputDim;
        if (input.Length != expectedIn)
            throw new ArgumentException($"Dimensión de entrada inválida: se esperaban {expectedIn} valores y se recibieron {input.Length}.", nameof(input));
        if (destination.Length < expectedOut)
            throw new ArgumentException($"El buffer de destino debe tener longitud >= {expectedOut}.", nameof(destination));
        ValidateFiniteValues(input, nameof(input));

        EnterReadLockSafe();
        try
        {
            var scratch = _scratchLocal.Value!;
            long spikes = ForwardFast(input, scratch, out metrics);
            Interlocked.Exchange(ref _lastSpikesProcessed, spikes);
            Interlocked.Exchange(ref _lastLifFiredCount, metrics.LifFiredCount);
            Interlocked.Exchange(ref _lastPropagatedEventCount, metrics.PropagatedEventCount);
            Interlocked.Exchange(ref _lastSynapticOpsCount, metrics.SynapticOpsCount);
            scratch.LayerActs[_layers.Count].AsSpan().CopyTo(destination);
        }
        finally
        {
            ExitReadLockSafe();
        }
    }

    /// <summary>
    /// Ejecuta inferencia sobre un lote de muestras con un único read-lock y paralelismo por lote cuando conviene.
    /// </summary>
    /// <remarks>No modifica las métricas globales <c>Last*</c>; para métricas por muestra use <see cref="Predict(ReadOnlySpan{float}, Span{float}, out NeuromorphicInferenceMetrics)"/>.</remarks>
    public float[][] PredictBatch(float[][] inputs)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        int outDim = _layers[^1].OutputDim;
        var results = new float[inputs.Length][];
        for (int i = 0; i < inputs.Length; i++)
            results[i] = new float[outDim];
        PredictBatch(inputs, results, maxDegreeOfParallelism: -1);
        return results;
    }

    /// <summary>
    /// Ejecuta inferencia sobre un lote de muestras escribiendo los resultados en buffers prealocados sin asignaciones por muestra.
    /// </summary>
    /// <remarks>Valida todas las entradas y destinos antes de ejecutar; si falla la validación no escribe ningún destino. No modifica las métricas globales <c>Last*</c>.</remarks>
    public void PredictBatch(float[][] inputs, float[][] destinations)
        => PredictBatch(inputs, destinations, maxDegreeOfParallelism: -1);

    /// <summary>
    /// Ejecuta inferencia sobre un lote de muestras con control explícito de paralelismo (<paramref name="maxDegreeOfParallelism"/>: -1 usa todos los núcleos, 1 fuerza ejecución secuencial).
    /// </summary>
    /// <remarks>Valida todas las entradas y destinos antes de ejecutar; si falla la validación no escribe ningún destino. No modifica las métricas globales <c>Last*</c>.</remarks>
    public void PredictBatch(float[][] inputs, float[][] destinations, int maxDegreeOfParallelism)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(destinations);
        if (maxDegreeOfParallelism == 0 || maxDegreeOfParallelism < -1)
            throw new ArgumentOutOfRangeException(nameof(maxDegreeOfParallelism), maxDegreeOfParallelism, "maxDegreeOfParallelism debe ser -1 o >= 1.");
        if (destinations.Length != inputs.Length)
            throw new ArgumentException($"destinations ({destinations.Length}) debe coincidir con inputs ({inputs.Length}).");
        if (inputs.Length == 0) return;

        int expectedIn = _layers[0].InputDim;
        int expectedOut = _layers[^1].OutputDim;
        for (int i = 0; i < inputs.Length; i++)
        {
            if (inputs[i] == null)
                throw new ArgumentNullException(nameof(inputs), $"La muestra {i} es nula.");
            if (destinations[i] == null)
                throw new ArgumentNullException(nameof(destinations), $"El buffer destino {i} es nulo.");
            if (inputs[i].Length != expectedIn)
                throw new ArgumentException($"La muestra {i} tiene {inputs[i].Length} valores; se esperaban {expectedIn}.", nameof(inputs));
            if (destinations[i].Length < expectedOut)
                throw new ArgumentException($"El buffer destino {i} debe tener longitud >= {expectedOut}.", nameof(destinations));
            ValidateFiniteValues(inputs[i], nameof(inputs));
        }

        EnterReadLockSafe();
        try
        {
            int outLen = expectedOut;
            if (maxDegreeOfParallelism != 1 && inputs.Length >= 16 && Environment.ProcessorCount > 1)
            {
                var options = new ParallelOptions { MaxDegreeOfParallelism = maxDegreeOfParallelism };
                Parallel.For(0, inputs.Length, options, i =>
                {
                    var scratch = _scratchLocal.Value!;
                    _ = ForwardFast(inputs[i], scratch, out _);
                    scratch.LayerActs[_layers.Count].AsSpan(0, outLen).CopyTo(destinations[i]);
                });
            }
            else
            {
                var scratch = _scratchLocal.Value!;
                for (int i = 0; i < inputs.Length; i++)
                {
                    _ = ForwardFast(inputs[i], scratch, out _);
                    scratch.LayerActs[_layers.Count].AsSpan(0, outLen).CopyTo(destinations[i]);
                }
            }
        }
        finally
        {
            ExitReadLockSafe();
        }
    }

    /// <summary>
    /// Ejecuta inferencia devolviendo las métricas independientes de esta llamada concreta.
    /// </summary>
    public float[] Predict(ReadOnlySpan<float> input, out NeuromorphicInferenceMetrics metrics)
    {
        ThrowIfDisposed();
        int expectedIn = _layers[0].InputDim;
        if (input.Length != expectedIn)
            throw new ArgumentException($"Dimensión de entrada inválida: se esperaban {expectedIn} valores y se recibieron {input.Length}.", nameof(input));
        ValidateFiniteValues(input, nameof(input));

        EnterReadLockSafe();
        try
        {
            return PredictInternal(input, out metrics);
        }
        finally
        {
            ExitReadLockSafe();
        }
    }

    /// <summary>
    /// Predice en escala original aplicando automáticamente los rangos Min/Max guardados en el modelo.
    /// </summary>
    public float[] PredictRaw(ReadOnlySpan<float> rawInput) => PredictRaw(rawInput, out _);

    /// <summary>
    /// Predice en escala original devolviendo las métricas independientes de esta llamada concreta.
    /// </summary>
    public float[] PredictRaw(ReadOnlySpan<float> rawInput, out NeuromorphicInferenceMetrics metrics)
    {
        ThrowIfDisposed();
        int expectedIn = _layers[0].InputDim;
        int expectedOut = _layers[^1].OutputDim;
        if (rawInput.Length != expectedIn)
            throw new ArgumentException($"Dimensión de entrada inválida: se esperaban {expectedIn} valores y se recibieron {rawInput.Length}.", nameof(rawInput));
        ValidateFiniteValues(rawInput, nameof(rawInput));

        if ((MinIn == null) != (MaxIn == null))
            throw new InvalidOperationException("MinIn y MaxIn deben estar ambos definidos o ambos nulos.");
        if (MinIn != null && (MinIn.Length != expectedIn || MaxIn!.Length != expectedIn))
            throw new InvalidOperationException($"Las escalas MinIn/MaxIn deben tener longitud {expectedIn}.");

        if ((MinOut == null) != (MaxOut == null))
            throw new InvalidOperationException("MinOut y MaxOut deben estar ambos definidos o ambos nulos.");
        if (MinOut != null && (MinOut.Length != expectedOut || MaxOut!.Length != expectedOut))
            throw new InvalidOperationException($"Las escalas MinOut/MaxOut deben tener longitud {expectedOut}.");

        const int StackAllocThreshold = 256;
        float[]? rented = expectedIn > StackAllocThreshold ? ArrayPool<float>.Shared.Rent(expectedIn) : null;
        try
        {
            Span<float> scaled = rented != null
                ? rented.AsSpan(0, expectedIn)
                : stackalloc float[expectedIn];

            if (MinIn != null && MaxIn != null)
            {
                for (int i = 0; i < expectedIn; i++)
                {
                    float range = MaxIn[i] - MinIn[i];
                    scaled[i] = range == 0f ? 0f : (rawInput[i] - MinIn[i]) / range;
                }
            }
            else
            {
                rawInput.CopyTo(scaled);
            }

            float[] pred;
            EnterReadLockSafe();
            try
            {
                pred = PredictInternal(scaled, out metrics);
            }
            finally
            {
                ExitReadLockSafe();
            }

            if (MinOut != null && MaxOut != null)
            {
                for (int k = 0; k < expectedOut; k++)
                {
                    float range = MaxOut[k] - MinOut[k];
                    pred[k] = (pred[k] * range) + MinOut[k];
                }
            }
            return pred;
        }
        finally
        {
            if (rented != null)
                ArrayPool<float>.Shared.Return(rented);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ComputeTimeDecay(float dt, float decay, float logDecay, float[] lut, float invStep, float timeWindow)
    {
        if (dt <= 0f || decay >= 1f) return 1f;
        if (decay <= 0f) return 0f;
        if (dt < timeWindow)
        {
            float fIdx = dt * invStep;
            int idx = (int)fIdx;
            float frac = fIdx - idx;
            return lut[idx] + frac * (lut[idx + 1] - lut[idx]);
        }
        return MathF.Exp(dt * logDecay);
    }

    /// <summary>
    /// Camino rápido de propagación hacia adelante sobre arreglos planos 1D en <see cref="ThreadScratch"/>.
    /// </summary>
    /// <remarks>
    /// Diferencias respecto a <see cref="Neurons.CognitiveLifNeuron"/>:
    /// <list type="bullet">
    /// <item><description>Opera directamente sobre buffers planos (<c>voltages</c>, <c>thresholds</c>, <c>lastTimes</c>, <c>fired</c>) sin invocar las instancias de <see cref="SpikingLayerState.Neurons"/>.</description></item>
    /// <item><description>No aplica inhibición lateral entre neuronas competidoras ni el paso discreto <see cref="Neurons.CognitiveLifNeuron.Step"/>.</description></item>
    /// <item><description>Evalúa el disparo LIF y el cierre de ventana temporal (<c>timeWindow</c> + sesgo) sobre <c>voltages[j]</c>, mientras que acumula <c>net[j]</c> de forma lineal para calcular la amplitud propagada y el surrogate gradient.</description></item>
    /// </list>
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private long ForwardFast(ReadOnlySpan<float> input, ThreadScratch scratch, out NeuromorphicInferenceMetrics metrics)
    {
        int layerCount = _layers.Count;
        float[] inputBuf = scratch.LayerActs[0];
        float[] inputTimes = scratch.LayerSpikeTimes[0];
        Spike[] spikeBuf0 = scratch.SpikeBuffers[0];

        bool useGlobalScale = _config.EncodingMode == TimeToFirstSpikeMode.GlobalScale;
        int currentSpikeCount = 0;
        float timeWindow = _config.TimeWindow;

        if (useGlobalScale)
        {
            float invMaxVal = 1.0f / MathF.Max(_config.GlobalEncodingScale, 1e-6f);
            for (int i = 0; i < input.Length; i++)
            {
                float val = input[i];
                inputBuf[i] = val;
                if (val == 0f)
                {
                    inputTimes[i] = float.PositiveInfinity;
                    continue;
                }
                float normalized = Math.Clamp(MathF.Abs(val) * invMaxVal, 0f, 1f);
                float t = timeWindow * (1.0f - normalized);
                inputTimes[i] = t;
                spikeBuf0[currentSpikeCount++] = new Spike(i, t, normalized, val >= 0 ? 1 : -1);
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
            float invMaxVal = 1.0f / maxVal;
            for (int i = 0; i < input.Length; i++)
            {
                float val = inputBuf[i];
                if (val == 0f)
                {
                    inputTimes[i] = float.PositiveInfinity;
                    continue;
                }
                float normalized = Math.Clamp(MathF.Abs(val) * invMaxVal, 0f, 1f);
                float t = timeWindow * (1.0f - normalized);
                inputTimes[i] = t;
                spikeBuf0[currentSpikeCount++] = new Spike(i, t, normalized, val >= 0 ? 1 : -1);
            }
        }

        long totalSpikes = currentSpikeCount;
        long lifFiredCount = 0;
        long propagatedEventCount = currentSpikeCount;
        long synapticOpsCount = 0;

        Spike[] currentSpikes = spikeBuf0;
        float[] currentValues = inputBuf;

        float baseThresh = _config.BaseThreshold;
        float decay = _config.MembraneDecay;
        float threshDecay = _config.ThresholdDecay;
        float adaptRate = _config.ThresholdAdaptationRate;
        float logDecay = decay > 0f ? MathF.Log(decay) : float.NegativeInfinity;
        float logThreshDecay = threshDecay > 0f ? MathF.Log(threshDecay) : float.NegativeInfinity;
        float[] decayLut = _decayLut;
        float[] threshLut = _threshDecayLut;
        float lutInvStep = _lutInvStep;
        bool strictSpiking = _config.ExecutionMode == NeuromorphicExecutionMode.StrictSpiking;

        for (int l = 0; l < layerCount; l++)
        {
            var layer = _layers[l];
            int inDim = layer.InputDim;
            int outDim = layer.OutputDim;
            bool isOutputLayer = (l == layerCount - 1);

            float[] net = scratch.LayerNets[l];
            float[] act = scratch.LayerActs[l + 1];
            float[] times = scratch.LayerSpikeTimes[l + 1];
            float[] voltages = scratch.NeuronVoltage[l];
            float[] thresholds = scratch.NeuronThreshold[l];
            float[] lastTimes = scratch.NeuronLastTimestamp[l];
            bool[] fired = scratch.NeuronFired[l];
            float[]? wTArr = layer.WeightsT;
            int vecLen = Vector<float>.Count;
            bool useSimdDense = wTArr != null && Vector.IsHardwareAccelerated && outDim >= vecLen;

            if (isOutputLayer)
                Array.Clear(net);
            else
            {
                Array.Clear(voltages);
                Array.Clear(fired);
            }
            for (int j = 0; j < outDim; j++)
            {
                thresholds[j] = baseThresh;
                times[j] = float.PositiveInfinity;
            }

            if (isOutputLayer && useSimdDense)
            {
                for (int s = 0; s < currentSpikeCount; s++)
                {
                    var sp = currentSpikes[s];
                    int pre = sp.FeatureIndex;
                    if ((uint)pre >= (uint)inDim) continue;

                    float val = currentValues[pre];
                    synapticOpsCount += outDim;
                    int rowT = pre * outDim;
                    var vVal = new Vector<float>(val);
                    int j = 0;
                    for (; j <= outDim - vecLen; j += vecLen)
                    {
                        var vNet = new Vector<float>(net, j) + new Vector<float>(wTArr!, rowT + j) * vVal;
                        vNet.CopyTo(net, j);
                    }
                    for (; j < outDim; j++)
                        net[j] += wTArr![rowT + j] * val;
                }
            }
            else if (useSimdDense)
            {
                // Single-accumulator membrane projection (decay evaluated once per presynaptic spike)
                for (int s = 0; s < currentSpikeCount; s++)
                {
                    var sp = currentSpikes[s];
                    int pre = sp.FeatureIndex;
                    if ((uint)pre >= (uint)inDim) continue;

                    float val = currentValues[pre];
                    float decayedVal = val * ComputeTimeDecay(timeWindow - sp.Timestamp, decay, logDecay, decayLut, lutInvStep, timeWindow);
                    synapticOpsCount += outDim;
                    int rowT = pre * outDim;
                    var vDec = new Vector<float>(decayedVal);

                    int j = 0;
                    for (; j <= outDim - vecLen; j += vecLen)
                    {
                        var vW = new Vector<float>(wTArr!, rowT + j);
                        (new Vector<float>(voltages, j) + vW * vDec).CopyTo(voltages, j);
                    }
                    for (; j < outDim; j++)
                        voltages[j] += wTArr![rowT + j] * decayedVal;
                }
            }
            else if (wTArr != null)
            {
                for (int s = 0; s < currentSpikeCount; s++)
                {
                    var sp = currentSpikes[s];
                    int pre = sp.FeatureIndex;
                    if ((uint)pre >= (uint)inDim) continue;

                    float val = currentValues[pre];
                    synapticOpsCount += outDim;
                    int rowT = pre * outDim;

                    if (isOutputLayer)
                    {
                        for (int j = 0; j < outDim; j++)
                            net[j] += wTArr[rowT + j] * val;
                    }
                    else
                    {
                        float decayedVal = val * ComputeTimeDecay(timeWindow - sp.Timestamp, decay, logDecay, decayLut, lutInvStep, timeWindow);
                        for (int j = 0; j < outDim; j++)
                            voltages[j] += wTArr[rowT + j] * decayedVal;
                    }
                }
            }
            else
            {
                int[] fOffsets = layer.ForwardOffsets!;
                int[] fTargets = layer.ForwardTargets!;
                float[] fWeights = layer.ForwardWeights!;

                for (int s = 0; s < currentSpikeCount; s++)
                {
                    var sp = currentSpikes[s];
                    int pre = sp.FeatureIndex;
                    if ((uint)pre >= (uint)inDim) continue;

                    float val = currentValues[pre];
                    int fStart = fOffsets[pre];
                    int fEnd = fOffsets[pre + 1];
                    synapticOpsCount += (fEnd - fStart);

                    if (isOutputLayer)
                    {
                        for (int k = fStart; k < fEnd; k++)
                            net[fTargets[k]] += fWeights[k] * val;
                    }
                    else
                    {
                        float decayedVal = val * ComputeTimeDecay(timeWindow - sp.Timestamp, decay, logDecay, decayLut, lutInvStep, timeWindow);
                        for (int k = fStart; k < fEnd; k++)
                            voltages[fTargets[k]] += fWeights[k] * decayedVal;
                    }
                }
            }

            Spike[] nextSpikes = scratch.SpikeBuffers[l + 1];
            int nextSpikeCount = 0;

            if (isOutputLayer)
            {
                for (int j = 0; j < outDim; j++)
                {
                    float z = net[j] + layer.Biases[j];
                    net[j] = z;
                    float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(z, -20f, 20f)));
                    act[j] = 1.2f * sig - 0.1f;
                }
            }
            else
            {
                for (int j = 0; j < outDim; j++)
                {
                    float v = voltages[j] + layer.Biases[j];
                    net[j] = v;
                    if (v >= thresholds[j])
                    {
                        fired[j] = true;
                        times[j] = timeWindow * Math.Clamp(thresholds[j] / MathF.Max(v, thresholds[j]), 0f, 1f);
                        totalSpikes++;
                        lifFiredCount++;
                    }

                    if (strictSpiking)
                    {
                        float a = fired[j] ? (v > 0f ? v : 0.1f * v) : 0.0f;
                        act[j] = a;

                        if (fired[j] && MathF.Abs(a) > 1e-4f)
                        {
                            nextSpikes[nextSpikeCount++] = new Spike(j, times[j], MathF.Abs(a), a >= 0 ? 1 : -1);
                        }
                    }
                    else
                    {
                        float a = fired[j]
                            ? (v > 0f ? v : 0.1f * v)
                            : (v > 0f ? 0.25f * v : 0.05f * v);
                        act[j] = a;

                        if (MathF.Abs(a) > 1e-4f)
                        {
                            float t = float.IsPositiveInfinity(times[j]) ? timeWindow : times[j];
                            nextSpikes[nextSpikeCount++] = new Spike(j, t, MathF.Abs(a), a >= 0 ? 1 : -1);
                        }
                    }
                }
            }

            if (!isOutputLayer)
                propagatedEventCount += nextSpikeCount;

            currentSpikes = nextSpikes;
            currentSpikeCount = nextSpikeCount;
            currentValues = act;
        }

        metrics = new NeuromorphicInferenceMetrics(lifFiredCount, propagatedEventCount, synapticOpsCount);
        return totalSpikes;
    }

    /// <summary>
    /// Runs forward pass and returns activations of a specific layer output (0-indexed:
    /// 0 = first hidden layer, <c>Layers.Count - 1</c> = output layer).
    /// </summary>
    public float[] GetLayerActivations(ReadOnlySpan<float> input, int layerIndex)
    {
        ThrowIfDisposed();
        int expectedIn = _layers[0].InputDim;
        if (input.Length != expectedIn)
            throw new ArgumentException($"Dimensión de entrada inválida: se esperaban {expectedIn} valores y se recibieron {input.Length}.", nameof(input));
        ValidateFiniteValues(input, nameof(input));
        if (layerIndex < 0 || layerIndex >= _layers.Count)
            throw new ArgumentOutOfRangeException(nameof(layerIndex), $"Layer index must be in [0, {_layers.Count - 1}]");

        EnterReadLockSafe();
        try
        {
            var scratch = _scratchLocal.Value!;
            _ = ForwardFast(input, scratch, out _);
            return (float[])scratch.LayerActs[layerIndex + 1].Clone();
        }
        finally
        {
            ExitReadLockSafe();
        }
    }

    /// <summary>
    /// Gets the weights and biases for a specific layer (for custom forward passes).
    /// </summary>
    public (float[] Weights, float[] Biases, int[][] ConnectedTargets, int InputDim, int OutputDim) GetLayerParams(int layerIndex)
    {
        ThrowIfDisposed();
        if (layerIndex < 0 || layerIndex >= _layers.Count)
            throw new ArgumentOutOfRangeException(nameof(layerIndex));

        var layer = _layers[layerIndex];
        return (layer.Weights, layer.Biases, layer.ConnectedTargets, layer.InputDim, layer.OutputDim);
    }

    /// <summary>
    /// Compila una instantánea inmutable de solo inferencia sin buffers de entrenamiento, locks ni métricas globales.
    /// </summary>
    public FrozenNeuromorphicNetwork Freeze()
    {
        ThrowIfDisposed();
        EnterReadLockSafe();
        try
        {
            var frozenLayers = new FrozenNeuromorphicNetwork.FrozenLayer[_layers.Count];
            for (int l = 0; l < _layers.Count; l++)
            {
                var src = _layers[l];
                frozenLayers[l] = new FrozenNeuromorphicNetwork.FrozenLayer(
                    src.InputDim,
                    src.OutputDim,
                    src.IsFullyConnected,
                    src.IsFullyConnected ? src.WeightsT : null,
                    src.IsFullyConnected ? null : src.ForwardOffsets,
                    src.IsFullyConnected ? null : src.ForwardTargets,
                    src.IsFullyConnected ? null : src.ForwardWeights,
                    src.Biases);
            }
            return new FrozenNeuromorphicNetwork(
                frozenLayers,
                _config,
                _decayLut,
                _lutInvStep,
                MinIn,
                MaxIn,
                MinOut,
                MaxOut);
        }
        finally
        {
            ExitReadLockSafe();
        }
    }
}
