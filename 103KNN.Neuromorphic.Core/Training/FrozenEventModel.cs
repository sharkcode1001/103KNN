using System;
using System.Runtime.CompilerServices;
using _103KNN.Neuromorphic.Core;

namespace _103KNN.Neuromorphic.Training;

/// <summary>
/// Estado mutable aislado por stream para ejecutar inferencia concurrente sobre un <see cref="FrozenEventModel"/> compartido.
/// </summary>
public sealed class EventStreamState
{
    internal readonly float[][] Voltages;
    internal readonly float[][] Thresholds;
    internal readonly float[][] LastTimestamps;
    internal readonly float[][] RefractoryUntil;
    internal readonly float[] OutputCache;
    internal GradedEvent[] BufA;
    internal GradedEvent[] BufB;
    private readonly float _baseThreshold;

    internal EventStreamState(int[] outputDims, float baseThreshold, int initialBufSize)
    {
        _baseThreshold = baseThreshold;
        int n = outputDims.Length;
        Voltages = new float[n][];
        Thresholds = new float[n][];
        LastTimestamps = new float[n][];
        RefractoryUntil = new float[n][];
        for (int l = 0; l < n; l++)
        {
            int w = outputDims[l];
            Voltages[l] = new float[w];
            Thresholds[l] = new float[w];
            LastTimestamps[l] = new float[w];
            RefractoryUntil[l] = new float[w];
            Array.Fill(Thresholds[l], baseThreshold);
            Array.Fill(RefractoryUntil[l], -1f);
        }
        OutputCache = new float[outputDims[^1]];
        BufA = new GradedEvent[initialBufSize];
        BufB = new GradedEvent[initialBufSize];
    }

    public void Reset()
    {
        for (int l = 0; l < Voltages.Length; l++)
        {
            Array.Clear(Voltages[l]);
            Array.Fill(Thresholds[l], _baseThreshold);
            Array.Clear(LastTimestamps[l]);
            Array.Fill(RefractoryUntil[l], -1f);
        }
        Array.Clear(OutputCache);
    }

    public EventNetworkState Snapshot()
    {
        int n = Voltages.Length;
        var v = new float[n][];
        var th = new float[n][];
        var lt = new float[n][];
        var rf = new float[n][];
        for (int l = 0; l < n; l++)
        {
            v[l] = (float[])Voltages[l].Clone();
            th[l] = (float[])Thresholds[l].Clone();
            lt[l] = (float[])LastTimestamps[l].Clone();
            rf[l] = (float[])RefractoryUntil[l].Clone();
        }
        return new EventNetworkState(v, th, lt, rf, (float[])OutputCache.Clone());
    }

    public void Restore(EventNetworkState snapshot)
    {
        ArgumentNullException.ThrowIfNull(snapshot);
        if (snapshot.Voltages.Length != Voltages.Length)
            throw new ArgumentException("El snapshot no coincide con el modelo.");
        for (int l = 0; l < Voltages.Length; l++)
        {
            Array.Copy(snapshot.Voltages[l], Voltages[l], Voltages[l].Length);
            Array.Copy(snapshot.Thresholds[l], Thresholds[l], Thresholds[l].Length);
            Array.Copy(snapshot.LastTimestamps[l], LastTimestamps[l], LastTimestamps[l].Length);
            Array.Copy(snapshot.RefractoryUntil[l], RefractoryUntil[l], RefractoryUntil[l].Length);
        }
        Array.Copy(snapshot.OutputCache, OutputCache, OutputCache.Length);
    }
}

/// <summary>
/// Modelo temporal inmutable y compacto compilado mediante <see cref="NeuromorphicEventNetwork.FreezeTemporal"/>.
/// Seguro para compartir entre múltiples hilos siempre que cada hilo/stream use su propio <see cref="EventStreamState"/>.
/// </summary>
public sealed class FrozenEventModel
{
    internal sealed class FrozenEventLayer
    {
        public readonly int InputDim;
        public readonly int OutputDim;
        public readonly bool IsFullyConnected;
        public readonly float[]? WeightsT;
        public readonly int[]? ForwardOffsets;
        public readonly int[]? ForwardTargets;
        public readonly float[]? ForwardWeights;
        public readonly float[] Biases;

        public FrozenEventLayer(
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

    private readonly FrozenEventLayer[] _layers;
    private readonly int[] _outputDims;
    private readonly float _baseThreshold;
    private readonly float _adaptRate;
    private readonly float _decayRate;
    private readonly float _threshDecayRate;
    private readonly float _refractoryPeriod;
    private readonly int _maxHiddenEvents;
    private readonly int _initialBufSize;

    public int InputDim => _layers[0].InputDim;
    public int OutputDim => _layers[^1].OutputDim;
    public int LayerCount => _layers.Length;
    internal float BaseThreshold => _baseThreshold;
    internal float AdaptRate => _adaptRate;
    internal float DecayRate => _decayRate;
    internal float ThreshDecayRate => _threshDecayRate;
    internal float RefractoryPeriod => _refractoryPeriod;
    internal int MaxHiddenEvents => _maxHiddenEvents;
    internal FrozenEventLayer GetLayer(int index) => _layers[index];

    private const uint EventBinaryMagic = 0x45333031; // "103E"
    private const byte EventBinaryVersion = 1;

    /// <summary>
    /// Carga un <see cref="FrozenEventModel"/> directamente desde disco sin construir la red entrenable.
    /// </summary>
    public static FrozenEventModel LoadBinary(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        if (!File.Exists(filePath))
            throw new FileNotFoundException("No se encontró el archivo binario del modelo de eventos.", filePath);

        using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var br = new BinaryReader(fs);

        if (fs.Length < 32)
            throw new InvalidDataException("Archivo binario de eventos truncado.");

        uint magic = br.ReadUInt32();
        if (magic != EventBinaryMagic)
            throw new InvalidDataException("Encabezado inválido (no es un modelo 103E).");
        byte ver = br.ReadByte();
        if (ver != EventBinaryVersion)
            throw new InvalidDataException($"Versión binaria de eventos no soportada: {ver}.");

        float baseThresh = br.ReadSingle();
        float adaptRate = br.ReadSingle();
        float decayRate = br.ReadSingle();
        float threshDecayRate = br.ReadSingle();
        float refPeriod = br.ReadSingle();
        int maxHidden = br.ReadInt32();
        int layerCount = br.ReadInt32();
        if (layerCount <= 0 || (long)layerCount * 9 > fs.Length - fs.Position)
            throw new InvalidDataException("Cantidad de capas inválida.");

        var layers = new FrozenEventLayer[layerCount];
        for (int l = 0; l < layerCount; l++)
        {
            if (fs.Length - fs.Position < 9)
                throw new InvalidDataException($"Capa {l} truncada.");
            int inD = br.ReadInt32();
            int outD = br.ReadInt32();
            bool isFull = br.ReadBoolean();
            if (inD <= 0 || outD <= 0)
                throw new InvalidDataException($"Dimensiones inválidas en capa {l}.");

            float[]? weightsT = null;
            int[]? fOff = null, fTgt = null;
            float[]? fW = null;

            if (isFull)
            {
                long total = (long)inD * outD;
                if (total > int.MaxValue || total * sizeof(float) > fs.Length - fs.Position)
                    throw new InvalidDataException($"Pesos densos corruptos/truncados en capa {l}.");
                weightsT = new float[(int)total];
                for (int i = 0; i < weightsT.Length; i++)
                {
                    float v = br.ReadSingle();
                    if (!float.IsFinite(v)) throw new InvalidDataException($"Peso no finito en capa {l}.");
                    weightsT[i] = v;
                }
            }
            else
            {
                if (fs.Length - fs.Position < 4) throw new InvalidDataException($"Capa dispersa {l} truncada.");
                int active = br.ReadInt32();
                if (active <= 0 || active > (long)inD * outD)
                    throw new InvalidDataException($"Conteo activo inválido en capa {l}.");
                long needed = ((long)(inD + 1) + active) * sizeof(int) + (long)active * sizeof(float);
                if (needed > fs.Length - fs.Position)
                    throw new InvalidDataException($"Datos CSR truncados en capa {l}.");
                fOff = new int[inD + 1];
                for (int i = 0; i <= inD; i++) fOff[i] = br.ReadInt32();
                if (fOff[0] != 0 || fOff[inD] != active)
                    throw new InvalidDataException($"Offsets CSR inválidos en capa {l}.");
                fTgt = new int[active];
                for (int k = 0; k < active; k++)
                {
                    int tgt = br.ReadInt32();
                    if ((uint)tgt >= (uint)outD) throw new InvalidDataException($"Índice destino fuera de rango en capa {l}.");
                    fTgt[k] = tgt;
                }
                fW = new float[active];
                for (int k = 0; k < active; k++)
                {
                    float v = br.ReadSingle();
                    if (!float.IsFinite(v)) throw new InvalidDataException($"Peso no finito en capa {l}.");
                    fW[k] = v;
                }
            }

            if ((long)outD * sizeof(float) > fs.Length - fs.Position)
                throw new InvalidDataException($"Biases truncados en capa {l}.");
            var biases = new float[outD];
            for (int j = 0; j < outD; j++)
            {
                float b = br.ReadSingle();
                if (!float.IsFinite(b)) throw new InvalidDataException($"Bias no finito en capa {l}.");
                biases[j] = b;
            }
            layers[l] = new FrozenEventLayer(inD, outD, isFull, weightsT, fOff, fTgt, fW, biases);
        }

        if (fs.Position != fs.Length)
            throw new InvalidDataException("Bytes sobrantes inesperados en modelo de eventos.");

        return new FrozenEventModel(layers, baseThresh, adaptRate, decayRate, threshDecayRate, refPeriod, maxHidden);
    }

    internal FrozenEventModel(
        FrozenEventLayer[] layers,
        float baseThreshold,
        float adaptRate,
        float decayRate,
        float threshDecayRate,
        float refractoryPeriod,
        int maxHiddenEvents)
    {
        _layers = layers;
        _outputDims = new int[layers.Length];
        int maxW = 0;
        for (int l = 0; l < layers.Length; l++)
        {
            _outputDims[l] = layers[l].OutputDim;
            if (_outputDims[l] > maxW) maxW = _outputDims[l];
        }
        _baseThreshold = baseThreshold;
        _adaptRate = adaptRate;
        _decayRate = decayRate;
        _threshDecayRate = threshDecayRate;
        _refractoryPeriod = refractoryPeriod;
        _maxHiddenEvents = maxHiddenEvents;
        _initialBufSize = Math.Max(64, maxW * 4);
    }

    public EventStreamState CreateState() => new(_outputDims, _baseThreshold, _initialBufSize);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void PredictEvents(EventStreamState state, ReadOnlySpan<GradedEvent> events, Span<float> destination, out EventMetrics metrics)
    {
        ArgumentNullException.ThrowIfNull(state);
        int outDim = OutputDim;
        if (destination.Length < outDim)
            throw new ArgumentException($"El destino debe tener longitud >= {outDim}.", nameof(destination));

        if (events.IsEmpty)
        {
            state.OutputCache.AsSpan().CopyTo(destination);
            metrics = new EventMetrics(0, 0, 0, 0, 0f);
            return;
        }

        int inDim = InputDim;
        for (int i = 0; i < events.Length; i++)
        {
            ref readonly var ev = ref events[i];
            if ((uint)ev.Source >= (uint)inDim)
                throw new ArgumentOutOfRangeException(nameof(events));
            if (!float.IsFinite(ev.Timestamp) || !float.IsFinite(ev.Amplitude))
                throw new ArgumentOutOfRangeException(nameof(events));
        }

        if (state.BufA.Length < events.Length)
        {
            state.BufA = new GradedEvent[Math.Max(events.Length * 2, state.BufA.Length * 2)];
            state.BufB = new GradedEvent[state.BufA.Length];
        }
        events.CopyTo(state.BufA);

        int currentCount = events.Length;
        GradedEvent[] currentBuf = state.BufA;
        GradedEvent[] nextBuf = state.BufB;

        long totalHidden = 0, totalOps = 0, totalNeurons = 0;
        float lastTs = events[^1].Timestamp;
        int nLayers = _layers.Length;

        for (int l = 0; l < nLayers; l++)
        {
            if (currentCount == 0) break;
            var layer = _layers[l];
            bool isOutput = (l == nLayers - 1);
            int lOut = layer.OutputDim;
            float[] v = state.Voltages[l];
            float[] theta = state.Thresholds[l];
            float[] lastT = state.LastTimestamps[l];
            float[] refUntil = state.RefractoryUntil[l];
            float[] biases = layer.Biases;
            int nextCount = 0;

            for (int e = 0; e < currentCount; e++)
            {
                var ev = currentBuf[e];
                int src = ev.Source;
                float t = ev.Timestamp;
                float inputVal = ev.Amplitude * ev.Polarity;
                if (t > lastTs) lastTs = t;

                if (layer.IsFullyConnected)
                {
                    float[] wT = layer.WeightsT!;
                    int row = src * lOut;
                    totalOps += lOut;
                    for (int j = 0; j < lOut; j++)
                    {
                        totalNeurons++;
                        if (t < refUntil[j]) continue;
                        float dt = t - lastT[j];
                        if (dt > 0f)
                        {
                            if (_decayRate > 0f) v[j] *= MathF.Exp(-dt * _decayRate);
                            if (_threshDecayRate > 0f && theta[j] != _baseThreshold)
                                theta[j] = _baseThreshold + (theta[j] - _baseThreshold) * MathF.Exp(-dt * _threshDecayRate);
                            lastT[j] = t;
                        }
                        v[j] += wT[row + j] * inputVal;
                        float eff = v[j] + biases[j];
                        if (isOutput)
                        {
                            float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(eff, -20f, 20f)));
                            state.OutputCache[j] = 1.2f * sig - 0.1f;
                        }
                        else if (eff >= theta[j] && (_maxHiddenEvents <= 0 || nextCount < _maxHiddenEvents))
                        {
                            if (nextCount >= nextBuf.Length)
                            {
                                Array.Resize(ref nextBuf, nextBuf.Length * 2);
                                if (ReferenceEquals(nextBuf, state.BufB)) state.BufB = nextBuf; else state.BufA = nextBuf;
                            }
                            nextBuf[nextCount++] = new GradedEvent(j, t, eff, (sbyte)(eff >= 0f ? 1 : -1));
                            v[j] -= theta[j];
                            theta[j] += _adaptRate;
                            refUntil[j] = t + _refractoryPeriod;
                        }
                    }
                }
                else
                {
                    int[] fOff = layer.ForwardOffsets!;
                    int[] fTgt = layer.ForwardTargets!;
                    float[] fW = layer.ForwardWeights!;
                    int start = fOff[src];
                    int end = fOff[src + 1];
                    totalOps += (end - start);
                    for (int k = start; k < end; k++)
                    {
                        int j = fTgt[k];
                        totalNeurons++;
                        if (t < refUntil[j]) continue;
                        float dt = t - lastT[j];
                        if (dt > 0f)
                        {
                            if (_decayRate > 0f) v[j] *= MathF.Exp(-dt * _decayRate);
                            if (_threshDecayRate > 0f && theta[j] != _baseThreshold)
                                theta[j] = _baseThreshold + (theta[j] - _baseThreshold) * MathF.Exp(-dt * _threshDecayRate);
                            lastT[j] = t;
                        }
                        v[j] += fW[k] * inputVal;
                        float eff = v[j] + biases[j];
                        if (isOutput)
                        {
                            float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(eff, -20f, 20f)));
                            state.OutputCache[j] = 1.2f * sig - 0.1f;
                        }
                        else if (eff >= theta[j] && (_maxHiddenEvents <= 0 || nextCount < _maxHiddenEvents))
                        {
                            if (nextCount >= nextBuf.Length)
                            {
                                Array.Resize(ref nextBuf, nextBuf.Length * 2);
                                if (ReferenceEquals(nextBuf, state.BufB)) state.BufB = nextBuf; else state.BufA = nextBuf;
                            }
                            nextBuf[nextCount++] = new GradedEvent(j, t, eff, (sbyte)(eff >= 0f ? 1 : -1));
                            v[j] -= theta[j];
                            theta[j] += _adaptRate;
                            refUntil[j] = t + _refractoryPeriod;
                        }
                    }
                }
            }
            if (!isOutput) totalHidden += nextCount;
            currentCount = nextCount;
            (currentBuf, nextBuf) = (nextBuf, currentBuf);
        }

        state.OutputCache.AsSpan().CopyTo(destination);
        metrics = new EventMetrics(events.Length, totalHidden, totalOps, totalNeurons, lastTs);
    }
}
