using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using _103KNN.Neuromorphic.Core;

namespace _103KNN.Neuromorphic.Training;

/// <summary>
/// Snapshot inmutable del estado interno de una <see cref="NeuromorphicEventNetwork"/>.
/// </summary>
public sealed class EventNetworkState
{
    internal readonly float[][] Voltages;
    internal readonly float[][] Thresholds;
    internal readonly float[][] LastTimestamps;
    internal readonly float[][] RefractoryUntil;
    internal readonly float[] OutputCache;

    internal EventNetworkState(
        float[][] voltages,
        float[][] thresholds,
        float[][] lastTimestamps,
        float[][] refractoryUntil,
        float[] outputCache)
    {
        Voltages = voltages;
        Thresholds = thresholds;
        LastTimestamps = lastTimestamps;
        RefractoryUntil = refractoryUntil;
        OutputCache = outputCache;
    }
}

/// <summary>
/// Red de eventos graduados con estado perezoso persistente por neurona.
/// Solo actualiza neuronas que reciben eventos; el silencio tiene coste O(OutputDim) en copia de salida y 0 ops ocultas.
/// </summary>
/// <remarks>
/// Contrato de ejecución:
/// <list type="bullet">
/// <item><description><b>Silencio:</b> si <c>events.IsEmpty</c>, no toca capas ocultas, devuelve la última salida cacheada (<c>0</c> tras <see cref="ResetState"/>) con 0 asignaciones.</description></item>
/// <item><description><b>Timestamps:</b> acepta timestamps negativos o cero mientras sean finitos; en orden no decreciente aplica decaimiento exponencial por <c>dt = t - t_last</c>; con <c>dt &lt;= 0</c> (mismo instante o fuera de orden) acumula sin decaimiento.</description></item>
/// <item><description><b>Polaridad:</b> <c>Amplitude * Polarity</c> permite eventos excitatorios (<c>+1</c>) e inhibitorios (<c>-1</c>).</description></item>
/// <item><description><b>Snapshot / Concurrencia:</b> <see cref="SnapshotState"/> asigna copias de estado en heap (solo para tests/rollback). La instancia mantiene estado mutable por stream y no es thread-safe entre hilos concurrentes.</description></item>
/// </list>
/// </remarks>
public sealed class NeuromorphicEventNetwork : IDisposable
{
    private sealed class EventLayer
    {
        public readonly int InputDim;
        public readonly int OutputDim;
        public readonly bool IsFullyConnected;
        public readonly float[]? WeightsT;          // [in * out] if dense
        public readonly int[]? ForwardOffsets;      // [in + 1] if sparse
        public readonly int[]? ForwardTargets;      // [active] if sparse
        public readonly float[]? ForwardWeights;    // [active] if sparse
        public readonly float[] Biases;

        public readonly float[] Voltages;
        public readonly float[] Thresholds;
        public readonly float[] LastTimestamps;
        public readonly float[] RefractoryUntil;
        public float[]? Eligibility; // [in * out] if dense, [active] if sparse; lazy-allocated and reused by TrainEvents/AdaptOnline
        public float[]? AdamM;
        public float[]? AdamV;
        public float[]? BiasAdamM;
        public float[]? BiasAdamV;
        public float[]? GradAccum;
        public float[]? BiasGradAccum;
        public int[]? ActiveSynapseStamp;
        public int[]? ActiveSynapseList;
        public int ActiveSynapseStampValue;
        public readonly bool[] ScratchTouched;
        public readonly float[] ScratchPostAct;
        public readonly float[] ScratchMod;
        public readonly float[] ScratchLastEff;
        public readonly float[] ScratchDelta;
        public readonly float[] ScratchColDecay;
        public readonly int[] ScratchTouchedList;
        public readonly int[] ScratchFireCount;

        public EventLayer(NeuromorphicLayerMap map, Random rng, float baseThreshold)
        {
            InputDim = map.SourceSize;
            OutputDim = map.TargetSize;
            IsFullyConnected = map.Connections.Count == 0 || map.Connections.Count == map.SourceSize * map.TargetSize;
            Biases = new float[OutputDim];
            Voltages = new float[OutputDim];
            Thresholds = new float[OutputDim];
            LastTimestamps = new float[OutputDim];
            RefractoryUntil = new float[OutputDim];
            ScratchTouched = new bool[OutputDim];
            ScratchPostAct = new float[OutputDim];
            ScratchMod = new float[OutputDim];
            ScratchLastEff = new float[OutputDim];
            ScratchDelta = new float[OutputDim];
            ScratchColDecay = new float[OutputDim];
            ScratchTouchedList = new int[OutputDim];
            ScratchFireCount = new int[OutputDim];
            Array.Fill(Thresholds, baseThreshold);
            Array.Fill(RefractoryUntil, -1f);

            float scale = MathF.Sqrt(2.0f / MathF.Max(InputDim, 1));
            if (IsFullyConnected)
            {
                WeightsT = new float[InputDim * OutputDim];
                for (int i = 0; i < WeightsT.Length; i++)
                    WeightsT[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            }
            else
            {
                var conns = map.Connections;
                var bySrc = new List<(int Dst, float W)>[InputDim];
                for (int i = 0; i < InputDim; i++) bySrc[i] = new List<(int, float)>();
                foreach (var (src, dst) in conns)
                {
                    float w = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
                    bySrc[src].Add((dst, w));
                }
                ForwardOffsets = new int[InputDim + 1];
                int total = conns.Count;
                ForwardTargets = new int[total];
                ForwardWeights = new float[total];
                int idx = 0;
                for (int i = 0; i < InputDim; i++)
                {
                    ForwardOffsets[i] = idx;
                    foreach (var (dst, w) in bySrc[i])
                    {
                        ForwardTargets[idx] = dst;
                        ForwardWeights[idx] = w;
                        idx++;
                    }
                }
                ForwardOffsets[InputDim] = idx;
            }
        }
    }

    private readonly EventLayer[] _layers;
    private readonly CognitiveConfig _config;
    private readonly float _decayRate;       // continuous-time decay rate: -ln(MembraneDecay) / TimeWindow
    private readonly float _threshDecayRate; // continuous-time threshold decay rate
    private readonly float _refractoryPeriod;
    private readonly float[] _outputCache;
    private GradedEvent[] _bufA;
    private GradedEvent[] _bufB;
    private int _eventAdamStep;
    private int _miniBatchCount;
    private bool _miniBatchActive;
    private bool _disposed;

    public int InputDim => _layers[0].InputDim;
    public int OutputDim => _layers[^1].OutputDim;
    public int LayerCount => _layers.Length;
    public CognitiveConfig Config => _config;

    /// <summary>
    /// Presupuesto máximo de eventos propagados por capa oculta y llamada (-1 = sin límite duro; la homeostasis sigue aplicando vía <c>ThresholdAdaptationRate</c>).
    /// </summary>
    public int MaxHiddenEventsPerStep { get; set; } = -1;

    /// <summary>
    /// Tasa de decaimiento exponencial para trazas de elegibilidad locales en plasticidad de 3 factores.
    /// </summary>
    public float EligibilityDecayRate { get; set; } = 1.5f;

    /// <summary>
    /// Compila un modelo temporal congelado e inmutable (<see cref="FrozenEventModel"/>) separado del estado de stream (<see cref="EventStreamState"/>).
    /// </summary>
    public FrozenEventModel FreezeTemporal()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var frozenLayers = new FrozenEventModel.FrozenEventLayer[_layers.Length];
        for (int l = 0; l < _layers.Length; l++)
        {
            var src = _layers[l];
            frozenLayers[l] = new FrozenEventModel.FrozenEventLayer(
                src.InputDim,
                src.OutputDim,
                src.IsFullyConnected,
                src.IsFullyConnected ? src.WeightsT : null,
                src.IsFullyConnected ? null : src.ForwardOffsets,
                src.IsFullyConnected ? null : src.ForwardTargets,
                src.IsFullyConnected ? null : src.ForwardWeights,
                src.Biases);
        }
        return new FrozenEventModel(
            frozenLayers,
            _config.BaseThreshold,
            _config.ThresholdAdaptationRate,
            _decayRate,
            _threshDecayRate,
            _refractoryPeriod,
            MaxHiddenEventsPerStep);
    }

    private const uint EventBinaryMagic = 0x45333031; // "103E"
    private const byte EventBinaryVersion = 1;

    /// <summary>
    /// Guarda el modelo de eventos (topología, pesos, biases y parámetros temporales) en formato binario versionado.
    /// </summary>
    public void SaveBinary(string filePath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string? dir = Path.GetDirectoryName(Path.GetFullPath(filePath));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        string tmp = filePath + $".{Guid.NewGuid():N}.tmp";
        try
        {
            using (var fs = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None))
            using (var bw = new BinaryWriter(fs))
            {
                bw.Write(EventBinaryMagic);
                bw.Write(EventBinaryVersion);
                bw.Write(_config.BaseThreshold);
                bw.Write(_config.ThresholdAdaptationRate);
                bw.Write(_decayRate);
                bw.Write(_threshDecayRate);
                bw.Write(_refractoryPeriod);
                bw.Write(MaxHiddenEventsPerStep);
                bw.Write(_layers.Length);
                for (int l = 0; l < _layers.Length; l++)
                {
                    var layer = _layers[l];
                    bw.Write(layer.InputDim);
                    bw.Write(layer.OutputDim);
                    bw.Write(layer.IsFullyConnected);
                    if (layer.IsFullyConnected)
                    {
                        float[] wT = layer.WeightsT!;
                        for (int i = 0; i < wT.Length; i++) bw.Write(wT[i]);
                    }
                    else
                    {
                        int[] fOff = layer.ForwardOffsets!;
                        int[] fTgt = layer.ForwardTargets!;
                        float[] fW = layer.ForwardWeights!;
                        bw.Write(fTgt.Length);
                        for (int i = 0; i <= layer.InputDim; i++) bw.Write(fOff[i]);
                        for (int k = 0; k < fTgt.Length; k++) bw.Write(fTgt[k]);
                        for (int k = 0; k < fW.Length; k++) bw.Write(fW[k]);
                    }
                    for (int j = 0; j < layer.OutputDim; j++) bw.Write(layer.Biases[j]);
                }
            }
            File.Move(tmp, filePath, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
            throw;
        }
    }

    /// <summary>
    /// Carga un <see cref="NeuromorphicEventNetwork"/> desde disco.
    /// </summary>
    public static NeuromorphicEventNetwork LoadBinary(string filePath)
    {
        var frozen = FrozenEventModel.LoadBinary(filePath);
        return FromFrozen(frozen);
    }

    internal static NeuromorphicEventNetwork FromFrozen(FrozenEventModel frozen)
    {
        var maps = new List<NeuromorphicLayerMap>(frozen.LayerCount);
        for (int l = 0; l < frozen.LayerCount; l++)
        {
            var fl = frozen.GetLayer(l);
            if (fl.IsFullyConnected)
            {
                maps.Add(new NeuromorphicLayerMap(fl.InputDim, fl.OutputDim));
            }
            else
            {
                var conns = new List<(int, int)>(fl.ForwardTargets!.Length);
                for (int src = 0; src < fl.InputDim; src++)
                    for (int k = fl.ForwardOffsets![src]; k < fl.ForwardOffsets[src + 1]; k++)
                        conns.Add((src, fl.ForwardTargets[k]));
                maps.Add(new NeuromorphicLayerMap(fl.InputDim, fl.OutputDim, conns));
            }
        }
        float tw = 1.0f;
        float memDecay = frozen.DecayRate > 0f ? MathF.Exp(-frozen.DecayRate * tw) : 1.0f;
        float thDecay = frozen.ThreshDecayRate > 0f ? MathF.Exp(-frozen.ThreshDecayRate * tw) : 1.0f;
        var cfg = new CognitiveConfig
        {
            BaseThreshold = frozen.BaseThreshold,
            ThresholdAdaptationRate = frozen.AdaptRate,
            MembraneDecay = memDecay,
            ThresholdDecay = thDecay,
            TimeWindow = tw
        };
        var net = new NeuromorphicEventNetwork(maps, cfg, frozen.RefractoryPeriod, seed: 1);
        net.MaxHiddenEventsPerStep = frozen.MaxHiddenEvents;
        for (int l = 0; l < frozen.LayerCount; l++)
        {
            var fl = frozen.GetLayer(l);
            var dst = net._layers[l];
            if (fl.IsFullyConnected)
                Array.Copy(fl.WeightsT!, dst.WeightsT!, fl.WeightsT!.Length);
            else
                Array.Copy(fl.ForwardWeights!, dst.ForwardWeights!, fl.ForwardWeights!.Length);
            Array.Copy(fl.Biases, dst.Biases, fl.Biases.Length);
        }
        return net;
    }

    /// <summary>
    /// Adaptación online local de 3 factores (traza pre×post × señal moduladora de error) sobre el stream de eventos.
    /// </summary>
    public float AdaptOnline(
        ReadOnlySpan<GradedEvent> events,
        ReadOnlySpan<float> target,
        float learningRate = 0.03f,
        bool useEligibilityTraces = true,
        bool useThirdFactor = true,
        bool resetState = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int outDim = OutputDim;
        if (target.Length != outDim)
            throw new ArgumentException($"target debe tener longitud {outDim}.", nameof(target));
        if (!float.IsFinite(learningRate) || learningRate < 0f)
            throw new ArgumentOutOfRangeException(nameof(learningRate));

        if (resetState) ResetState();

        int nLayers = _layers.Length;
        for (int l = 0; l < nLayers; l++)
        {
            var layer = _layers[l];
            int synCap = layer.IsFullyConnected ? (layer.InputDim * layer.OutputDim) : layer.ForwardWeights!.Length;
            layer.Eligibility ??= new float[synCap];
            layer.ActiveSynapseStamp ??= new int[synCap];
            layer.ActiveSynapseList ??= new int[synCap];
            if (layer.ActiveSynapseStampValue == int.MaxValue)
            {
                Array.Clear(layer.ActiveSynapseStamp);
                layer.ActiveSynapseStampValue = 0;
            }
            layer.ActiveSynapseStampValue++;
            Array.Clear(layer.ScratchTouched);
            Array.Clear(layer.ScratchPostAct);
            Array.Clear(layer.ScratchMod);
        }

        const float RebaseThreshold = 14.0f;
        Span<int> activeCounts = nLayers <= 32 ? stackalloc int[nLayers] : new int[nLayers];
        Span<float> epochT0 = nLayers <= 32 ? stackalloc float[nLayers] : new float[nLayers];
        bool trackDecay = useEligibilityTraces && EligibilityDecayRate > 0f;

        if (!events.IsEmpty)
        {
            if (_bufA.Length < events.Length)
            {
                _bufA = new GradedEvent[Math.Max(events.Length * 2, _bufA.Length * 2)];
                _bufB = new GradedEvent[_bufA.Length];
            }
            events.CopyTo(_bufA);
            int currentCount = events.Length;
            GradedEvent[] currentBuf = _bufA;
            GradedEvent[] nextBuf = _bufB;
            float baseTheta = _config.BaseThreshold;
            float adaptRate = _config.ThresholdAdaptationRate;
            float eRate = EligibilityDecayRate;

            for (int l = 0; l < nLayers; l++)
            {
                if (currentCount == 0) break;
                var layer = _layers[l];
                bool isOutput = (l == nLayers - 1);
                int lOut = layer.OutputDim;
                float[] v = layer.Voltages;
                float[] theta = layer.Thresholds;
                float[] lastT = layer.LastTimestamps;
                float[] refUntil = layer.RefractoryUntil;
                float[] biases = layer.Biases;
                float[] elig = layer.Eligibility!;
                int[] synStamp = layer.ActiveSynapseStamp!;
                int[] synList = layer.ActiveSynapseList!;
                int curStamp = layer.ActiveSynapseStampValue;
                int activeCount = 0;
                float t0 = currentBuf[0].Timestamp;
                bool[] touched = layer.ScratchTouched;
                float[] postAct = layer.ScratchPostAct;
                int nextCount = 0;

                for (int e = 0; e < currentCount; e++)
                {
                    var ev = currentBuf[e];
                    int src = ev.Source;
                    float t = ev.Timestamp;
                    float inputVal = ev.Amplitude * ev.Polarity;

                    if (layer.IsFullyConnected)
                    {
                        float[] wT = layer.WeightsT!;
                        int row = src * lOut;
                        for (int j = 0; j < lOut; j++)
                        {
                            if (t < refUntil[j]) continue;
                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (_decayRate > 0f) v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }

                            v[j] += wT[row + j] * inputVal;
                            float eff = v[j] + biases[j];
                            touched[j] = true;

                            float postFactor;
                            if (isOutput)
                            {
                                float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(eff, -20f, 20f)));
                                _outputCache[j] = 1.2f * sig - 0.1f;
                                postFactor = 1.2f * sig * (1.0f - sig);
                            }
                            else
                            {
                                bool fired = eff >= theta[j] && (MaxHiddenEventsPerStep <= 0 || nextCount < MaxHiddenEventsPerStep);
                                postFactor = fired ? 1.0f : 0.25f / (1.0f + MathF.Abs(eff - theta[j]));
                                if (fired)
                                {
                                    if (nextCount >= nextBuf.Length)
                                    {
                                        Array.Resize(ref nextBuf, nextBuf.Length * 2);
                                        if (ReferenceEquals(nextBuf, _bufB)) _bufB = nextBuf; else _bufA = nextBuf;
                                    }
                                    nextBuf[nextCount++] = new GradedEvent(j, t, eff, (sbyte)(eff >= 0f ? 1 : -1));
                                    v[j] -= theta[j];
                                    theta[j] += adaptRate;
                                    refUntil[j] = t + _refractoryPeriod;
                                }
                            }
                            postAct[j] = postFactor;
                            int synIdx = row + j;
                            if (synStamp[synIdx] != curStamp)
                            {
                                synStamp[synIdx] = curStamp;
                                synList[activeCount++] = synIdx;
                            }
                            if (useEligibilityTraces)
                            {
                                if (trackDecay)
                                {
                                    float arg = eRate * (lastT[j] - t0);
                                    if (arg > RebaseThreshold || arg < -RebaseThreshold)
                                    {
                                        float rebaseScale = MathF.Exp(-arg);
                                        for (int a = 0; a < activeCount; a++)
                                            elig[synList[a]] *= rebaseScale;
                                        t0 = lastT[j];
                                        arg = 0f;
                                    }
                                    elig[synIdx] += inputVal * postFactor * MathF.Exp(arg);
                                }
                                else
                                {
                                    elig[synIdx] += inputVal * postFactor;
                                }
                            }
                            else
                            {
                                elig[synIdx] = inputVal * postFactor;
                            }
                        }
                    }
                    else
                    {
                        int[] fOffsets = layer.ForwardOffsets!;
                        int[] fTargets = layer.ForwardTargets!;
                        float[] fWeights = layer.ForwardWeights!;
                        int start = fOffsets[src];
                        int end = fOffsets[src + 1];
                        for (int k = start; k < end; k++)
                        {
                            int j = fTargets[k];
                            if (t < refUntil[j]) continue;
                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (_decayRate > 0f) v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }

                            v[j] += fWeights[k] * inputVal;
                            float eff = v[j] + biases[j];
                            touched[j] = true;

                            float postFactor;
                            if (isOutput)
                            {
                                float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(eff, -20f, 20f)));
                                _outputCache[j] = 1.2f * sig - 0.1f;
                                postFactor = 1.2f * sig * (1.0f - sig);
                            }
                            else
                            {
                                bool fired = eff >= theta[j] && (MaxHiddenEventsPerStep <= 0 || nextCount < MaxHiddenEventsPerStep);
                                postFactor = fired ? 1.0f : 0.25f / (1.0f + MathF.Abs(eff - theta[j]));
                                if (fired)
                                {
                                    if (nextCount >= nextBuf.Length)
                                    {
                                        Array.Resize(ref nextBuf, nextBuf.Length * 2);
                                        if (ReferenceEquals(nextBuf, _bufB)) _bufB = nextBuf; else _bufA = nextBuf;
                                    }
                                    nextBuf[nextCount++] = new GradedEvent(j, t, eff, (sbyte)(eff >= 0f ? 1 : -1));
                                    v[j] -= theta[j];
                                    theta[j] += adaptRate;
                                    refUntil[j] = t + _refractoryPeriod;
                                }
                            }
                            postAct[j] = postFactor;
                            if (synStamp[k] != curStamp)
                            {
                                synStamp[k] = curStamp;
                                synList[activeCount++] = k;
                            }
                            if (useEligibilityTraces)
                            {
                                if (trackDecay)
                                {
                                    float arg = eRate * (lastT[j] - t0);
                                    if (arg > RebaseThreshold || arg < -RebaseThreshold)
                                    {
                                        float rebaseScale = MathF.Exp(-arg);
                                        for (int a = 0; a < activeCount; a++)
                                            elig[synList[a]] *= rebaseScale;
                                        t0 = lastT[j];
                                        arg = 0f;
                                    }
                                    elig[k] += inputVal * postFactor * MathF.Exp(arg);
                                }
                                else
                                {
                                    elig[k] += inputVal * postFactor;
                                }
                            }
                            else
                            {
                                elig[k] = inputVal * postFactor;
                            }
                        }
                    }
                }
                activeCounts[l] = activeCount;
                epochT0[l] = t0;
                currentCount = nextCount;
                (currentBuf, nextBuf) = (nextBuf, currentBuf);
            }
        }

        float mse = 0f;
        for (int j = 0; j < outDim; j++)
        {
            float err = target[j] - _outputCache[j]; // positive when output should increase
            mse += err * err;
            _layers[nLayers - 1].ScratchMod[j] = useThirdFactor ? (err / outDim) : 0.25f;
        }
        mse /= outDim;

        if (learningRate <= 0f)
        {
            for (int l = 0; l < nLayers; l++)
            {
                float[] elig = _layers[l].Eligibility!;
                int[] synList = _layers[l].ActiveSynapseList!;
                int aCnt = activeCounts[l];
                for (int a = 0; a < aCnt; a++) elig[synList[a]] = 0f;
            }
            return mse;
        }

        for (int l = nLayers - 2; l >= 0; l--)
        {
            var nextLayer = _layers[l + 1];
            float[] nextMod = nextLayer.ScratchMod;
            float[] curMod = _layers[l].ScratchMod;
            bool[] curTouched = _layers[l].ScratchTouched;
            if (nextLayer.IsFullyConnected)
            {
                float[] wT = nextLayer.WeightsT!;
                int nextOut = nextLayer.OutputDim;
                for (int i = 0; i < nextLayer.InputDim; i++)
                {
                    if (!curTouched[i]) continue;
                    float sum = 0f;
                    int row = i * nextOut;
                    for (int j = 0; j < nextOut; j++) sum += nextMod[j] * wT[row + j];
                    curMod[i] = sum;
                }
            }
            else
            {
                int[] fOff = nextLayer.ForwardOffsets!;
                int[] fTgt = nextLayer.ForwardTargets!;
                float[] fW = nextLayer.ForwardWeights!;
                for (int i = 0; i < nextLayer.InputDim; i++)
                {
                    if (!curTouched[i]) continue;
                    float sum = 0f;
                    for (int k = fOff[i]; k < fOff[i + 1]; k++) sum += nextMod[fTgt[k]] * fW[k];
                    curMod[i] = sum;
                }
            }
        }

        for (int l = 0; l < nLayers; l++)
        {
            var layer = _layers[l];
            float[] mod = layer.ScratchMod;
            float[] elig = layer.Eligibility!;
            bool[] touched = layer.ScratchTouched;
            int[] synList = layer.ActiveSynapseList!;
            int aCnt = activeCounts[l];
            int lOut = layer.OutputDim;
            float[] colDec = layer.ScratchColDecay;
            float t0 = epochT0[l];
            float[] lastT = layer.LastTimestamps;

            for (int j = 0; j < lOut; j++)
            {
                if (!touched[j]) continue;
                layer.Biases[j] += learningRate * Math.Clamp(mod[j] * layer.ScratchPostAct[j], -1f, 1f);
                colDec[j] = trackDecay ? MathF.Exp(-EligibilityDecayRate * (lastT[j] - t0)) : 1f;
            }

            if (layer.IsFullyConnected)
            {
                float[] wT = layer.WeightsT!;
                for (int a = 0; a < aCnt; a++)
                {
                    int synIdx = synList[a];
                    int j = synIdx % lOut;
                    float eVal = elig[synIdx] * colDec[j];
                    elig[synIdx] = 0f;
                    if (eVal == 0f) continue;
                    wT[synIdx] += learningRate * Math.Clamp(mod[j] * eVal, -1f, 1f);
                }
            }
            else
            {
                int[] fTgt = layer.ForwardTargets!;
                float[] fW = layer.ForwardWeights!;
                for (int a = 0; a < aCnt; a++)
                {
                    int k = synList[a];
                    int j = fTgt[k];
                    float eVal = elig[k] * colDec[j];
                    elig[k] = 0f;
                    if (eVal == 0f) continue;
                    fW[k] += learningRate * Math.Clamp(mod[j] * eVal, -1f, 1f);
                }
            }
        }

        return mse;
    }

    public NeuromorphicEventNetwork(
        IReadOnlyList<NeuromorphicLayerMap> maps,
        CognitiveConfig? config = null,
        float refractoryPeriod = 0.02f,
        int seed = 103)
    {
        ArgumentNullException.ThrowIfNull(maps);
        if (maps.Count == 0) throw new ArgumentException("Se requiere al menos una capa.", nameof(maps));
        if (!float.IsFinite(refractoryPeriod) || refractoryPeriod < 0f)
            throw new ArgumentOutOfRangeException(nameof(refractoryPeriod));

        _config = config ?? new CognitiveConfig();
        _refractoryPeriod = refractoryPeriod;
        float tw = MathF.Max(_config.TimeWindow, 1e-4f);
        _decayRate = _config.MembraneDecay > 0f && _config.MembraneDecay < 1f
            ? -MathF.Log(_config.MembraneDecay) / tw
            : (_config.MembraneDecay <= 0f ? 1e6f : 0f);
        _threshDecayRate = _config.ThresholdDecay > 0f && _config.ThresholdDecay < 1f
            ? -MathF.Log(_config.ThresholdDecay) / tw
            : 0f;

        var rng = new Random(seed);
        _layers = new EventLayer[maps.Count];
        int maxLayerWidth = 0;
        for (int l = 0; l < maps.Count; l++)
        {
            _layers[l] = new EventLayer(maps[l], rng, _config.BaseThreshold);
            if (maps[l].TargetSize > maxLayerWidth) maxLayerWidth = maps[l].TargetSize;
        }
        _outputCache = new float[OutputDim];
        int initialBuf = Math.Max(64, maxLayerWidth * 4);
        _bufA = new GradedEvent[initialBuf];
        _bufB = new GradedEvent[initialBuf];
    }

    public void SetDenseWeights(int layerIndex, float[] weightsOutByIn, float[] biases)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var layer = _layers[layerIndex];
        if (!layer.IsFullyConnected || layer.WeightsT == null)
            throw new InvalidOperationException("La capa es dispersa; use SetSparseForwardWeights.");
        if (weightsOutByIn.Length != layer.InputDim * layer.OutputDim)
            throw new ArgumentException("Longitud de pesos inválida.");
        if (biases.Length != layer.OutputDim)
            throw new ArgumentException("Longitud de biases inválida.");

        // Store transposed [in * out] for cache-friendly outgoing event fan-out
        for (int src = 0; src < layer.InputDim; src++)
            for (int dst = 0; dst < layer.OutputDim; dst++)
                layer.WeightsT[src * layer.OutputDim + dst] = weightsOutByIn[dst * layer.InputDim + src];
        Array.Copy(biases, layer.Biases, layer.OutputDim);
    }

    public void SetSparseWeight(int layerIndex, int src, int dst, float weight)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var layer = _layers[layerIndex];
        if (layer.IsFullyConnected)
        {
            layer.WeightsT![src * layer.OutputDim + dst] = weight;
            return;
        }
        int start = layer.ForwardOffsets![src];
        int end = layer.ForwardOffsets[src + 1];
        for (int k = start; k < end; k++)
        {
            if (layer.ForwardTargets![k] == dst)
            {
                layer.ForwardWeights![k] = weight;
                return;
            }
        }
        throw new ArgumentException($"Conexión ({src}->{dst}) no existe en la capa {layerIndex}.");
    }

    public void SetBiases(int layerIndex, ReadOnlySpan<float> biases)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var layer = _layers[layerIndex];
        if (biases.Length != layer.OutputDim) throw new ArgumentException("Longitud de biases inválida.");
        biases.CopyTo(layer.Biases);
    }

    /// <summary>
    /// Reinicia el estado persistente de todas las neuronas (membranas, umbrales, timestamps y refractario).
    /// </summary>
    public void ResetState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        float baseTheta = _config.BaseThreshold;
        for (int l = 0; l < _layers.Length; l++)
        {
            var layer = _layers[l];
            Array.Clear(layer.Voltages);
            Array.Fill(layer.Thresholds, baseTheta);
            Array.Clear(layer.LastTimestamps);
            Array.Fill(layer.RefractoryUntil, -1f);
        }
        Array.Clear(_outputCache);
    }

    public EventNetworkState SnapshotState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int n = _layers.Length;
        var v = new float[n][];
        var th = new float[n][];
        var lt = new float[n][];
        var rf = new float[n][];
        for (int l = 0; l < n; l++)
        {
            v[l] = (float[])_layers[l].Voltages.Clone();
            th[l] = (float[])_layers[l].Thresholds.Clone();
            lt[l] = (float[])_layers[l].LastTimestamps.Clone();
            rf[l] = (float[])_layers[l].RefractoryUntil.Clone();
        }
        return new EventNetworkState(v, th, lt, rf, (float[])_outputCache.Clone());
    }

    public void RestoreState(EventNetworkState snapshot)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(snapshot);
        if (snapshot.Voltages.Length != _layers.Length)
            throw new ArgumentException("El snapshot no coincide con la topología de la red.");
        for (int l = 0; l < _layers.Length; l++)
        {
            Array.Copy(snapshot.Voltages[l], _layers[l].Voltages, _layers[l].Voltages.Length);
            Array.Copy(snapshot.Thresholds[l], _layers[l].Thresholds, _layers[l].Thresholds.Length);
            Array.Copy(snapshot.LastTimestamps[l], _layers[l].LastTimestamps, _layers[l].LastTimestamps.Length);
            Array.Copy(snapshot.RefractoryUntil[l], _layers[l].RefractoryUntil, _layers[l].RefractoryUntil.Length);
        }
        Array.Copy(snapshot.OutputCache, _outputCache, _outputCache.Length);
    }

    /// <summary>
    /// Procesa un lote/ventana de eventos graduados de forma estrictamente perezosa.
    /// Si <paramref name="events"/> está vacío (silencio), no actualiza ninguna neurona oculta (O(OutputDim)).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void PredictEvents(ReadOnlySpan<GradedEvent> events, Span<float> destination, out EventMetrics metrics)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int outDim = OutputDim;
        if (destination.Length < outDim)
            throw new ArgumentException($"El destino debe tener longitud >= {outDim}.", nameof(destination));

        if (events.IsEmpty)
        {
            _outputCache.AsSpan().CopyTo(destination);
            metrics = new EventMetrics(0, 0, 0, 0, 0f);
            return;
        }

        int inDim = InputDim;
        for (int i = 0; i < events.Length; i++)
        {
            ref readonly var ev = ref events[i];
            if ((uint)ev.Source >= (uint)inDim)
                throw new ArgumentOutOfRangeException(nameof(events), $"Evento {i} con Source={ev.Source} fuera de [0, {inDim}).");
            if (!float.IsFinite(ev.Timestamp) || !float.IsFinite(ev.Amplitude))
                throw new ArgumentOutOfRangeException(nameof(events), $"Evento {i} contiene valores no finitos.");
        }

        if (_bufA.Length < events.Length)
        {
            _bufA = new GradedEvent[Math.Max(events.Length * 2, _bufA.Length * 2)];
            _bufB = new GradedEvent[_bufA.Length];
        }
        events.CopyTo(_bufA);

        int currentCount = events.Length;
        GradedEvent[] currentBuf = _bufA;
        GradedEvent[] nextBuf = _bufB;

        long totalHiddenEmitted = 0;
        long totalSynOps = 0;
        long totalNeuronsUpdated = 0;
        float lastTs = events[^1].Timestamp;

        float baseTheta = _config.BaseThreshold;
        float adaptRate = _config.ThresholdAdaptationRate;
        int layerCount = _layers.Length;

        for (int l = 0; l < layerCount; l++)
        {
            if (currentCount == 0) break;

            var layer = _layers[l];
            bool isOutput = (l == layerCount - 1);
            int lOut = layer.OutputDim;
            float[] v = layer.Voltages;
            float[] theta = layer.Thresholds;
            float[] lastT = layer.LastTimestamps;
            float[] refUntil = layer.RefractoryUntil;
            float[] biases = layer.Biases;

            int nextCount = 0;

            if (isOutput)
            {
                bool[] outTouched = layer.ScratchTouched;
                Array.Clear(outTouched);
                int[] outTouchedList = layer.ScratchTouchedList;
                int outTouchedCount = 0;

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
                        totalSynOps += lOut;
                        for (int j = 0; j < lOut; j++)
                        {
                            totalNeuronsUpdated++;
                            if (t < refUntil[j]) continue;

                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (_decayRate > 0f)
                                    v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }

                            v[j] += wT[row + j] * inputVal;
                            if (!outTouched[j])
                            {
                                outTouched[j] = true;
                                outTouchedList[outTouchedCount++] = j;
                            }
                        }
                    }
                    else
                    {
                        int[] fOffsets = layer.ForwardOffsets!;
                        int[] fTargets = layer.ForwardTargets!;
                        float[] fWeights = layer.ForwardWeights!;
                        int start = fOffsets[src];
                        int end = fOffsets[src + 1];
                        totalSynOps += (end - start);

                        for (int k = start; k < end; k++)
                        {
                            int j = fTargets[k];
                            totalNeuronsUpdated++;
                            if (t < refUntil[j]) continue;

                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (_decayRate > 0f)
                                    v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }

                            v[j] += fWeights[k] * inputVal;
                            if (!outTouched[j])
                            {
                                outTouched[j] = true;
                                outTouchedList[outTouchedCount++] = j;
                            }
                        }
                    }
                }

                for (int ti = 0; ti < outTouchedCount; ti++)
                {
                    int j = outTouchedList[ti];
                    outTouched[j] = false;
                    float eff = v[j] + biases[j];
                    float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(eff, -20f, 20f)));
                    _outputCache[j] = 1.2f * sig - 0.1f;
                }
            }
            else
            {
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
                        totalSynOps += lOut;
                        for (int j = 0; j < lOut; j++)
                        {
                            totalNeuronsUpdated++;
                            if (t < refUntil[j]) continue;

                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (_decayRate > 0f)
                                    v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }

                            v[j] += wT[row + j] * inputVal;
                            float eff = v[j] + biases[j];

                            if (eff >= theta[j] && (MaxHiddenEventsPerStep <= 0 || nextCount < MaxHiddenEventsPerStep))
                            {
                                if (nextCount >= nextBuf.Length)
                                {
                                    Array.Resize(ref nextBuf, nextBuf.Length * 2);
                                    if (ReferenceEquals(nextBuf, _bufB)) _bufB = nextBuf; else _bufA = nextBuf;
                                }
                                nextBuf[nextCount++] = new GradedEvent(j, t, eff, (sbyte)(eff >= 0f ? 1 : -1));
                                v[j] -= theta[j];
                                theta[j] += adaptRate;
                                refUntil[j] = t + _refractoryPeriod;
                            }
                        }
                    }
                    else
                    {
                        int[] fOffsets = layer.ForwardOffsets!;
                        int[] fTargets = layer.ForwardTargets!;
                        float[] fWeights = layer.ForwardWeights!;
                        int start = fOffsets[src];
                        int end = fOffsets[src + 1];
                        totalSynOps += (end - start);

                        for (int k = start; k < end; k++)
                        {
                            int j = fTargets[k];
                            totalNeuronsUpdated++;
                            if (t < refUntil[j]) continue;

                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (_decayRate > 0f)
                                    v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }

                            v[j] += fWeights[k] * inputVal;
                            float eff = v[j] + biases[j];

                            if (eff >= theta[j] && (MaxHiddenEventsPerStep <= 0 || nextCount < MaxHiddenEventsPerStep))
                            {
                                if (nextCount >= nextBuf.Length)
                                {
                                    Array.Resize(ref nextBuf, nextBuf.Length * 2);
                                    if (ReferenceEquals(nextBuf, _bufB)) _bufB = nextBuf; else _bufA = nextBuf;
                                }
                                nextBuf[nextCount++] = new GradedEvent(j, t, eff, (sbyte)(eff >= 0f ? 1 : -1));
                                v[j] -= theta[j];
                                theta[j] += adaptRate;
                                refUntil[j] = t + _refractoryPeriod;
                            }
                        }
                    }
                }
                totalHiddenEmitted += nextCount;
            }

            currentCount = nextCount;
            (currentBuf, nextBuf) = (nextBuf, currentBuf);
        }

        _outputCache.AsSpan().CopyTo(destination);
        metrics = new EventMetrics(events.Length, totalHiddenEmitted, totalSynOps, totalNeuronsUpdated, lastTs);
    }

    /// <summary>
    /// Procesa eventos uno a uno con estado perezoso y se detiene anticipadamente en cuanto el margen de salida alcanza <paramref name="marginThreshold"/>.
    /// </summary>
    public bool TryDecideEarly(
        ReadOnlySpan<GradedEvent> events,
        float marginThreshold,
        Span<float> destination,
        out int eventsConsumed,
        out float decisionTime,
        out EventMetrics metrics)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int outDim = OutputDim;
        if (destination.Length < outDim)
            throw new ArgumentException($"El destino debe tener longitud >= {outDim}.", nameof(destination));
        if (!float.IsFinite(marginThreshold) || marginThreshold <= 0f)
            throw new ArgumentOutOfRangeException(nameof(marginThreshold));

        if (events.IsEmpty)
        {
            _outputCache.AsSpan().CopyTo(destination);
            eventsConsumed = 0;
            decisionTime = 0f;
            metrics = new EventMetrics(0, 0, 0, 0, 0f);
            return HasMargin(marginThreshold);
        }

        int inDim = InputDim;
        long totHidden = 0, totOps = 0, totNeurons = 0;
        float lastTs = events[0].Timestamp;
        for (int i = 0; i < events.Length; i++)
        {
            ref readonly var ev = ref events[i];
            if ((uint)ev.Source >= (uint)inDim)
                throw new ArgumentOutOfRangeException(nameof(events), $"Evento {i} con Source={ev.Source} fuera de [0, {inDim}).");
            if (!float.IsFinite(ev.Timestamp) || !float.IsFinite(ev.Amplitude))
                throw new ArgumentOutOfRangeException(nameof(events), $"Evento {i} contiene valores no finitos.");

            PredictSingleEventInternal(in ev, out long h, out long ops, out long nUpd);
            totHidden += h;
            totOps += ops;
            totNeurons += nUpd;
            if (ev.Timestamp > lastTs) lastTs = ev.Timestamp;

            if (HasMargin(marginThreshold))
            {
                _outputCache.AsSpan().CopyTo(destination);
                eventsConsumed = i + 1;
                decisionTime = ev.Timestamp;
                metrics = new EventMetrics(eventsConsumed, totHidden, totOps, totNeurons, lastTs);
                return true;
            }
        }

        _outputCache.AsSpan().CopyTo(destination);
        eventsConsumed = events.Length;
        decisionTime = lastTs;
        metrics = new EventMetrics(events.Length, totHidden, totOps, totNeurons, lastTs);
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void PredictSingleEventInternal(ref readonly GradedEvent firstEvent, out long totalHiddenEmitted, out long totalSynOps, out long totalNeuronsUpdated)
    {
        _bufA[0] = firstEvent;
        int currentCount = 1;
        GradedEvent[] currentBuf = _bufA;
        GradedEvent[] nextBuf = _bufB;

        totalHiddenEmitted = 0;
        totalSynOps = 0;
        totalNeuronsUpdated = 0;

        float baseTheta = _config.BaseThreshold;
        float adaptRate = _config.ThresholdAdaptationRate;
        int layerCount = _layers.Length;

        for (int l = 0; l < layerCount; l++)
        {
            if (currentCount == 0) break;

            var layer = _layers[l];
            bool isOutput = (l == layerCount - 1);
            int lOut = layer.OutputDim;
            float[] v = layer.Voltages;
            float[] theta = layer.Thresholds;
            float[] lastT = layer.LastTimestamps;
            float[] refUntil = layer.RefractoryUntil;
            float[] biases = layer.Biases;
            int nextCount = 0;

            if (isOutput)
            {
                bool[] outTouched = layer.ScratchTouched;
                Array.Clear(outTouched);
                int[] outTouchedList = layer.ScratchTouchedList;
                int outTouchedCount = 0;

                for (int e = 0; e < currentCount; e++)
                {
                    var ev = currentBuf[e];
                    int src = ev.Source;
                    float t = ev.Timestamp;
                    float inputVal = ev.Amplitude * ev.Polarity;

                    if (layer.IsFullyConnected)
                    {
                        float[] wT = layer.WeightsT!;
                        int row = src * lOut;
                        totalSynOps += lOut;
                        for (int j = 0; j < lOut; j++)
                        {
                            totalNeuronsUpdated++;
                            if (t < refUntil[j]) continue;

                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (_decayRate > 0f) v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }

                            v[j] += wT[row + j] * inputVal;
                            if (!outTouched[j])
                            {
                                outTouched[j] = true;
                                outTouchedList[outTouchedCount++] = j;
                            }
                        }
                    }
                    else
                    {
                        int[] fOffsets = layer.ForwardOffsets!;
                        int[] fTargets = layer.ForwardTargets!;
                        float[] fWeights = layer.ForwardWeights!;
                        int start = fOffsets[src];
                        int end = fOffsets[src + 1];
                        totalSynOps += (end - start);

                        for (int k = start; k < end; k++)
                        {
                            int j = fTargets[k];
                            totalNeuronsUpdated++;
                            if (t < refUntil[j]) continue;

                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (_decayRate > 0f) v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }

                            v[j] += fWeights[k] * inputVal;
                            if (!outTouched[j])
                            {
                                outTouched[j] = true;
                                outTouchedList[outTouchedCount++] = j;
                            }
                        }
                    }
                }

                for (int ti = 0; ti < outTouchedCount; ti++)
                {
                    int j = outTouchedList[ti];
                    outTouched[j] = false;
                    float eff = v[j] + biases[j];
                    float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(eff, -20f, 20f)));
                    _outputCache[j] = 1.2f * sig - 0.1f;
                }
            }
            else
            {
                for (int e = 0; e < currentCount; e++)
                {
                    var ev = currentBuf[e];
                    int src = ev.Source;
                    float t = ev.Timestamp;
                    float inputVal = ev.Amplitude * ev.Polarity;

                    if (layer.IsFullyConnected)
                    {
                        float[] wT = layer.WeightsT!;
                        int row = src * lOut;
                        totalSynOps += lOut;
                        for (int j = 0; j < lOut; j++)
                        {
                            totalNeuronsUpdated++;
                            if (t < refUntil[j]) continue;

                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (_decayRate > 0f) v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }

                            v[j] += wT[row + j] * inputVal;
                            float eff = v[j] + biases[j];

                            if (eff >= theta[j] && (MaxHiddenEventsPerStep <= 0 || nextCount < MaxHiddenEventsPerStep))
                            {
                                if (nextCount >= nextBuf.Length)
                                {
                                    Array.Resize(ref nextBuf, nextBuf.Length * 2);
                                    if (ReferenceEquals(nextBuf, _bufB)) _bufB = nextBuf; else _bufA = nextBuf;
                                }
                                nextBuf[nextCount++] = new GradedEvent(j, t, eff, (sbyte)(eff >= 0f ? 1 : -1));
                                v[j] -= theta[j];
                                theta[j] += adaptRate;
                                refUntil[j] = t + _refractoryPeriod;
                            }
                        }
                    }
                    else
                    {
                        int[] fOffsets = layer.ForwardOffsets!;
                        int[] fTargets = layer.ForwardTargets!;
                        float[] fWeights = layer.ForwardWeights!;
                        int start = fOffsets[src];
                        int end = fOffsets[src + 1];
                        totalSynOps += (end - start);

                        for (int k = start; k < end; k++)
                        {
                            int j = fTargets[k];
                            totalNeuronsUpdated++;
                            if (t < refUntil[j]) continue;

                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (_decayRate > 0f) v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }

                            v[j] += fWeights[k] * inputVal;
                            float eff = v[j] + biases[j];

                            if (eff >= theta[j] && (MaxHiddenEventsPerStep <= 0 || nextCount < MaxHiddenEventsPerStep))
                            {
                                if (nextCount >= nextBuf.Length)
                                {
                                    Array.Resize(ref nextBuf, nextBuf.Length * 2);
                                    if (ReferenceEquals(nextBuf, _bufB)) _bufB = nextBuf; else _bufA = nextBuf;
                                }
                                nextBuf[nextCount++] = new GradedEvent(j, t, eff, (sbyte)(eff >= 0f ? 1 : -1));
                                v[j] -= theta[j];
                                theta[j] += adaptRate;
                                refUntil[j] = t + _refractoryPeriod;
                            }
                        }
                    }
                }
                totalHiddenEmitted += nextCount;
            }

            currentCount = nextCount;
            (currentBuf, nextBuf) = (nextBuf, currentBuf);
        }
    }

    private bool HasMargin(float marginThreshold)
    {
        if (_outputCache.Length == 1)
            return MathF.Abs(_outputCache[0] - 0.5f) >= marginThreshold;

        float top1 = float.NegativeInfinity;
        float top2 = float.NegativeInfinity;
        for (int j = 0; j < _outputCache.Length; j++)
        {
            float val = _outputCache[j];
            if (val > top1) { top2 = top1; top1 = val; }
            else if (val > top2) { top2 = val; }
        }
        return (top1 - top2) >= marginThreshold;
    }

    /// <summary>
    /// Entrena los pesos y biases de forma coherente con la semántica perezosa de <see cref="PredictEvents"/> usando trazas temporales y surrogate gradient.
    /// </summary>
    public float TrainEvents(ReadOnlySpan<GradedEvent> events, ReadOnlySpan<float> target, float learningRate = 0.01f, bool resetState = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int outDim = OutputDim;
        if (target.Length != outDim)
            throw new ArgumentException($"target debe tener longitud {outDim}.", nameof(target));
        if (!float.IsFinite(learningRate) || learningRate < 0f)
            throw new ArgumentOutOfRangeException(nameof(learningRate));

        if (resetState) ResetState();

        int nLayers = _layers.Length;
        for (int l = 0; l < nLayers; l++)
        {
            var layer = _layers[l];
            int synCap = layer.IsFullyConnected ? (layer.InputDim * layer.OutputDim) : layer.ForwardWeights!.Length;
            layer.Eligibility ??= new float[synCap];
            layer.ActiveSynapseStamp ??= new int[synCap];
            layer.ActiveSynapseList ??= new int[synCap];
            if (layer.ActiveSynapseStampValue == int.MaxValue)
            {
                Array.Clear(layer.ActiveSynapseStamp);
                layer.ActiveSynapseStampValue = 0;
            }
            layer.ActiveSynapseStampValue++;
            Array.Clear(layer.ScratchTouched);
            Array.Clear(layer.ScratchLastEff);
            Array.Clear(layer.ScratchDelta);
        }

        const float RebaseThreshold = 14.0f;
        Span<int> activeCounts = nLayers <= 32 ? stackalloc int[nLayers] : new int[nLayers];
        Span<float> epochT0 = nLayers <= 32 ? stackalloc float[nLayers] : new float[nLayers];
        bool trackDecay = _decayRate > 0f;

        if (!events.IsEmpty)
        {
            if (_bufA.Length < events.Length)
            {
                _bufA = new GradedEvent[Math.Max(events.Length * 2, _bufA.Length * 2)];
                _bufB = new GradedEvent[_bufA.Length];
            }
            events.CopyTo(_bufA);
            int currentCount = events.Length;
            GradedEvent[] currentBuf = _bufA;
            GradedEvent[] nextBuf = _bufB;
            float baseTheta = _config.BaseThreshold;
            float adaptRate = _config.ThresholdAdaptationRate;

            for (int l = 0; l < nLayers; l++)
            {
                if (currentCount == 0) break;
                var layer = _layers[l];
                bool isOutput = (l == nLayers - 1);
                int lOut = layer.OutputDim;
                float[] v = layer.Voltages;
                float[] theta = layer.Thresholds;
                float[] lastT = layer.LastTimestamps;
                float[] refUntil = layer.RefractoryUntil;
                float[] biases = layer.Biases;
                float[] trace = layer.Eligibility!;
                int[] synStamp = layer.ActiveSynapseStamp!;
                int[] synList = layer.ActiveSynapseList!;
                int curStamp = layer.ActiveSynapseStampValue;
                int activeCount = 0;
                float t0 = currentBuf[0].Timestamp;
                float[] lastEff = layer.ScratchLastEff;
                bool[] touched = layer.ScratchTouched;
                int nextCount = 0;

                for (int e = 0; e < currentCount; e++)
                {
                    var ev = currentBuf[e];
                    int src = ev.Source;
                    float t = ev.Timestamp;
                    float inputVal = ev.Amplitude * ev.Polarity;

                    if (layer.IsFullyConnected)
                    {
                        float[] wT = layer.WeightsT!;
                        int row = src * lOut;
                        for (int j = 0; j < lOut; j++)
                        {
                            if (t < refUntil[j]) continue;
                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (trackDecay) v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }

                            int synIdx = row + j;
                            if (synStamp[synIdx] != curStamp)
                            {
                                synStamp[synIdx] = curStamp;
                                synList[activeCount++] = synIdx;
                            }
                            if (trackDecay)
                            {
                                float arg = _decayRate * (lastT[j] - t0);
                                if (arg > RebaseThreshold || arg < -RebaseThreshold)
                                {
                                    float rebaseScale = MathF.Exp(-arg);
                                    for (int a = 0; a < activeCount; a++)
                                        trace[synList[a]] *= rebaseScale;
                                    t0 = lastT[j];
                                    arg = 0f;
                                }
                                trace[synIdx] += inputVal * MathF.Exp(arg);
                            }
                            else
                            {
                                trace[synIdx] += inputVal;
                            }

                            v[j] += wT[synIdx] * inputVal;
                            float eff = v[j] + biases[j];
                            lastEff[j] = eff;
                            touched[j] = true;

                            if (!isOutput && eff >= theta[j] && (MaxHiddenEventsPerStep <= 0 || nextCount < MaxHiddenEventsPerStep))
                            {
                                if (nextCount >= nextBuf.Length)
                                {
                                    Array.Resize(ref nextBuf, nextBuf.Length * 2);
                                    if (ReferenceEquals(nextBuf, _bufB)) _bufB = nextBuf; else _bufA = nextBuf;
                                }
                                nextBuf[nextCount++] = new GradedEvent(j, t, eff, (sbyte)(eff >= 0f ? 1 : -1));
                                v[j] -= theta[j];
                                theta[j] += adaptRate;
                                refUntil[j] = t + _refractoryPeriod;
                            }
                        }
                    }
                    else
                    {
                        int[] fOffsets = layer.ForwardOffsets!;
                        int[] fTargets = layer.ForwardTargets!;
                        float[] fWeights = layer.ForwardWeights!;
                        int start = fOffsets[src];
                        int end = fOffsets[src + 1];
                        for (int k = start; k < end; k++)
                        {
                            int j = fTargets[k];
                            if (t < refUntil[j]) continue;
                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (trackDecay) v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }

                            if (synStamp[k] != curStamp)
                            {
                                synStamp[k] = curStamp;
                                synList[activeCount++] = k;
                            }
                            if (trackDecay)
                            {
                                float arg = _decayRate * (lastT[j] - t0);
                                if (arg > RebaseThreshold || arg < -RebaseThreshold)
                                {
                                    float rebaseScale = MathF.Exp(-arg);
                                    for (int a = 0; a < activeCount; a++)
                                        trace[synList[a]] *= rebaseScale;
                                    t0 = lastT[j];
                                    arg = 0f;
                                }
                                trace[k] += inputVal * MathF.Exp(arg);
                            }
                            else
                            {
                                trace[k] += inputVal;
                            }

                            v[j] += fWeights[k] * inputVal;
                            float eff = v[j] + biases[j];
                            lastEff[j] = eff;
                            touched[j] = true;

                            if (!isOutput && eff >= theta[j] && (MaxHiddenEventsPerStep <= 0 || nextCount < MaxHiddenEventsPerStep))
                            {
                                if (nextCount >= nextBuf.Length)
                                {
                                    Array.Resize(ref nextBuf, nextBuf.Length * 2);
                                    if (ReferenceEquals(nextBuf, _bufB)) _bufB = nextBuf; else _bufA = nextBuf;
                                }
                                nextBuf[nextCount++] = new GradedEvent(j, t, eff, (sbyte)(eff >= 0f ? 1 : -1));
                                v[j] -= theta[j];
                                theta[j] += adaptRate;
                                refUntil[j] = t + _refractoryPeriod;
                            }
                        }
                    }
                }

                if (isOutput)
                {
                    for (int j = 0; j < lOut; j++)
                    {
                        if (!touched[j]) continue;
                        float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(lastEff[j], -20f, 20f)));
                        _outputCache[j] = 1.2f * sig - 0.1f;
                    }
                }

                activeCounts[l] = activeCount;
                epochT0[l] = t0;
                currentCount = nextCount;
                (currentBuf, nextBuf) = (nextBuf, currentBuf);
            }
        }

        float mse = 0f;
        float[] outDelta = _layers[nLayers - 1].ScratchDelta;
        for (int j = 0; j < outDim; j++)
        {
            float err = _outputCache[j] - target[j];
            mse += err * err;
            float sig = (_outputCache[j] + 0.1f) / 1.2f;
            float dAct = 1.2f * sig * (1.0f - sig);
            outDelta[j] = (2.0f * err / outDim) * dAct;
        }
        mse /= outDim;

        if (learningRate <= 0f)
        {
            for (int l = 0; l < nLayers; l++)
            {
                float[] trace = _layers[l].Eligibility!;
                int[] synList = _layers[l].ActiveSynapseList!;
                int aCnt = activeCounts[l];
                for (int a = 0; a < aCnt; a++) trace[synList[a]] = 0f;
            }
            return mse;
        }

        // Surrogate backprop through touched neurons
        for (int l = nLayers - 2; l >= 0; l--)
        {
            var nextLayer = _layers[l + 1];
            float[] nextDelta = nextLayer.ScratchDelta;
            float[] curDelta = _layers[l].ScratchDelta;
            float[] curTheta = _layers[l].Thresholds;
            float[] curEff = _layers[l].ScratchLastEff;
            bool[] curTouched = _layers[l].ScratchTouched;

            if (nextLayer.IsFullyConnected)
            {
                float[] wT = nextLayer.WeightsT!;
                int nextOut = nextLayer.OutputDim;
                for (int i = 0; i < nextLayer.InputDim; i++)
                {
                    if (!curTouched[i]) continue;
                    float sum = 0f;
                    int row = i * nextOut;
                    for (int j = 0; j < nextOut; j++)
                        sum += nextDelta[j] * wT[row + j];
                    float diff = MathF.Abs(curEff[i] - curTheta[i]);
                    float surr = 1.0f / ((1.0f + diff) * (1.0f + diff));
                    curDelta[i] = sum * (0.25f + 0.75f * surr);
                }
            }
            else
            {
                int[] fOff = nextLayer.ForwardOffsets!;
                int[] fTgt = nextLayer.ForwardTargets!;
                float[] fW = nextLayer.ForwardWeights!;
                for (int i = 0; i < nextLayer.InputDim; i++)
                {
                    if (!curTouched[i]) continue;
                    float sum = 0f;
                    for (int k = fOff[i]; k < fOff[i + 1]; k++)
                        sum += nextDelta[fTgt[k]] * fW[k];
                    float diff = MathF.Abs(curEff[i] - curTheta[i]);
                    float surr = 1.0f / ((1.0f + diff) * (1.0f + diff));
                    curDelta[i] = sum * (0.25f + 0.75f * surr);
                }
            }
        }

        // Apply weight & bias updates on touched paths
        for (int l = 0; l < nLayers; l++)
        {
            var layer = _layers[l];
            float[] d = layer.ScratchDelta;
            float[] trace = layer.Eligibility!;
            bool[] touched = layer.ScratchTouched;
            int[] synList = layer.ActiveSynapseList!;
            int aCnt = activeCounts[l];
            int lOut = layer.OutputDim;
            float[] colDec = layer.ScratchColDecay;
            float t0 = epochT0[l];
            float[] lastT = layer.LastTimestamps;

            for (int j = 0; j < lOut; j++)
            {
                if (!touched[j]) continue;
                layer.Biases[j] -= learningRate * Math.Clamp(d[j], -1f, 1f);
                colDec[j] = trackDecay ? MathF.Exp(-_decayRate * (lastT[j] - t0)) : 1f;
            }

            if (layer.IsFullyConnected)
            {
                float[] wT = layer.WeightsT!;
                for (int a = 0; a < aCnt; a++)
                {
                    int synIdx = synList[a];
                    int j = synIdx % lOut;
                    float tr = trace[synIdx] * colDec[j];
                    trace[synIdx] = 0f;
                    if (tr == 0f) continue;
                    float grad = Math.Clamp(d[j] * tr, -1f, 1f);
                    wT[synIdx] -= learningRate * grad;
                }
            }
            else
            {
                int[] fTgt = layer.ForwardTargets!;
                float[] fW = layer.ForwardWeights!;
                for (int a = 0; a < aCnt; a++)
                {
                    int k = synList[a];
                    int j = fTgt[k];
                    float tr = trace[k] * colDec[j];
                    trace[k] = 0f;
                    if (tr == 0f) continue;
                    float grad = Math.Clamp(d[j] * tr, -1f, 1f);
                    fW[k] -= learningRate * grad;
                }
            }
        }

        return mse;
    }

    /// <summary>
    /// Entrena con logits crudos (sin sigmoide) y entropía cruzada + Adam perezoso sobre sinapsis activas.
    /// Mantiene intacta la semántica de <see cref="TrainEvents"/>.
    /// </summary>
    public float TrainEventsCrossEntropy(
        ReadOnlySpan<GradedEvent> events,
        int targetClass,
        float learningRate = 0.003f,
        bool resetState = true,
        bool useAdam = true,
        bool denseAdam = false,
        bool useMembraneDecayForTrace = true,
        float activityPenalty = 0f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int outDim = OutputDim;
        if ((uint)targetClass >= (uint)outDim)
            throw new ArgumentOutOfRangeException(nameof(targetClass));
        if (!float.IsFinite(learningRate) || learningRate < 0f)
            throw new ArgumentOutOfRangeException(nameof(learningRate));
        if (!float.IsFinite(activityPenalty) || activityPenalty < 0f)
            throw new ArgumentOutOfRangeException(nameof(activityPenalty));

        if (resetState) ResetState();

        int nLayers = _layers.Length;
        for (int l = 0; l < nLayers; l++)
        {
            var layer = _layers[l];
            int synCap = layer.IsFullyConnected ? (layer.InputDim * layer.OutputDim) : layer.ForwardWeights!.Length;
            layer.Eligibility ??= new float[synCap];
            layer.ActiveSynapseStamp ??= new int[synCap];
            layer.ActiveSynapseList ??= new int[synCap];
            if (useAdam)
            {
                layer.AdamM ??= new float[synCap];
                layer.AdamV ??= new float[synCap];
                layer.BiasAdamM ??= new float[layer.OutputDim];
                layer.BiasAdamV ??= new float[layer.OutputDim];
            }
            if (layer.ActiveSynapseStampValue == int.MaxValue)
            {
                Array.Clear(layer.ActiveSynapseStamp);
                layer.ActiveSynapseStampValue = 0;
            }
            layer.ActiveSynapseStampValue++;
            Array.Clear(layer.ScratchTouched);
            Array.Clear(layer.ScratchLastEff);
            Array.Clear(layer.ScratchDelta);
            if (activityPenalty > 0f) Array.Clear(layer.ScratchFireCount);
        }

        const float RebaseThreshold = 14.0f;
        Span<int> activeCounts = nLayers <= 32 ? stackalloc int[nLayers] : new int[nLayers];
        Span<float> epochT0 = nLayers <= 32 ? stackalloc float[nLayers] : new float[nLayers];
        float traceRate = useMembraneDecayForTrace ? _decayRate : EligibilityDecayRate;
        bool trackTraceDecay = traceRate > 0f;
        bool trackMembraneDecay = _decayRate > 0f;
        int totalHiddenEmitted = 0;

        if (!events.IsEmpty)
        {
            if (_bufA.Length < events.Length)
            {
                _bufA = new GradedEvent[Math.Max(events.Length * 2, _bufA.Length * 2)];
                _bufB = new GradedEvent[_bufA.Length];
            }
            events.CopyTo(_bufA);
            int currentCount = events.Length;
            GradedEvent[] currentBuf = _bufA;
            GradedEvent[] nextBuf = _bufB;
            float baseTheta = _config.BaseThreshold;
            float adaptRate = _config.ThresholdAdaptationRate;

            for (int l = 0; l < nLayers; l++)
            {
                if (currentCount == 0) break;
                var layer = _layers[l];
                bool isOutput = (l == nLayers - 1);
                int lOut = layer.OutputDim;
                float[] v = layer.Voltages;
                float[] theta = layer.Thresholds;
                float[] lastT = layer.LastTimestamps;
                float[] refUntil = layer.RefractoryUntil;
                float[] biases = layer.Biases;
                float[] trace = layer.Eligibility!;
                int[] synStamp = layer.ActiveSynapseStamp!;
                int[] synList = layer.ActiveSynapseList!;
                int curStamp = layer.ActiveSynapseStampValue;
                int activeCount = 0;
                float t0 = currentBuf[0].Timestamp;
                float[] lastEff = layer.ScratchLastEff;
                bool[] touched = layer.ScratchTouched;
                int[] fireCount = layer.ScratchFireCount;
                int nextCount = 0;

                for (int e = 0; e < currentCount; e++)
                {
                    var ev = currentBuf[e];
                    int src = ev.Source;
                    float t = ev.Timestamp;
                    float inputVal = ev.Amplitude * ev.Polarity;

                    if (layer.IsFullyConnected)
                    {
                        float[] wT = layer.WeightsT!;
                        int row = src * lOut;
                        for (int j = 0; j < lOut; j++)
                        {
                            if (t < refUntil[j]) continue;
                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (trackMembraneDecay) v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }

                            int synIdx = row + j;
                            if (synStamp[synIdx] != curStamp)
                            {
                                synStamp[synIdx] = curStamp;
                                synList[activeCount++] = synIdx;
                            }
                            if (trackTraceDecay)
                            {
                                float arg = traceRate * (lastT[j] - t0);
                                if (arg > RebaseThreshold || arg < -RebaseThreshold)
                                {
                                    float rebaseScale = MathF.Exp(-arg);
                                    for (int a = 0; a < activeCount; a++)
                                        trace[synList[a]] *= rebaseScale;
                                    t0 = lastT[j];
                                    arg = 0f;
                                }
                                trace[synIdx] += inputVal * MathF.Exp(arg);
                            }
                            else
                            {
                                trace[synIdx] += inputVal;
                            }

                            v[j] += wT[synIdx] * inputVal;
                            float eff = v[j] + biases[j];
                            lastEff[j] = eff;
                            touched[j] = true;

                            if (!isOutput && eff >= theta[j] && (MaxHiddenEventsPerStep <= 0 || nextCount < MaxHiddenEventsPerStep))
                            {
                                if (nextCount >= nextBuf.Length)
                                {
                                    Array.Resize(ref nextBuf, nextBuf.Length * 2);
                                    if (ReferenceEquals(nextBuf, _bufB)) _bufB = nextBuf; else _bufA = nextBuf;
                                }
                                nextBuf[nextCount++] = new GradedEvent(j, t, eff, (sbyte)(eff >= 0f ? 1 : -1));
                                if (activityPenalty > 0f) fireCount[j]++;
                                totalHiddenEmitted++;
                                v[j] -= theta[j];
                                theta[j] += adaptRate;
                                refUntil[j] = t + _refractoryPeriod;
                            }
                        }
                    }
                    else
                    {
                        int[] fOffsets = layer.ForwardOffsets!;
                        int[] fTargets = layer.ForwardTargets!;
                        float[] fWeights = layer.ForwardWeights!;
                        int start = fOffsets[src];
                        int end = fOffsets[src + 1];
                        for (int k = start; k < end; k++)
                        {
                            int j = fTargets[k];
                            if (t < refUntil[j]) continue;
                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (trackMembraneDecay) v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }

                            if (synStamp[k] != curStamp)
                            {
                                synStamp[k] = curStamp;
                                synList[activeCount++] = k;
                            }
                            if (trackTraceDecay)
                            {
                                float arg = traceRate * (lastT[j] - t0);
                                if (arg > RebaseThreshold || arg < -RebaseThreshold)
                                {
                                    float rebaseScale = MathF.Exp(-arg);
                                    for (int a = 0; a < activeCount; a++)
                                        trace[synList[a]] *= rebaseScale;
                                    t0 = lastT[j];
                                    arg = 0f;
                                }
                                trace[k] += inputVal * MathF.Exp(arg);
                            }
                            else
                            {
                                trace[k] += inputVal;
                            }

                            v[j] += fWeights[k] * inputVal;
                            float eff = v[j] + biases[j];
                            lastEff[j] = eff;
                            touched[j] = true;

                            if (!isOutput && eff >= theta[j] && (MaxHiddenEventsPerStep <= 0 || nextCount < MaxHiddenEventsPerStep))
                            {
                                if (nextCount >= nextBuf.Length)
                                {
                                    Array.Resize(ref nextBuf, nextBuf.Length * 2);
                                    if (ReferenceEquals(nextBuf, _bufB)) _bufB = nextBuf; else _bufA = nextBuf;
                                }
                                nextBuf[nextCount++] = new GradedEvent(j, t, eff, (sbyte)(eff >= 0f ? 1 : -1));
                                if (activityPenalty > 0f) fireCount[j]++;
                                totalHiddenEmitted++;
                                v[j] -= theta[j];
                                theta[j] += adaptRate;
                                refUntil[j] = t + _refractoryPeriod;
                            }
                        }
                    }
                }

                activeCounts[l] = activeCount;
                epochT0[l] = t0;
                currentCount = nextCount;
                (currentBuf, nextBuf) = (nextBuf, currentBuf);
            }
        }

        // Compute raw-logit softmax + cross-entropy loss using output voltages + biases (even for untouched outputs)
        var outLayer = _layers[nLayers - 1];
        float[] outV = outLayer.Voltages;
        float[] outB = outLayer.Biases;
        float[] outDelta = outLayer.ScratchDelta;
        float maxLogit = float.NegativeInfinity;
        for (int j = 0; j < outDim; j++)
        {
            float logit = outV[j] + outB[j];
            outDelta[j] = logit;
            if (logit > maxLogit) maxLogit = logit;
            float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(logit, -20f, 20f)));
            _outputCache[j] = 1.2f * sig - 0.1f;
        }
        float sumExp = 0f;
        for (int j = 0; j < outDim; j++)
        {
            float e = MathF.Exp(Math.Clamp(outDelta[j] - maxLogit, -20f, 20f));
            outDelta[j] = e;
            sumExp += e;
        }
        float invSum = 1.0f / MathF.Max(sumExp, 1e-12f);
        float ceLoss = 0f;
        for (int j = 0; j < outDim; j++)
        {
            float prob = outDelta[j] * invSum;
            if (j == targetClass)
            {
                ceLoss = -MathF.Log(MathF.Max(prob, 1e-12f));
                outDelta[j] = prob - 1.0f;
            }
            else
            {
                outDelta[j] = prob;
            }
        }

        if (activityPenalty > 0f) ceLoss += activityPenalty * totalHiddenEmitted;

        if (learningRate <= 0f)
        {
            for (int l = 0; l < nLayers; l++)
            {
                float[] trace = _layers[l].Eligibility!;
                int[] synList = _layers[l].ActiveSynapseList!;
                int aCnt = activeCounts[l];
                for (int a = 0; a < aCnt; a++) trace[synList[a]] = 0f;
            }
            return ceLoss;
        }

        // Surrogate backprop through touched neurons
        for (int l = nLayers - 2; l >= 0; l--)
        {
            var nextLayer = _layers[l + 1];
            float[] nextDelta = nextLayer.ScratchDelta;
            float[] curDelta = _layers[l].ScratchDelta;
            float[] curTheta = _layers[l].Thresholds;
            float[] curEff = _layers[l].ScratchLastEff;
            bool[] curTouched = _layers[l].ScratchTouched;
            int[] curFireCount = _layers[l].ScratchFireCount;

            if (nextLayer.IsFullyConnected)
            {
                float[] wT = nextLayer.WeightsT!;
                int nextOut = nextLayer.OutputDim;
                for (int i = 0; i < nextLayer.InputDim; i++)
                {
                    if (!curTouched[i]) continue;
                    float sum = 0f;
                    int row = i * nextOut;
                    for (int j = 0; j < nextOut; j++)
                        sum += nextDelta[j] * wT[row + j];
                    float diff = MathF.Abs(curEff[i] - curTheta[i]);
                    float surr = 1.0f / ((1.0f + diff) * (1.0f + diff));
                    float actPen = activityPenalty > 0f ? activityPenalty * curFireCount[i] : 0f;
                    curDelta[i] = (sum + actPen) * (0.25f + 0.75f * surr);
                }
            }
            else
            {
                int[] fOff = nextLayer.ForwardOffsets!;
                int[] fTgt = nextLayer.ForwardTargets!;
                float[] fW = nextLayer.ForwardWeights!;
                for (int i = 0; i < nextLayer.InputDim; i++)
                {
                    if (!curTouched[i]) continue;
                    float sum = 0f;
                    for (int k = fOff[i]; k < fOff[i + 1]; k++)
                        sum += nextDelta[fTgt[k]] * fW[k];
                    float diff = MathF.Abs(curEff[i] - curTheta[i]);
                    float surr = 1.0f / ((1.0f + diff) * (1.0f + diff));
                    float actPen = activityPenalty > 0f ? activityPenalty * curFireCount[i] : 0f;
                    curDelta[i] = (sum + actPen) * (0.25f + 0.75f * surr);
                }
            }
        }

        float bc1 = 1f, bc2 = 1f;
        if (useAdam)
        {
            _eventAdamStep++;
            bc1 = 1.0f - MathF.Pow(0.9f, _eventAdamStep);
            bc2 = 1.0f - MathF.Pow(0.999f, _eventAdamStep);
        }

        for (int l = 0; l < nLayers; l++)
        {
            var layer = _layers[l];
            float[] d = layer.ScratchDelta;
            float[] trace = layer.Eligibility!;
            bool[] touched = layer.ScratchTouched;
            int[] synList = layer.ActiveSynapseList!;
            int aCnt = activeCounts[l];
            int lOut = layer.OutputDim;
            float[] colDec = layer.ScratchColDecay;
            float t0 = epochT0[l];
            float[] lastT = layer.LastTimestamps;

            float[]? bm = layer.BiasAdamM;
            float[]? bv = layer.BiasAdamV;
            for (int j = 0; j < lOut; j++)
            {
                if (l == nLayers - 1 || touched[j])
                {
                    float g = Math.Clamp(d[j], -1f, 1f);
                    if (useAdam)
                    {
                        bm![j] = 0.9f * bm[j] + 0.1f * g;
                        bv![j] = 0.999f * bv[j] + 0.001f * g * g;
                        layer.Biases[j] -= learningRate * (bm[j] / bc1) / (MathF.Sqrt(bv[j] / bc2) + 1e-8f);
                    }
                    else
                    {
                        layer.Biases[j] -= learningRate * g;
                    }
                }
                if (touched[j])
                    colDec[j] = trackTraceDecay ? MathF.Exp(-traceRate * (lastT[j] - t0)) : 1f;
            }

            float[]? am = layer.AdamM;
            float[]? av = layer.AdamV;
            if (useAdam && denseAdam)
            {
                int synCap = layer.IsFullyConnected ? (layer.InputDim * layer.OutputDim) : layer.ForwardWeights!.Length;
                int[] synStamp = layer.ActiveSynapseStamp!;
                int curStamp = layer.ActiveSynapseStampValue;
                if (layer.IsFullyConnected)
                {
                    float[] wT = layer.WeightsT!;
                    for (int synIdx = 0; synIdx < synCap; synIdx++)
                    {
                        float grad = 0f;
                        if (synStamp[synIdx] == curStamp)
                        {
                            int j = synIdx % lOut;
                            float tr = trace[synIdx] * colDec[j];
                            trace[synIdx] = 0f;
                            if (tr != 0f) grad = Math.Clamp(d[j] * tr, -1f, 1f);
                        }
                        am![synIdx] = 0.9f * am[synIdx] + 0.1f * grad;
                        av![synIdx] = 0.999f * av[synIdx] + 0.001f * grad * grad;
                        wT[synIdx] -= learningRate * (am[synIdx] / bc1) / (MathF.Sqrt(av[synIdx] / bc2) + 1e-8f);
                    }
                }
                else
                {
                    int[] fTgt = layer.ForwardTargets!;
                    float[] fW = layer.ForwardWeights!;
                    for (int k = 0; k < synCap; k++)
                    {
                        float grad = 0f;
                        if (synStamp[k] == curStamp)
                        {
                            int j = fTgt[k];
                            float tr = trace[k] * colDec[j];
                            trace[k] = 0f;
                            if (tr != 0f) grad = Math.Clamp(d[j] * tr, -1f, 1f);
                        }
                        am![k] = 0.9f * am[k] + 0.1f * grad;
                        av![k] = 0.999f * av[k] + 0.001f * grad * grad;
                        fW[k] -= learningRate * (am[k] / bc1) / (MathF.Sqrt(av[k] / bc2) + 1e-8f);
                    }
                }
            }
            else if (layer.IsFullyConnected)
            {
                float[] wT = layer.WeightsT!;
                for (int a = 0; a < aCnt; a++)
                {
                    int synIdx = synList[a];
                    int j = synIdx % lOut;
                    float tr = trace[synIdx] * colDec[j];
                    trace[synIdx] = 0f;
                    if (tr == 0f) continue;
                    float grad = Math.Clamp(d[j] * tr, -1f, 1f);
                    if (useAdam)
                    {
                        am![synIdx] = 0.9f * am[synIdx] + 0.1f * grad;
                        av![synIdx] = 0.999f * av[synIdx] + 0.001f * grad * grad;
                        wT[synIdx] -= learningRate * (am[synIdx] / bc1) / (MathF.Sqrt(av[synIdx] / bc2) + 1e-8f);
                    }
                    else
                    {
                        wT[synIdx] -= learningRate * grad;
                    }
                }
            }
            else
            {
                int[] fTgt = layer.ForwardTargets!;
                float[] fW = layer.ForwardWeights!;
                for (int a = 0; a < aCnt; a++)
                {
                    int k = synList[a];
                    int j = fTgt[k];
                    float tr = trace[k] * colDec[j];
                    trace[k] = 0f;
                    if (tr == 0f) continue;
                    float grad = Math.Clamp(d[j] * tr, -1f, 1f);
                    if (useAdam)
                    {
                        am![k] = 0.9f * am[k] + 0.1f * grad;
                        av![k] = 0.999f * av[k] + 0.001f * grad * grad;
                        fW[k] -= learningRate * (am[k] / bc1) / (MathF.Sqrt(av[k] / bc2) + 1e-8f);
                    }
                    else
                    {
                        fW[k] -= learningRate * grad;
                    }
                }
            }
        }

        return ceLoss;
    }

    /// <summary>
    /// Inicia un mini-batch opt-in para acumular gradientes de entropía cruzada antes de aplicar un paso Adam.
    /// No afecta a <see cref="PredictEvents"/> ni a modelos congelados (<see cref="FreezeTemporal"/>).
    /// </summary>
    public void BeginMiniBatch()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        for (int l = 0; l < _layers.Length; l++)
        {
            var layer = _layers[l];
            int synCap = layer.IsFullyConnected ? (layer.InputDim * layer.OutputDim) : layer.ForwardWeights!.Length;
            layer.GradAccum ??= new float[synCap];
            layer.BiasGradAccum ??= new float[layer.OutputDim];
            layer.AdamM ??= new float[synCap];
            layer.AdamV ??= new float[synCap];
            layer.BiasAdamM ??= new float[layer.OutputDim];
            layer.BiasAdamV ??= new float[layer.OutputDim];
            Array.Clear(layer.GradAccum);
            Array.Clear(layer.BiasGradAccum);
        }
        _miniBatchCount = 0;
        _miniBatchActive = true;
    }

    /// <summary>
    /// Acumula el gradiente de entropía cruzada de una muestra dentro del mini-batch activo (iniciado con <see cref="BeginMiniBatch"/>).
    /// </summary>
    public float AccumulateEventsCrossEntropy(
        ReadOnlySpan<GradedEvent> events,
        int targetClass,
        bool resetState = true,
        bool useMembraneDecayForTrace = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_miniBatchActive)
            throw new InvalidOperationException("Llame a BeginMiniBatch() antes de AccumulateEventsCrossEntropy().");
        int outDim = OutputDim;
        if ((uint)targetClass >= (uint)outDim)
            throw new ArgumentOutOfRangeException(nameof(targetClass));

        if (resetState) ResetState();

        int nLayers = _layers.Length;
        for (int l = 0; l < nLayers; l++)
        {
            var layer = _layers[l];
            int synCap = layer.IsFullyConnected ? (layer.InputDim * layer.OutputDim) : layer.ForwardWeights!.Length;
            layer.Eligibility ??= new float[synCap];
            layer.ActiveSynapseStamp ??= new int[synCap];
            layer.ActiveSynapseList ??= new int[synCap];
            if (layer.ActiveSynapseStampValue == int.MaxValue)
            {
                Array.Clear(layer.ActiveSynapseStamp);
                layer.ActiveSynapseStampValue = 0;
            }
            layer.ActiveSynapseStampValue++;
            Array.Clear(layer.ScratchTouched);
            Array.Clear(layer.ScratchLastEff);
            Array.Clear(layer.ScratchDelta);
        }

        const float RebaseThreshold = 14.0f;
        Span<int> activeCounts = nLayers <= 32 ? stackalloc int[nLayers] : new int[nLayers];
        Span<float> epochT0 = nLayers <= 32 ? stackalloc float[nLayers] : new float[nLayers];
        float traceRate = useMembraneDecayForTrace ? _decayRate : EligibilityDecayRate;
        bool trackTraceDecay = traceRate > 0f;
        bool trackMembraneDecay = _decayRate > 0f;

        if (!events.IsEmpty)
        {
            if (_bufA.Length < events.Length)
            {
                _bufA = new GradedEvent[Math.Max(events.Length * 2, _bufA.Length * 2)];
                _bufB = new GradedEvent[_bufA.Length];
            }
            events.CopyTo(_bufA);
            int currentCount = events.Length;
            GradedEvent[] currentBuf = _bufA;
            GradedEvent[] nextBuf = _bufB;
            float baseTheta = _config.BaseThreshold;
            float adaptRate = _config.ThresholdAdaptationRate;

            for (int l = 0; l < nLayers; l++)
            {
                if (currentCount == 0) break;
                var layer = _layers[l];
                bool isOutput = (l == nLayers - 1);
                int lOut = layer.OutputDim;
                float[] v = layer.Voltages;
                float[] theta = layer.Thresholds;
                float[] lastT = layer.LastTimestamps;
                float[] refUntil = layer.RefractoryUntil;
                float[] biases = layer.Biases;
                float[] trace = layer.Eligibility!;
                int[] synStamp = layer.ActiveSynapseStamp!;
                int[] synList = layer.ActiveSynapseList!;
                int curStamp = layer.ActiveSynapseStampValue;
                int activeCount = 0;
                float t0 = currentBuf[0].Timestamp;
                float[] lastEff = layer.ScratchLastEff;
                bool[] touched = layer.ScratchTouched;
                int nextCount = 0;

                for (int e = 0; e < currentCount; e++)
                {
                    var ev = currentBuf[e];
                    int src = ev.Source;
                    float t = ev.Timestamp;
                    float inputVal = ev.Amplitude * ev.Polarity;

                    if (layer.IsFullyConnected)
                    {
                        float[] wT = layer.WeightsT!;
                        int row = src * lOut;
                        for (int j = 0; j < lOut; j++)
                        {
                            if (t < refUntil[j]) continue;
                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (trackMembraneDecay) v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }
                            int synIdx = row + j;
                            if (synStamp[synIdx] != curStamp) { synStamp[synIdx] = curStamp; synList[activeCount++] = synIdx; }
                            if (trackTraceDecay)
                            {
                                float arg = traceRate * (lastT[j] - t0);
                                if (arg > RebaseThreshold || arg < -RebaseThreshold)
                                {
                                    float rebaseScale = MathF.Exp(-arg);
                                    for (int a = 0; a < activeCount; a++) trace[synList[a]] *= rebaseScale;
                                    t0 = lastT[j]; arg = 0f;
                                }
                                trace[synIdx] += inputVal * MathF.Exp(arg);
                            }
                            else trace[synIdx] += inputVal;
                            v[j] += wT[synIdx] * inputVal;
                            float eff = v[j] + biases[j];
                            lastEff[j] = eff;
                            touched[j] = true;
                            if (!isOutput && eff >= theta[j] && (MaxHiddenEventsPerStep <= 0 || nextCount < MaxHiddenEventsPerStep))
                            {
                                if (nextCount >= nextBuf.Length)
                                {
                                    Array.Resize(ref nextBuf, nextBuf.Length * 2);
                                    if (ReferenceEquals(nextBuf, _bufB)) _bufB = nextBuf; else _bufA = nextBuf;
                                }
                                nextBuf[nextCount++] = new GradedEvent(j, t, eff, (sbyte)(eff >= 0f ? 1 : -1));
                                v[j] -= theta[j];
                                theta[j] += adaptRate;
                                refUntil[j] = t + _refractoryPeriod;
                            }
                        }
                    }
                    else
                    {
                        int[] fOffsets = layer.ForwardOffsets!;
                        int[] fTargets = layer.ForwardTargets!;
                        float[] fWeights = layer.ForwardWeights!;
                        int start = fOffsets[src];
                        int end = fOffsets[src + 1];
                        for (int k = start; k < end; k++)
                        {
                            int j = fTargets[k];
                            if (t < refUntil[j]) continue;
                            float dt = t - lastT[j];
                            if (dt > 0f)
                            {
                                if (trackMembraneDecay) v[j] *= MathF.Exp(-dt * _decayRate);
                                if (_threshDecayRate > 0f && theta[j] != baseTheta)
                                    theta[j] = baseTheta + (theta[j] - baseTheta) * MathF.Exp(-dt * _threshDecayRate);
                                lastT[j] = t;
                            }
                            if (synStamp[k] != curStamp) { synStamp[k] = curStamp; synList[activeCount++] = k; }
                            if (trackTraceDecay)
                            {
                                float arg = traceRate * (lastT[j] - t0);
                                if (arg > RebaseThreshold || arg < -RebaseThreshold)
                                {
                                    float rebaseScale = MathF.Exp(-arg);
                                    for (int a = 0; a < activeCount; a++) trace[synList[a]] *= rebaseScale;
                                    t0 = lastT[j]; arg = 0f;
                                }
                                trace[k] += inputVal * MathF.Exp(arg);
                            }
                            else trace[k] += inputVal;
                            v[j] += fWeights[k] * inputVal;
                            float eff = v[j] + biases[j];
                            lastEff[j] = eff;
                            touched[j] = true;
                            if (!isOutput && eff >= theta[j] && (MaxHiddenEventsPerStep <= 0 || nextCount < MaxHiddenEventsPerStep))
                            {
                                if (nextCount >= nextBuf.Length)
                                {
                                    Array.Resize(ref nextBuf, nextBuf.Length * 2);
                                    if (ReferenceEquals(nextBuf, _bufB)) _bufB = nextBuf; else _bufA = nextBuf;
                                }
                                nextBuf[nextCount++] = new GradedEvent(j, t, eff, (sbyte)(eff >= 0f ? 1 : -1));
                                v[j] -= theta[j];
                                theta[j] += adaptRate;
                                refUntil[j] = t + _refractoryPeriod;
                            }
                        }
                    }
                }
                activeCounts[l] = activeCount;
                epochT0[l] = t0;
                currentCount = nextCount;
                (currentBuf, nextBuf) = (nextBuf, currentBuf);
            }
        }

        var outLayer = _layers[nLayers - 1];
        float[] outV = outLayer.Voltages;
        float[] outB = outLayer.Biases;
        float[] outDelta = outLayer.ScratchDelta;
        float maxLogit = float.NegativeInfinity;
        for (int j = 0; j < outDim; j++)
        {
            float logit = outV[j] + outB[j];
            outDelta[j] = logit;
            if (logit > maxLogit) maxLogit = logit;
            float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(logit, -20f, 20f)));
            _outputCache[j] = 1.2f * sig - 0.1f;
        }
        float sumExp = 0f;
        for (int j = 0; j < outDim; j++) { float e = MathF.Exp(Math.Clamp(outDelta[j] - maxLogit, -20f, 20f)); outDelta[j] = e; sumExp += e; }
        float invSum = 1.0f / MathF.Max(sumExp, 1e-12f);
        float ceLoss = 0f;
        for (int j = 0; j < outDim; j++)
        {
            float prob = outDelta[j] * invSum;
            if (j == targetClass) { ceLoss = -MathF.Log(MathF.Max(prob, 1e-12f)); outDelta[j] = prob - 1.0f; }
            else outDelta[j] = prob;
        }

        for (int l = nLayers - 2; l >= 0; l--)
        {
            var nextLayer = _layers[l + 1];
            float[] nextMod = nextLayer.ScratchDelta;
            float[] curMod = _layers[l].ScratchDelta;
            float[] curTheta = _layers[l].Thresholds;
            float[] curEff = _layers[l].ScratchLastEff;
            bool[] curTouched = _layers[l].ScratchTouched;
            if (nextLayer.IsFullyConnected)
            {
                float[] wT = nextLayer.WeightsT!;
                int nextOut = nextLayer.OutputDim;
                for (int i = 0; i < nextLayer.InputDim; i++)
                {
                    if (!curTouched[i]) continue;
                    float sum = 0f; int row = i * nextOut;
                    for (int j = 0; j < nextOut; j++) sum += nextMod[j] * wT[row + j];
                    float diff = MathF.Abs(curEff[i] - curTheta[i]);
                    float surr = 1.0f / ((1.0f + diff) * (1.0f + diff));
                    curMod[i] = sum * (0.25f + 0.75f * surr);
                }
            }
            else
            {
                int[] fOff = nextLayer.ForwardOffsets!;
                int[] fTgt = nextLayer.ForwardTargets!;
                float[] fW = nextLayer.ForwardWeights!;
                for (int i = 0; i < nextLayer.InputDim; i++)
                {
                    if (!curTouched[i]) continue;
                    float sum = 0f;
                    for (int k = fOff[i]; k < fOff[i + 1]; k++) sum += nextMod[fTgt[k]] * fW[k];
                    float diff = MathF.Abs(curEff[i] - curTheta[i]);
                    float surr = 1.0f / ((1.0f + diff) * (1.0f + diff));
                    curMod[i] = sum * (0.25f + 0.75f * surr);
                }
            }
        }

        for (int l = 0; l < nLayers; l++)
        {
            var layer = _layers[l];
            float[] d = layer.ScratchDelta;
            float[] trace = layer.Eligibility!;
            bool[] touched = layer.ScratchTouched;
            int[] synList = layer.ActiveSynapseList!;
            int aCnt = activeCounts[l];
            int lOut = layer.OutputDim;
            float[] colDec = layer.ScratchColDecay;
            float t0 = epochT0[l];
            float[] lastT = layer.LastTimestamps;
            float[] gAccum = layer.GradAccum!;
            float[] bgAccum = layer.BiasGradAccum!;

            for (int j = 0; j < lOut; j++)
            {
                if (l == nLayers - 1 || touched[j]) bgAccum[j] += Math.Clamp(d[j], -1f, 1f);
                if (touched[j]) colDec[j] = trackTraceDecay ? MathF.Exp(-traceRate * (lastT[j] - t0)) : 1f;
            }
            if (layer.IsFullyConnected)
            {
                for (int a = 0; a < aCnt; a++)
                {
                    int synIdx = synList[a];
                    int j = synIdx % lOut;
                    float tr = trace[synIdx] * colDec[j];
                    trace[synIdx] = 0f;
                    if (tr == 0f) continue;
                    gAccum[synIdx] += Math.Clamp(d[j] * tr, -1f, 1f);
                }
            }
            else
            {
                int[] fTgt = layer.ForwardTargets!;
                for (int a = 0; a < aCnt; a++)
                {
                    int k = synList[a];
                    int j = fTgt[k];
                    float tr = trace[k] * colDec[j];
                    trace[k] = 0f;
                    if (tr == 0f) continue;
                    gAccum[k] += Math.Clamp(d[j] * tr, -1f, 1f);
                }
            }
        }

        _miniBatchCount++;
        return ceLoss;
    }

    /// <summary>
    /// Aplica un paso Adam usando el promedio de los gradientes acumulados en el mini-batch actual y cierra el mini-batch.
    /// </summary>
    public void ApplyMiniBatchAdam(float learningRate = 0.001f)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_miniBatchActive)
            throw new InvalidOperationException("No hay un mini-batch activo. Llame a BeginMiniBatch() primero.");
        if (!float.IsFinite(learningRate) || learningRate < 0f)
            throw new ArgumentOutOfRangeException(nameof(learningRate));

        _miniBatchActive = false;
        if (_miniBatchCount == 0 || learningRate <= 0f) return;

        float invB = 1.0f / _miniBatchCount;
        _eventAdamStep++;
        float bc1 = 1.0f - MathF.Pow(0.9f, _eventAdamStep);
        float bc2 = 1.0f - MathF.Pow(0.999f, _eventAdamStep);

        for (int l = 0; l < _layers.Length; l++)
        {
            var layer = _layers[l];
            float[] bg = layer.BiasGradAccum!;
            float[] bm = layer.BiasAdamM!;
            float[] bv = layer.BiasAdamV!;
            for (int j = 0; j < layer.OutputDim; j++)
            {
                float g = bg[j] * invB;
                if (g == 0f) continue;
                bm[j] = 0.9f * bm[j] + 0.1f * g;
                bv[j] = 0.999f * bv[j] + 0.001f * g * g;
                layer.Biases[j] -= learningRate * (bm[j] / bc1) / (MathF.Sqrt(bv[j] / bc2) + 1e-8f);
            }

            float[] gArr = layer.GradAccum!;
            float[] am = layer.AdamM!;
            float[] av = layer.AdamV!;
            float[] w = layer.IsFullyConnected ? layer.WeightsT! : layer.ForwardWeights!;
            for (int i = 0; i < w.Length; i++)
            {
                float g = gArr[i] * invB;
                if (g == 0f) continue;
                am[i] = 0.9f * am[i] + 0.1f * g;
                av[i] = 0.999f * av[i] + 0.001f * g * g;
                w[i] -= learningRate * (am[i] / bc1) / (MathF.Sqrt(av[i] / bc2) + 1e-8f);
            }
        }
        _miniBatchCount = 0;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
    }
}
