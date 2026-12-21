using System;
using _103KNN.Neuromorphic.Core;

namespace _103KNN.Temporal;

/// <summary>
/// Red de eventos graduados opt-in con <c>K</c> compartimentos temporales unipolares log-espaciados
/// solo en la primera capa oculta (<c>K=3</c> por defecto, configurable).
/// Mantiene estado perezoso exacto (<c>K</c> flotantes por neurona oculta), cero temporizadores,
/// disparo unilateral y <c>Exp</c> compartido por evento en fanout denso.
/// </summary>
public sealed class TemporalMultiTauNetwork
{
    public static readonly float[] DefaultLambdasK3 = { 20.0f, 4.0f, 0.8f }; // tau = 0.05, 0.25, 1.25

    private readonly int _inDim;
    private readonly int _hidDim;
    private readonly int _outDim;
    private readonly int _k;
    private readonly float[] _lambdas;
    private readonly float _baseTheta;
    private readonly float _adaptRate;
    private readonly float _refPeriod;
    private readonly float _outDecayRate;

    private readonly float[] _w1; // [in * hid * K]
    private readonly float[] _b1; // [hid]
    private readonly float[] _w2; // [hid * out]
    private readonly float[] _b2; // [out]

    private readonly float[] _m1, _v1, _mb1, _vb1;
    private readonly float[] _m2, _v2, _mb2, _vb2;

    private readonly float[] _s;        // [hid * K]
    private readonly float[] _th1;      // [hid]
    private readonly float[] _ref1;     // [hid]
    private readonly float[] _lastT1;   // [hid]
    private readonly float[] _vOut;     // [out]
    private readonly float[] _lastTOut; // [out]
    private readonly float[] _outCache; // [out]

    private readonly float[] _expBuf;
    private readonly float[] _trace1;
    private readonly float[] _trace2;
    private readonly float[] _lastEff1;
    private readonly bool[] _touched1;
    private readonly float[] _delta1;
    private readonly float[] _delta2;
    private readonly float[] _probs;
    private GradedEvent[] _hidBuf;
    private int _adamStep;
    private bool _hasAnyEvent1;
    private float _globalLastT1;

    public int InputDim => _inDim;
    public int HiddenDim => _hidDim;
    public int OutputDim => _outDim;
    public int CompartmentCount => _k;
    public int ParameterCount => _w1.Length + _b1.Length + _w2.Length + _b2.Length;
    public int HiddenStateFloats => _hidDim * _k;
    public int MaxHiddenEventsPerStep { get; set; } = 32;

    public TemporalMultiTauNetwork(
        int inputDim,
        int hiddenDim,
        int outputDim,
        float[]? lambdas = null,
        float outDecayRate = 1.0498221f,
        float baseThreshold = 0.10f,
        float thresholdAdaptationRate = 0.02f,
        float refractoryPeriod = 0.005f,
        int seed = 103)
    {
        if (inputDim <= 0) throw new ArgumentOutOfRangeException(nameof(inputDim));
        if (hiddenDim <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenDim));
        if (outputDim <= 0) throw new ArgumentOutOfRangeException(nameof(outputDim));

        _inDim = inputDim;
        _hidDim = hiddenDim;
        _outDim = outputDim;
        _lambdas = lambdas != null ? (float[])lambdas.Clone() : (float[])DefaultLambdasK3.Clone();
        if (_lambdas.Length == 0) throw new ArgumentException("Se requiere al menos un compartimento.", nameof(lambdas));
        _k = _lambdas.Length;

        _outDecayRate = outDecayRate;
        _baseTheta = baseThreshold;
        _adaptRate = thresholdAdaptationRate;
        _refPeriod = refractoryPeriod;

        var rng = new Random(seed);
        float s1 = MathF.Sqrt(2.0f / MathF.Max(inputDim, 1)) / MathF.Sqrt(_k);
        _w1 = new float[inputDim * hiddenDim * _k];
        for (int i = 0; i < _w1.Length; i++) _w1[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * s1);
        _b1 = new float[hiddenDim];
        _m1 = new float[_w1.Length];
        _v1 = new float[_w1.Length];
        _mb1 = new float[hiddenDim];
        _vb1 = new float[hiddenDim];

        float s2 = MathF.Sqrt(2.0f / MathF.Max(hiddenDim, 1));
        _w2 = new float[hiddenDim * outputDim];
        for (int i = 0; i < _w2.Length; i++) _w2[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * s2);
        _b2 = new float[outputDim];
        _m2 = new float[_w2.Length];
        _v2 = new float[_w2.Length];
        _mb2 = new float[outputDim];
        _vb2 = new float[outputDim];

        _s = new float[hiddenDim * _k];
        _th1 = new float[hiddenDim];
        _ref1 = new float[hiddenDim];
        _lastT1 = new float[hiddenDim];
        Array.Fill(_th1, baseThreshold);
        Array.Fill(_ref1, -1f);

        _vOut = new float[outputDim];
        _lastTOut = new float[outputDim];
        _outCache = new float[outputDim];

        _expBuf = new float[_k];
        _trace1 = new float[_w1.Length];
        _trace2 = new float[_w2.Length];
        _lastEff1 = new float[hiddenDim];
        _touched1 = new bool[hiddenDim];
        _delta1 = new float[hiddenDim];
        _delta2 = new float[outputDim];
        _probs = new float[outputDim];
        _hidBuf = new GradedEvent[Math.Max(64, hiddenDim * 2)];
    }

    /// <summary>Construye una red con <c>K</c> constantes log-espaciadas entre <paramref name="minTau"/> y <paramref name="maxTau"/>.</summary>
    public static float[] CreateLogSpacedLambdas(int k, float minTau = 0.05f, float maxTau = 1.25f)
    {
        if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
        if (k == 1) return new[] { 1.0f / MathF.Max(minTau, 1e-4f) };
        var lams = new float[k];
        float logMin = MathF.Log(MathF.Max(minTau, 1e-4f));
        float logMax = MathF.Log(MathF.Max(maxTau, minTau));
        for (int i = 0; i < k; i++)
        {
            float frac = i / (float)(k - 1);
            lams[i] = 1.0f / MathF.Exp(logMin + frac * (logMax - logMin));
        }
        return lams;
    }

    /// <summary>Carga pesos exactos en formato <c>[in * out * K]</c> (útil para tests de equivalencia).</summary>
    public void SetWeights(ReadOnlySpan<float> w1, ReadOnlySpan<float> b1, ReadOnlySpan<float> w2, ReadOnlySpan<float> b2)
    {
        w1.CopyTo(_w1);
        b1.CopyTo(_b1);
        w2.CopyTo(_w2);
        b2.CopyTo(_b2);
    }

    public void ResetState()
    {
        Array.Clear(_s);
        Array.Fill(_th1, _baseTheta);
        Array.Fill(_ref1, -1f);
        Array.Clear(_lastT1);
        _hasAnyEvent1 = false;
        _globalLastT1 = 0f;
        Array.Clear(_vOut);
        Array.Clear(_lastTOut);
        Array.Clear(_outCache);
    }

    public void PredictEvents(ReadOnlySpan<GradedEvent> events, Span<float> destination, out EventMetrics metrics)
    {
        if (events.IsEmpty)
        {
            _outCache.AsSpan().CopyTo(destination);
            metrics = new EventMetrics(0, 0, 0, 0, 0f);
            return;
        }

        int hidCount = 0;
        long synOps = 0;
        long neuronsUpdated = 0;
        float lastTimestamp = events[^1].Timestamp;
        int k = _k;
        int maxHid = MaxHiddenEventsPerStep;

        for (int e = 0; e < events.Length; e++)
        {
            var ev = events[e];
            int src = ev.Source;
            float t = ev.Timestamp;
            float x = ev.Amplitude * ev.Polarity;

            float gdt = _hasAnyEvent1 ? (t - _globalLastT1) : t;
            bool sharedDecay = gdt > 0f;
            if (sharedDecay)
                for (int c = 0; c < k; c++) _expBuf[c] = MathF.Exp(-gdt * _lambdas[c]);
            if (!_hasAnyEvent1 || gdt > 0f) { _globalLastT1 = t; _hasAnyEvent1 = true; }

            int rowW = src * _hidDim;
            for (int j = 0; j < _hidDim; j++)
            {
                if (t < _ref1[j]) continue;
                float dt = t - _lastT1[j];
                bool exactShared = (dt == gdt) && sharedDecay;
                bool doDecay = dt > 0f;

                int sBase = j * k;
                float sum = _b1[j];
                if (k == 1)
                {
                    float sv = _s[j];
                    if (doDecay) sv *= exactShared ? _expBuf[0] : MathF.Exp(-dt * _lambdas[0]);
                    sv += _w1[rowW + j] * x;
                    _s[j] = sv;
                    sum += sv;
                }
                else
                {
                    int wBase = (rowW + j) * k;
                    for (int c = 0; c < k; c++)
                    {
                        float sv = _s[sBase + c];
                        if (doDecay) sv *= exactShared ? _expBuf[c] : MathF.Exp(-dt * _lambdas[c]);
                        sv += _w1[wBase + c] * x;
                        _s[sBase + c] = sv;
                        sum += sv;
                    }
                }
                if (doDecay) _lastT1[j] = t;
                synOps++;
                neuronsUpdated++;

                float th = _th1[j];
                if (sum >= th && (maxHid <= 0 || hidCount < maxHid))
                {
                    if (hidCount >= _hidBuf.Length) Array.Resize(ref _hidBuf, _hidBuf.Length * 2);
                    _hidBuf[hidCount++] = new GradedEvent(j, t, sum, 1);
                    if (k == 1)
                    {
                        _s[j] -= th;
                    }
                    else
                    {
                        float vOnly = sum - _b1[j];
                        float scale = MathF.Abs(vOnly) > 1e-6f ? MathF.Max(0f, 1.0f - th / MathF.Abs(vOnly)) : 0f;
                        for (int c = 0; c < k; c++) _s[sBase + c] *= scale;
                    }
                    _th1[j] = th + _adaptRate;
                    _ref1[j] = t + _refPeriod;
                }
            }
        }

        for (int e = 0; e < hidCount; e++)
        {
            var ev = _hidBuf[e];
            int src = ev.Source;
            float t = ev.Timestamp;
            float x = ev.Amplitude * ev.Polarity;
            int row = src * _outDim;
            for (int j = 0; j < _outDim; j++)
            {
                float dt = t - _lastTOut[j];
                if (dt > 0f)
                {
                    _vOut[j] *= MathF.Exp(-dt * _outDecayRate);
                    _lastTOut[j] = t;
                }
                _vOut[j] += _w2[row + j] * x;
                synOps++;
                neuronsUpdated++;
            }
        }

        for (int j = 0; j < _outDim; j++)
        {
            float logit = _vOut[j] + _b2[j];
            _outCache[j] = logit;
            destination[j] = logit;
        }
        metrics = new EventMetrics(events.Length, hidCount, synOps, neuronsUpdated, lastTimestamp);
    }

    public float TrainEventsCrossEntropy(
        ReadOnlySpan<GradedEvent> events,
        int targetClass,
        float learningRate = 0.003f,
        bool resetState = true,
        float traceDecayOverride = -1f)
    {
        if ((uint)targetClass >= (uint)_outDim) throw new ArgumentOutOfRangeException(nameof(targetClass));
        if (!float.IsFinite(learningRate) || learningRate < 0f) throw new ArgumentOutOfRangeException(nameof(learningRate));
        if (resetState) ResetState();

        Array.Clear(_trace1);
        Array.Clear(_trace2);
        Array.Clear(_touched1);
        Array.Clear(_lastEff1);

        int hidCount = 0;
        int k = _k;
        int maxHid = MaxHiddenEventsPerStep;
        float tEnd = events.Length > 0 ? events[^1].Timestamp : 0f;

        for (int e = 0; e < events.Length; e++)
        {
            var ev = events[e];
            int src = ev.Source;
            float t = ev.Timestamp;
            float x = ev.Amplitude * ev.Polarity;

            float dtToEnd = MathF.Max(tEnd - t, 0f);
            for (int c = 0; c < k; c++)
            {
                float r = traceDecayOverride > 0f ? traceDecayOverride : _lambdas[c];
                _expBuf[c] = MathF.Exp(-dtToEnd * r);
            }

            int rowW = src * _hidDim;
            for (int j = 0; j < _hidDim; j++)
            {
                if (t < _ref1[j]) continue;
                float dt = t - _lastT1[j];
                bool doDecay = dt > 0f;

                int sBase = j * k;
                float sum = _b1[j];
                if (k == 1)
                {
                    float sv = _s[j];
                    if (doDecay) sv *= MathF.Exp(-dt * _lambdas[0]);
                    sv += _w1[rowW + j] * x;
                    _s[j] = sv;
                    sum += sv;
                    _trace1[rowW + j] += x * _expBuf[0];
                }
                else
                {
                    int wBase = (rowW + j) * k;
                    for (int c = 0; c < k; c++)
                    {
                        float sv = _s[sBase + c];
                        if (doDecay) sv *= MathF.Exp(-dt * _lambdas[c]);
                        sv += _w1[wBase + c] * x;
                        _s[sBase + c] = sv;
                        sum += sv;
                        _trace1[wBase + c] += x * _expBuf[c];
                    }
                }
                if (doDecay) _lastT1[j] = t;
                _lastEff1[j] = sum;
                _touched1[j] = true;

                float th = _th1[j];
                if (sum >= th && (maxHid <= 0 || hidCount < maxHid))
                {
                    if (hidCount >= _hidBuf.Length) Array.Resize(ref _hidBuf, _hidBuf.Length * 2);
                    _hidBuf[hidCount++] = new GradedEvent(j, t, sum, 1);
                    if (k == 1)
                    {
                        _s[j] -= th;
                    }
                    else
                    {
                        float vOnly = sum - _b1[j];
                        float scale = MathF.Abs(vOnly) > 1e-6f ? MathF.Max(0f, 1.0f - th / MathF.Abs(vOnly)) : 0f;
                        for (int c = 0; c < k; c++) _s[sBase + c] *= scale;
                    }
                    _th1[j] = th + _adaptRate;
                    _ref1[j] = t + _refPeriod;
                }
            }
        }

        float r2 = traceDecayOverride > 0f ? traceDecayOverride : _outDecayRate;
        for (int e = 0; e < hidCount; e++)
        {
            var ev = _hidBuf[e];
            int src = ev.Source;
            float t = ev.Timestamp;
            float x = ev.Amplitude * ev.Polarity;
            float decEnd = MathF.Exp(-MathF.Max(tEnd - t, 0f) * r2);
            int row = src * _outDim;
            for (int j = 0; j < _outDim; j++)
            {
                float dt = t - _lastTOut[j];
                if (dt > 0f)
                {
                    _vOut[j] *= MathF.Exp(-dt * _outDecayRate);
                    _lastTOut[j] = t;
                }
                _vOut[j] += _w2[row + j] * x;
                _trace2[row + j] += x * decEnd;
            }
        }

        float maxL = float.NegativeInfinity;
        for (int j = 0; j < _outDim; j++)
        {
            float logit = _vOut[j] + _b2[j];
            _outCache[j] = logit;
            _probs[j] = logit;
            if (logit > maxL) maxL = logit;
        }
        float sumE = 0f;
        for (int j = 0; j < _outDim; j++)
        {
            float p = MathF.Exp(Math.Clamp(_probs[j] - maxL, -20f, 20f));
            _probs[j] = p;
            sumE += p;
        }
        float invS = 1.0f / MathF.Max(sumE, 1e-12f);
        float loss = 0f;
        for (int j = 0; j < _outDim; j++)
        {
            float p = _probs[j] * invS;
            if (j == targetClass) { loss = -MathF.Log(MathF.Max(p, 1e-12f)); _delta2[j] = p - 1f; }
            else _delta2[j] = p;
        }

        if (learningRate <= 0f) return loss;

        for (int i = 0; i < _hidDim; i++)
        {
            if (!_touched1[i]) { _delta1[i] = 0f; continue; }
            float s = 0f;
            int row = i * _outDim;
            for (int j = 0; j < _outDim; j++) s += _delta2[j] * _w2[row + j];
            float diff = MathF.Abs(_lastEff1[i] - _th1[i]);
            float surr = 1.0f / ((1.0f + diff) * (1.0f + diff));
            _delta1[i] = s * (0.25f + 0.75f * surr);
        }

        _adamStep++;
        float bc1 = 1f - MathF.Pow(0.9f, _adamStep);
        float bc2 = 1f - MathF.Pow(0.999f, _adamStep);

        for (int j = 0; j < _outDim; j++)
        {
            float g = Math.Clamp(_delta2[j], -1f, 1f);
            _mb2[j] = 0.9f * _mb2[j] + 0.1f * g;
            _vb2[j] = 0.999f * _vb2[j] + 0.001f * g * g;
            _b2[j] -= learningRate * (_mb2[j] / bc1) / (MathF.Sqrt(_vb2[j] / bc2) + 1e-8f);
        }
        for (int i = 0; i < _hidDim; i++)
        {
            int row = i * _outDim;
            for (int j = 0; j < _outDim; j++)
            {
                int idx = row + j;
                float tr = _trace2[idx];
                if (tr == 0f) continue;
                float g = Math.Clamp(_delta2[j] * tr, -1f, 1f);
                _m2[idx] = 0.9f * _m2[idx] + 0.1f * g;
                _v2[idx] = 0.999f * _v2[idx] + 0.001f * g * g;
                _w2[idx] -= learningRate * (_m2[idx] / bc1) / (MathF.Sqrt(_v2[idx] / bc2) + 1e-8f);
            }
        }

        for (int j = 0; j < _hidDim; j++)
        {
            if (!_touched1[j]) continue;
            float g = Math.Clamp(_delta1[j], -1f, 1f);
            _mb1[j] = 0.9f * _mb1[j] + 0.1f * g;
            _vb1[j] = 0.999f * _vb1[j] + 0.001f * g * g;
            _b1[j] -= learningRate * (_mb1[j] / bc1) / (MathF.Sqrt(_vb1[j] / bc2) + 1e-8f);
        }
        for (int i = 0; i < _inDim; i++)
        {
            for (int j = 0; j < _hidDim; j++)
            {
                if (!_touched1[j]) continue;
                int wBase = (i * _hidDim + j) * k;
                for (int c = 0; c < k; c++)
                {
                    int idx = wBase + c;
                    float tr = _trace1[idx];
                    if (tr == 0f) continue;
                    float g = Math.Clamp(_delta1[j] * tr, -1f, 1f);
                    _m1[idx] = 0.9f * _m1[idx] + 0.1f * g;
                    _v1[idx] = 0.999f * _v1[idx] + 0.001f * g * g;
                    _w1[idx] -= learningRate * (_m1[idx] / bc1) / (MathF.Sqrt(_v1[idx] / bc2) + 1e-8f);
                }
            }
        }
        return loss;
    }

    public FrozenTemporalModel Freeze()
        => new(_inDim, _hidDim, _outDim, _lambdas, _w1, _b1, _w2, _b2, _outDecayRate, _baseTheta, _adaptRate, _refPeriod, MaxHiddenEventsPerStep);
}
