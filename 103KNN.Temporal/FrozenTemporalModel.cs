using System;
using System.IO;
using _103KNN.Neuromorphic.Core;

namespace _103KNN.Temporal;

/// <summary>
/// Estado mutable aislado por stream para inferencia concurrente y sin asignaciones sobre un <see cref="FrozenTemporalModel"/>.
/// </summary>
public sealed class TemporalStreamState
{
    internal readonly float[] Compartments; // [hidDim * K]
    internal readonly float[] Thresholds;   // [hidDim]
    internal readonly float[] Refractory;   // [hidDim]
    internal readonly float[] LastT1;       // [hidDim]
    internal readonly float[] VOut;         // [outDim]
    internal readonly float[] LastTOut;     // [outDim]
    internal readonly float[] OutCache;     // [outDim]
    internal readonly float[] ExpBuf;       // [K]
    internal GradedEvent[] HidBuf;
    internal bool HasAnyEvent1;
    internal float GlobalLastT1;
    private readonly float _baseTheta;

    public int HiddenDim => Thresholds.Length;
    public int CompartmentCount => ExpBuf.Length;
    public int StateFloatCount => Compartments.Length + Thresholds.Length + Refractory.Length + LastT1.Length + VOut.Length + LastTOut.Length + OutCache.Length;

    internal TemporalStreamState(int hidDim, int outDim, int k, float baseTheta, int hidBufCap)
    {
        _baseTheta = baseTheta;
        Compartments = new float[hidDim * k];
        Thresholds = new float[hidDim];
        Refractory = new float[hidDim];
        LastT1 = new float[hidDim];
        VOut = new float[outDim];
        LastTOut = new float[outDim];
        OutCache = new float[outDim];
        ExpBuf = new float[k];
        HidBuf = new GradedEvent[hidBufCap];
        Array.Fill(Thresholds, baseTheta);
        Array.Fill(Refractory, -1f);
    }

    public void Reset()
    {
        Array.Clear(Compartments);
        Array.Fill(Thresholds, _baseTheta);
        Array.Fill(Refractory, -1f);
        Array.Clear(LastT1);
        HasAnyEvent1 = false;
        GlobalLastT1 = 0f;
        Array.Clear(VOut);
        Array.Clear(LastTOut);
        Array.Clear(OutCache);
    }
}

/// <summary>
/// Modelo temporal inmutable compilado mediante <see cref="TemporalMultiTauNetwork.Freeze"/>.
/// Seguro para compartir entre múltiples hilos si cada stream usa su propio <see cref="TemporalStreamState"/>.
/// </summary>
public sealed class FrozenTemporalModel
{
    private const uint Magic = 0x54333031; // "103T"
    private const byte FormatVersion = 1;

    private readonly int _inDim;
    private readonly int _hidDim;
    private readonly int _outDim;
    private readonly int _k;
    private readonly float[] _lambdas;
    private readonly float[] _w1;
    private readonly float[] _b1;
    private readonly float[] _w2;
    private readonly float[] _b2;
    private readonly float _outDecayRate;
    private readonly float _baseTheta;
    private readonly float _adaptRate;
    private readonly float _refPeriod;
    private readonly int _maxHiddenEvents;
    private readonly float _thresholdDecayRate;

    public int InputDim => _inDim;
    public int HiddenDim => _hidDim;
    public int OutputDim => _outDim;
    public int CompartmentCount => _k;
    public int ParameterCount => _w1.Length + _b1.Length + _w2.Length + _b2.Length;
    public int HiddenStateFloats => _hidDim * _k;
    public float ThresholdDecayRate => _thresholdDecayRate;
    public ReadOnlySpan<float> Lambdas => _lambdas;

    internal void CopyWeightsTo(Span<float> w1, Span<float> b1, Span<float> w2, Span<float> b2)
    {
        _w1.CopyTo(w1);
        _b1.CopyTo(b1);
        _w2.CopyTo(w2);
        _b2.CopyTo(b2);
    }

    internal FrozenTemporalModel(
        int inDim, int hidDim, int outDim,
        float[] lambdas, float[] w1, float[] b1, float[] w2, float[] b2,
        float outDecayRate, float baseTheta, float adaptRate, float refPeriod, int maxHiddenEvents,
        float thresholdDecayRate = 0f)
    {
        _inDim = inDim;
        _hidDim = hidDim;
        _outDim = outDim;
        _k = lambdas.Length;
        _lambdas = (float[])lambdas.Clone();
        _w1 = (float[])w1.Clone();
        _b1 = (float[])b1.Clone();
        _w2 = (float[])w2.Clone();
        _b2 = (float[])b2.Clone();
        _outDecayRate = outDecayRate;
        _baseTheta = baseTheta;
        _adaptRate = adaptRate;
        _refPeriod = refPeriod;
        _maxHiddenEvents = maxHiddenEvents;
        _thresholdDecayRate = thresholdDecayRate;
    }

    public TemporalStreamState CreateState()
        => new(_hidDim, _outDim, _k, _baseTheta, Math.Max(64, _maxHiddenEvents > 0 ? _maxHiddenEvents : 256));

    public void PredictEvents(TemporalStreamState state, ReadOnlySpan<GradedEvent> events, Span<float> destination, out EventMetrics metrics)
    {
        if (events.IsEmpty)
        {
            state.OutCache.AsSpan().CopyTo(destination);
            metrics = new EventMetrics(0, 0, 0, 0, 0f);
            return;
        }

        int hidCount = 0;
        long synOps = 0;
        long neuronsUpdated = 0;
        float lastTimestamp = events[^1].Timestamp;
        int k = _k;
        float[] s = state.Compartments;
        float[] th1 = state.Thresholds;
        float[] ref1 = state.Refractory;
        float[] lastT1 = state.LastT1;
        float[] expBuf = state.ExpBuf;
        GradedEvent[] hidBuf = state.HidBuf;

        for (int e = 0; e < events.Length; e++)
        {
            var ev = events[e];
            int src = ev.Source;
            if ((uint)src >= (uint)_inDim)
                throw new ArgumentOutOfRangeException(nameof(events), $"Event source {src} is outside [0, {_inDim - 1}].");
            float t = ev.Timestamp;
            float x = ev.Amplitude * ev.Polarity;

            float gdt = state.HasAnyEvent1 ? (t - state.GlobalLastT1) : t;
            bool sharedDecay = gdt > 0f;
            if (sharedDecay)
                for (int c = 0; c < k; c++) expBuf[c] = MathF.Exp(-gdt * _lambdas[c]);
            if (!state.HasAnyEvent1 || gdt > 0f) { state.GlobalLastT1 = t; state.HasAnyEvent1 = true; }

            int rowW = src * _hidDim;
            for (int j = 0; j < _hidDim; j++)
            {
                if (t < ref1[j]) continue;
                float dt = t - lastT1[j];
                bool exactShared = (dt == gdt) && sharedDecay;
                bool doDecay = dt > 0f;

                int sBase = j * k;
                float sum = _b1[j];
                if (k == 1)
                {
                    float sv = s[j];
                    if (doDecay) sv *= exactShared ? expBuf[0] : MathF.Exp(-dt * _lambdas[0]);
                    sv += _w1[rowW + j] * x;
                    s[j] = sv;
                    sum += sv;
                }
                else
                {
                    int wBase = (rowW + j) * k;
                    for (int c = 0; c < k; c++)
                    {
                        float sv = s[sBase + c];
                        if (doDecay) sv *= exactShared ? expBuf[c] : MathF.Exp(-dt * _lambdas[c]);
                        sv += _w1[wBase + c] * x;
                        s[sBase + c] = sv;
                        sum += sv;
                    }
                }
                if (doDecay)
                {
                    lastT1[j] = t;
                    if (_thresholdDecayRate > 0f && th1[j] > _baseTheta)
                        th1[j] = _baseTheta + (th1[j] - _baseTheta) * MathF.Exp(-dt * _thresholdDecayRate);
                }
                synOps++;
                neuronsUpdated++;

                float th = th1[j];
                if (sum >= th && (_maxHiddenEvents <= 0 || hidCount < _maxHiddenEvents))
                {
                    if (hidCount >= hidBuf.Length)
                    {
                        Array.Resize(ref state.HidBuf, hidBuf.Length * 2);
                        hidBuf = state.HidBuf;
                    }
                    hidBuf[hidCount++] = new GradedEvent(j, t, sum, 1);
                    if (k == 1)
                    {
                        s[j] -= th;
                    }
                    else
                    {
                        float vOnly = sum - _b1[j];
                        float scale = MathF.Abs(vOnly) > 1e-6f ? MathF.Max(0f, 1.0f - th / MathF.Abs(vOnly)) : 0f;
                        for (int c = 0; c < k; c++) s[sBase + c] *= scale;
                    }
                    th1[j] = th + _adaptRate;
                    ref1[j] = t + _refPeriod;
                }
            }
        }

        float[] vOut = state.VOut;
        float[] lastTOut = state.LastTOut;
        for (int e = 0; e < hidCount; e++)
        {
            var ev = hidBuf[e];
            int src = ev.Source;
            float t = ev.Timestamp;
            float x = ev.Amplitude * ev.Polarity;
            int row = src * _outDim;
            for (int j = 0; j < _outDim; j++)
            {
                float dt = t - lastTOut[j];
                if (dt > 0f)
                {
                    vOut[j] *= MathF.Exp(-dt * _outDecayRate);
                    lastTOut[j] = t;
                }
                vOut[j] += _w2[row + j] * x;
                synOps++;
                neuronsUpdated++;
            }
        }

        for (int j = 0; j < _outDim; j++)
        {
            float logit = vOut[j] + _b2[j];
            state.OutCache[j] = logit;
            destination[j] = logit;
        }
        metrics = new EventMetrics(events.Length, hidCount, synOps, neuronsUpdated, lastTimestamp);
    }

    public void SaveBinary(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string? dir = Path.GetDirectoryName(Path.GetFullPath(filePath));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        string tmp = filePath + $".{Guid.NewGuid():N}.tmp";
        try
        {
            using (var fs = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None))
            using (var bw = new BinaryWriter(fs))
            {
                bw.Write(Magic);
                bw.Write(FormatVersion);
                bw.Write(_inDim);
                bw.Write(_hidDim);
                bw.Write(_outDim);
                bw.Write(_k);
                bw.Write(_outDecayRate);
                bw.Write(_baseTheta);
                bw.Write(_adaptRate);
                bw.Write(_refPeriod);
                bw.Write(_maxHiddenEvents);
                for (int i = 0; i < _k; i++) bw.Write(_lambdas[i]);
                for (int i = 0; i < _w1.Length; i++) bw.Write(_w1[i]);
                for (int i = 0; i < _b1.Length; i++) bw.Write(_b1[i]);
                for (int i = 0; i < _w2.Length; i++) bw.Write(_w2[i]);
                for (int i = 0; i < _b2.Length; i++) bw.Write(_b2[i]);
                if (_thresholdDecayRate > 0f) bw.Write(_thresholdDecayRate);
            }
            File.Move(tmp, filePath, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
            throw;
        }
    }

    public static FrozenTemporalModel LoadBinary(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var br = new BinaryReader(fs);
        if (br.ReadUInt32() != Magic) throw new InvalidDataException("Encabezado inválido (no es un modelo 103T).");
        byte ver = br.ReadByte();
        if (ver != FormatVersion) throw new InvalidDataException($"Versión 103T no soportada: {ver}.");

        int inDim = br.ReadInt32();
        int hidDim = br.ReadInt32();
        int outDim = br.ReadInt32();
        int k = br.ReadInt32();
        float outDecay = br.ReadSingle();
        float baseTheta = br.ReadSingle();
        float adaptRate = br.ReadSingle();
        float refPeriod = br.ReadSingle();
        int maxHidden = br.ReadInt32();

        if (inDim <= 0 || hidDim <= 0 || outDim <= 0 || k <= 0)
            throw new InvalidDataException("Dimensiones inválidas en modelo 103T.");

        var lambdas = new float[k];
        for (int i = 0; i < k; i++) lambdas[i] = br.ReadSingle();
        var w1 = new float[inDim * hidDim * k];
        for (int i = 0; i < w1.Length; i++) w1[i] = br.ReadSingle();
        var b1 = new float[hidDim];
        for (int i = 0; i < b1.Length; i++) b1[i] = br.ReadSingle();
        var w2 = new float[hidDim * outDim];
        for (int i = 0; i < w2.Length; i++) w2[i] = br.ReadSingle();
        var b2 = new float[outDim];
        for (int i = 0; i < b2.Length; i++) b2[i] = br.ReadSingle();
        float thDecay = (fs.Position + sizeof(float) <= fs.Length) ? br.ReadSingle() : 0f;

        return new FrozenTemporalModel(inDim, hidDim, outDim, lambdas, w1, b1, w2, b2, outDecay, baseTheta, adaptRate, refPeriod, maxHidden, thDecay);
    }
}
