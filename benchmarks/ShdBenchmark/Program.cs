using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using PureHDF;
using _103KNN.Neuromorphic.Core;

internal static class Program
{
    private static readonly int[] Seeds = { 11, 29, 47, 83, 131 };
    private static readonly float[] TauK3 = { 0.03f, 0.15f, 0.75f };
    private const int InputDim = 700;
    private const int HiddenDim = 188;
    private const int NumClasses = 20;
    private const int MaxHiddenCap = 512;
    private const int FixedEpoch = 12;
    private const int BatchSize = 32;
    private const float Lr = 1e-3f;
    private const float LamBase = 0.5f; // tau = 2.0 s

    private sealed record ShdSample(GradedEvent[] Events, int Label, float TEnd);

    private static void Main()
    {
        string repoRoot = FindRepoRoot();
        string dataDir = Path.Combine(repoRoot, "datasets", "standard", "temporal");
        string trainH5 = Path.Combine(dataDir, "shd_train.h5");
        string testGz = Path.Combine(dataDir, "shd_test.h5.gz");
        string testH5 = Path.Combine(dataDir, "shd_test.h5");

        if (!File.Exists(testH5))
        {
            Console.WriteLine($"Decompressing {testGz} ...");
            using var inFs = File.OpenRead(testGz);
            using var gz = new GZipStream(inFs, CompressionMode.Decompress);
            using var outFs = File.Create(testH5);
            gz.CopyTo(outFs);
        }

        Console.WriteLine("=== OFFICIAL SHD TEST — ONE-SHOT FROZEN EVALUATION ===");
        Console.WriteLine("DISCLOSURE: shd_test was previously seen in the failed 2b run; this is a single frozen evaluation with NO tuning afterwards.");
        Console.WriteLine("Frozen config: 103KNN Base CE+Adam H=188 (135,568 params, tau=2.0s, mb=32, lr=1e-3, fixed epoch 12) vs Rival MLP (2100->64->20, 135,764 params, 12 ep).");
        Console.WriteLine();

        var allTrainRaw = LoadShdH5(trainH5);
        var testRaw = LoadShdH5(testH5);
        var allTrain = allTrainRaw.Select(s => BinFullUtterance(s.Events, s.Label, 0.10f)).ToArray();
        var officialTest = testRaw.Select(s => BinFullUtterance(s.Events, s.Label, 0.10f)).ToArray();

        // Exact same 80/20 Train/Val split as our 5-seed Val confirmation
        var rngSplit = new Random(2026);
        var idx = Enumerable.Range(0, allTrain.Length).ToArray();
        for (int i = idx.Length - 1; i > 0; i--) { int j = rngSplit.Next(i + 1); (idx[i], idx[j]) = (idx[j], idx[i]); }
        int valCount = allTrain.Length / 5;
        var val = idx.Take(valCount).Select(i => allTrain[i]).ToArray();
        var train = idx.Skip(valCount).Select(i => allTrain[i]).ToArray();

        Console.WriteLine($"Splits: Train={train.Length} | Val={val.Length} (same speakers) | Official Test={officialTest.Length} (new speakers, bin=100ms, avg={officialTest.Average(s => s.Events.Length):F1} ev/s)");
        Console.WriteLine();

        // 1. Rival MLP (2100 -> 64 -> 20, 135,764 params, 12 epochs, 5 seeds)
        Console.WriteLine("--- 1. Rival MLP (2100->64->20, 3-tau weighted counts, 135,764 params, 12 ep) ---");
        var rvVal = new double[Seeds.Length];
        var rvTest = new double[Seeds.Length];
        var trX = train.Select(BuildKernelFeatures).ToArray();
        var vaX = val.Select(BuildKernelFeatures).ToArray();
        var teX = officialTest.Select(BuildKernelFeatures).ToArray();

        for (int sIdx = 0; sIdx < Seeds.Length; sIdx++)
        {
            int seed = Seeds[sIdx];
            var (vaAcc, teAcc) = RunRivalMlpSeed(seed, trX, train, vaX, val, teX, officialTest, epochs: 12);
            rvVal[sIdx] = vaAcc;
            rvTest[sIdx] = teAcc;
            Console.WriteLine($"  Seed {seed,3}: Val={vaAcc:F2}% | Official Test={teAcc:F2}% (Δ={teAcc - vaAcc:+0.00;-0.00})");
        }
        Console.WriteLine($"  MEAN Rival MLP: Val={rvVal.Average():F2}±{Std(rvVal):F2}% | Official Test={rvTest.Average():F2}±{Std(rvTest):F2}%");
        Console.WriteLine();

        // 2. 103KNN Base CE+Adam H=188 (135,568 params, tau=2.0s, mb=32, lr=1e-3, fixed ep 12, 5 seeds)
        Console.WriteLine("--- 2. 103KNN Base CE+Adam H=188 (135,568 params, tau=2.0s, mb=32, lr=1e-3, fixed ep 12) ---");
        var knnVal = new double[Seeds.Length];
        var knnTest = new double[Seeds.Length];
        var knnShuf = new double[Seeds.Length];
        var knnP50 = new double[Seeds.Length];
        var knnSil = new double[Seeds.Length];

        for (int sIdx = 0; sIdx < Seeds.Length; sIdx++)
        {
            int seed = Seeds[sIdx];
            var sw = Stopwatch.StartNew();
            var net = new BaseH188(InputDim, HiddenDim, NumClasses, LamBase, 0.5f, 0.50f, 0.10f, 0.02f, MaxHiddenCap, seed);
            var order = Enumerable.Range(0, train.Length).ToArray();
            var rngOrder = new Random(seed * 31);

            for (int ep = 1; ep <= FixedEpoch; ep++)
            {
                for (int i = order.Length - 1; i > 0; i--) { int j = rngOrder.Next(i + 1); (order[i], order[j]) = (order[j], order[i]); }
                int inBatch = 0; net.ZeroGrads();
                for (int i = 0; i < order.Length; i++)
                {
                    net.AccumulateSample(train[order[i]].Events, train[order[i]].Label);
                    inBatch++;
                    if (inBatch == BatchSize || i == order.Length - 1) { net.ApplyAdamStep(Lr, inBatch); net.ZeroGrads(); inBatch = 0; }
                }
            }

            var (vaAcc, vaHid) = net.Eval(val, false, new Random(55));
            var (teAcc, teHid) = net.Eval(officialTest, false, new Random(55));
            var (shAcc, _) = net.Eval(officialTest, true, new Random(55));
            var (p50, sil) = net.MeasureLatency(officialTest);
            sw.Stop();

            knnVal[sIdx] = vaAcc; knnTest[sIdx] = teAcc; knnShuf[sIdx] = shAcc; knnP50[sIdx] = p50; knnSil[sIdx] = sil;
            Console.WriteLine($"  Seed {seed,3}: Val={vaAcc:F2}% | Official Test={teAcc:F2}% (Shuf={shAcc:F2}%) | Hid={teHid:F1} | p50={p50:F1} µs | Sil={sil:F4} µs | {sw.Elapsed.TotalSeconds:F1}s");
        }

        Console.WriteLine();
        Console.WriteLine("=== FINAL PAIRED TABLE: VAL (same speakers) vs OFFICIAL TEST (new speakers) ===");
        Console.WriteLine("| Seed | Rival Val % | 103KNN Val % | Δ Val | Rival Test % | 103KNN Test % | Δ Test | Test Shuf % | p50 (µs) | Sil (µs) |");
        Console.WriteLine("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        int wVal = 0, wTest = 0;
        var dVal = new double[Seeds.Length]; var dTest = new double[Seeds.Length];
        for (int i = 0; i < Seeds.Length; i++)
        {
            dVal[i] = knnVal[i] - rvVal[i];
            dTest[i] = knnTest[i] - rvTest[i];
            if (dVal[i] > 0) wVal++;
            if (dTest[i] > 0) wTest++;
            Console.WriteLine($"| {Seeds[i],3} | {rvVal[i],6:F2} | {knnVal[i],6:F2} | {dVal[i]:+0.00;-0.00} | {rvTest[i],6:F2} | {knnTest[i],6:F2} | {dTest[i]:+0.00;-0.00} | {knnShuf[i],5:F2} | {knnP50[i],7:F1} | {knnSil[i]:F4} |");
        }
        Console.WriteLine();
        Console.WriteLine($"VAL  (5 seeds): Rival={rvVal.Average():F2}±{Std(rvVal):F2}% | 103KNN={knnVal.Average():F2}±{Std(knnVal):F2}% | Δ={dVal.Average():+0.00;-0.00}±{Std(dVal):F2} pp | Wins: {wVal}/5");
        Console.WriteLine($"TEST (5 seeds): Rival={rvTest.Average():F2}±{Std(rvTest):F2}% | 103KNN={knnTest.Average():F2}±{Std(knnTest):F2}% | Δ={dTest.Average():+0.00;-0.00}±{Std(dTest):F2} pp | Wins: {wTest}/5");
        Console.WriteLine($"TEST Shuffle avg: {knnShuf.Average():F2}% | p50 avg: {knnP50.Average():F1} µs | Silence avg: {knnSil.Average():F4} µs");
    }

    private static (double ValAcc, double TestAcc) RunRivalMlpSeed(int seed, float[][] trX, ShdSample[] train, float[][] vaX, ShdSample[] val, float[][] teX, ShdSample[] test, int epochs)
    {
        const int featDim = InputDim * 3; const int hid = 64;
        var rng = new Random(seed);
        float s1 = MathF.Sqrt(2f / featDim), s2 = MathF.Sqrt(2f / hid);
        var w1 = new float[featDim * hid]; for (int i = 0; i < w1.Length; i++) w1[i] = (float)((rng.NextDouble() * 2 - 1) * s1);
        var b1 = new float[hid];
        var w2 = new float[hid * NumClasses]; for (int i = 0; i < w2.Length; i++) w2[i] = (float)((rng.NextDouble() * 2 - 1) * s2);
        var b2 = new float[NumClasses];
        var m1 = new float[w1.Length]; var v1 = new float[w1.Length]; var mb1 = new float[hid]; var vb1 = new float[hid];
        var m2 = new float[w2.Length]; var v2 = new float[w2.Length]; var mb2 = new float[NumClasses]; var vb2 = new float[NumClasses];
        var hAct = new float[hid]; var logits = new float[NumClasses]; var d1 = new float[hid];
        int step = 0; const float lr = 0.001f;

        for (int ep = 0; ep < epochs; ep++)
        {
            for (int i = 0; i < trX.Length; i++)
            {
                var x = trX[i];
                for (int j = 0; j < hid; j++) hAct[j] = b1[j];
                for (int f = 0; f < featDim; f++) { float xf = x[f]; if (xf == 0f) continue; int row = f * hid; for (int j = 0; j < hid; j++) hAct[j] += w1[row + j] * xf; }
                for (int j = 0; j < hid; j++) if (hAct[j] < 0f) hAct[j] = 0f;
                float maxL = float.NegativeInfinity;
                for (int c = 0; c < NumClasses; c++) { float s = b2[c]; for (int j = 0; j < hid; j++) s += w2[j * NumClasses + c] * hAct[j]; logits[c] = s; if (s > maxL) maxL = s; }
                float sumE = 0f; for (int c = 0; c < NumClasses; c++) { logits[c] = MathF.Exp(Math.Clamp(logits[c] - maxL, -20f, 20f)); sumE += logits[c]; }
                float invS = 1f / sumE; for (int c = 0; c < NumClasses; c++) logits[c] = logits[c] * invS - (c == train[i].Label ? 1f : 0f);
                for (int j = 0; j < hid; j++) { if (hAct[j] <= 0f) { d1[j] = 0f; continue; } float s = 0f; int row = j * NumClasses; for (int c = 0; c < NumClasses; c++) s += logits[c] * w2[row + c]; d1[j] = s; }
                step++; float bc1 = 1f - MathF.Pow(0.9f, step); float bc2 = 1f - MathF.Pow(0.999f, step);
                for (int c = 0; c < NumClasses; c++) { float g = logits[c]; mb2[c] = 0.9f * mb2[c] + 0.1f * g; vb2[c] = 0.999f * vb2[c] + 0.001f * g * g; b2[c] -= lr * (mb2[c] / bc1) / (MathF.Sqrt(vb2[c] / bc2) + 1e-8f); }
                for (int j = 0; j < hid; j++) { float hj = hAct[j]; if (hj == 0f) continue; int row = j * NumClasses; for (int c = 0; c < NumClasses; c++) { int k = row + c; float g = logits[c] * hj; m2[k] = 0.9f * m2[k] + 0.1f * g; v2[k] = 0.999f * v2[k] + 0.001f * g * g; w2[k] -= lr * (m2[k] / bc1) / (MathF.Sqrt(v2[k] / bc2) + 1e-8f); } }
                for (int j = 0; j < hid; j++) { float g = d1[j]; if (g == 0f) continue; mb1[j] = 0.9f * mb1[j] + 0.1f * g; vb1[j] = 0.999f * vb1[j] + 0.001f * g * g; b1[j] -= lr * (mb1[j] / bc1) / (MathF.Sqrt(vb1[j] / bc2) + 1e-8f); }
                for (int f = 0; f < featDim; f++) { float xf = x[f]; if (xf == 0f) continue; int row = f * hid; for (int j = 0; j < hid; j++) { float g = d1[j] * xf; if (g == 0f) continue; int k = row + j; m1[k] = 0.9f * m1[k] + 0.1f * g; v1[k] = 0.999f * v1[k] + 0.001f * g * g; w1[k] -= lr * (m1[k] / bc1) / (MathF.Sqrt(v1[k] / bc2) + 1e-8f); } }
            }
        }
        double EvalSet(float[][] X, ShdSample[] Y)
        {
            int ok = 0;
            for (int i = 0; i < X.Length; i++)
            {
                var x = X[i]; for (int j = 0; j < hid; j++) hAct[j] = b1[j];
                for (int f = 0; f < featDim; f++) { float xf = x[f]; if (xf == 0f) continue; int row = f * hid; for (int j = 0; j < hid; j++) hAct[j] += w1[row + j] * xf; }
                for (int j = 0; j < hid; j++) if (hAct[j] < 0f) hAct[j] = 0f;
                int best = 0; float bestS = float.NegativeInfinity;
                for (int c = 0; c < NumClasses; c++) { float s = b2[c]; for (int j = 0; j < hid; j++) s += w2[j * NumClasses + c] * hAct[j]; if (s > bestS) { bestS = s; best = c; } }
                if (best == Y[i].Label) ok++;
            }
            return 100.0 * ok / Y.Length;
        }
        return (EvalSet(vaX, val), EvalSet(teX, test));
    }

    private sealed class BaseH188
    {
        private readonly int _in, _hid, _out, _maxHid;
        private readonly float _lam, _outDecay, _baseTh, _adapt, _refP;
        private readonly float[] _w1, _b1, _w2, _b2, _gw1, _gb1, _gw2, _gb2, _m1, _v1, _mb1, _vb1, _m2, _v2, _mb2, _vb2;
        private readonly float[] _s, _th1, _ref1, _lastT1, _vOut, _lastTOut, _trace1, _trace2, _lastEff1, _d1, _d2, _probs;
        private readonly bool[] _touched1;
        private readonly GradedEvent[] _hidBuf;
        private int _adamStep;

        public BaseH188(int inDim, int hidDim, int outDim, float lam, float outDecay, float baseTh, float adapt, float refP, int maxHid, int seed)
        {
            _in = inDim; _hid = hidDim; _out = outDim; _lam = lam; _outDecay = outDecay; _baseTh = baseTh; _adapt = adapt; _refP = refP; _maxHid = maxHid;
            var rng = new Random(seed);
            float s1 = MathF.Sqrt(2f / inDim), s2 = MathF.Sqrt(2f / hidDim);
            _w1 = new float[inDim * hidDim]; for (int i = 0; i < _w1.Length; i++) _w1[i] = (float)((rng.NextDouble() * 2 - 1) * s1);
            _b1 = new float[hidDim];
            _w2 = new float[hidDim * outDim]; for (int i = 0; i < _w2.Length; i++) _w2[i] = (float)((rng.NextDouble() * 2 - 1) * s2);
            _b2 = new float[outDim];
            _gw1 = new float[_w1.Length]; _gb1 = new float[hidDim]; _gw2 = new float[_w2.Length]; _gb2 = new float[outDim];
            _m1 = new float[_w1.Length]; _v1 = new float[_w1.Length]; _mb1 = new float[hidDim]; _vb1 = new float[hidDim];
            _m2 = new float[_w2.Length]; _v2 = new float[_w2.Length]; _mb2 = new float[outDim]; _vb2 = new float[outDim];
            _s = new float[hidDim]; _th1 = new float[hidDim]; _ref1 = new float[hidDim]; _lastT1 = new float[hidDim];
            _vOut = new float[outDim]; _lastTOut = new float[outDim];
            _trace1 = new float[_w1.Length]; _trace2 = new float[_w2.Length];
            _lastEff1 = new float[hidDim]; _touched1 = new bool[hidDim]; _d1 = new float[hidDim]; _d2 = new float[outDim]; _probs = new float[outDim];
            _hidBuf = new GradedEvent[Math.Max(64, maxHid)];
        }
        public void ZeroGrads() { Array.Clear(_gw1); Array.Clear(_gb1); Array.Clear(_gw2); Array.Clear(_gb2); }
        private void ResetState() { Array.Clear(_s); Array.Fill(_th1, _baseTh); Array.Fill(_ref1, -1f); Array.Clear(_lastT1); Array.Clear(_vOut); Array.Clear(_lastTOut); }

        public void AccumulateSample(GradedEvent[] events, int targetClass)
        {
            ResetState(); Array.Clear(_trace1); Array.Clear(_trace2); Array.Clear(_touched1); Array.Clear(_lastEff1);
            int hidCount = 0; float tEnd = events.Length > 0 ? events[^1].Timestamp : 0f;
            for (int e = 0; e < events.Length; e++)
            {
                var ev = events[e]; float t = ev.Timestamp; float x = ev.Amplitude * ev.Polarity; float trInc = x * MathF.Exp(-MathF.Max(tEnd - t, 0f) * _lam); int row = ev.Source * _hid;
                for (int j = 0; j < _hid; j++)
                {
                    if (t < _ref1[j]) continue; float dt = t - _lastT1[j]; float sv = _s[j]; if (dt > 0f) { sv *= MathF.Exp(-dt * _lam); _lastT1[j] = t; }
                    int idx = row + j; sv += _w1[idx] * x; _s[j] = sv; _trace1[idx] += trInc; float sum = sv + _b1[j]; _lastEff1[j] = sum; _touched1[j] = true;
                    float th = _th1[j]; if (sum >= th && hidCount < _maxHid) { _hidBuf[hidCount++] = new GradedEvent(j, t, sum, 1); _s[j] = sv - th; _th1[j] = th + _adapt; _ref1[j] = t + _refP; }
                }
            }
            for (int e = 0; e < hidCount; e++)
            {
                var ev = _hidBuf[e]; float t = ev.Timestamp; float x = ev.Amplitude * ev.Polarity; float trInc = x * MathF.Exp(-MathF.Max(tEnd - t, 0f) * _outDecay); int row = ev.Source * _out;
                for (int j = 0; j < _out; j++) { float dt = t - _lastTOut[j]; if (dt > 0f) { _vOut[j] *= MathF.Exp(-dt * _outDecay); _lastTOut[j] = t; } int idx = row + j; _vOut[j] += _w2[idx] * x; _trace2[idx] += trInc; }
            }
            float maxL = float.NegativeInfinity; for (int j = 0; j < _out; j++) { float l = _vOut[j] + _b2[j]; _probs[j] = l; if (l > maxL) maxL = l; }
            float sumE = 0f; for (int j = 0; j < _out; j++) { float p = MathF.Exp(Math.Clamp(_probs[j] - maxL, -20f, 20f)); _probs[j] = p; sumE += p; }
            float invS = 1f / MathF.Max(sumE, 1e-12f); for (int j = 0; j < _out; j++) _d2[j] = _probs[j] * invS - (j == targetClass ? 1f : 0f);
            for (int i = 0; i < _hid; i++) { if (!_touched1[i]) { _d1[i] = 0f; continue; } float s = 0f; int row = i * _out; for (int j = 0; j < _out; j++) s += _d2[j] * _w2[row + j]; float diff = MathF.Abs(_lastEff1[i] - _th1[i]); _d1[i] = s * (0.25f + 0.75f / ((1f + diff) * (1f + diff))); }
            for (int j = 0; j < _out; j++) _gb2[j] += _d2[j];
            for (int i = 0; i < _hid; i++) { int row = i * _out; for (int j = 0; j < _out; j++) { int idx = row + j; float tr = _trace2[idx]; if (tr != 0f) _gw2[idx] += Math.Clamp(_d2[j] * tr, -5f, 5f); } }
            for (int j = 0; j < _hid; j++) if (_touched1[j]) _gb1[j] += _d1[j];
            for (int i = 0; i < _in; i++) { int row = i * _hid; for (int j = 0; j < _hid; j++) { if (!_touched1[j]) continue; int idx = row + j; float tr = _trace1[idx]; if (tr != 0f) _gw1[idx] += Math.Clamp(_d1[j] * tr, -5f, 5f); } }
        }
        public void ApplyAdamStep(float lr, int batchCount)
        {
            _adamStep++; float invB = 1f / MathF.Max(batchCount, 1); float bc1 = 1f - MathF.Pow(0.9f, _adamStep); float bc2 = 1f - MathF.Pow(0.999f, _adamStep);
            void Upd(float[] w, float[] gA, float[] m, float[] v) { for (int i = 0; i < w.Length; i++) { float g = gA[i] * invB; m[i] = 0.9f * m[i] + 0.1f * g; v[i] = 0.999f * v[i] + 0.001f * g * g; w[i] -= lr * (m[i] / bc1) / (MathF.Sqrt(v[i] / bc2) + 1e-8f); } }
            Upd(_w1, _gw1, _m1, _v1); Upd(_b1, _gb1, _mb1, _vb1); Upd(_w2, _gw2, _m2, _v2); Upd(_b2, _gb2, _mb2, _vb2);
        }
        private int PredictOne(GradedEvent[] events)
        {
            ResetState(); int hidCount = 0;
            for (int e = 0; e < events.Length; e++)
            {
                var ev = events[e]; float t = ev.Timestamp; float x = ev.Amplitude * ev.Polarity; int row = ev.Source * _hid;
                for (int j = 0; j < _hid; j++) { if (t < _ref1[j]) continue; float dt = t - _lastT1[j]; float sv = _s[j]; if (dt > 0f) { sv *= MathF.Exp(-dt * _lam); _lastT1[j] = t; } sv += _w1[row + j] * x; _s[j] = sv; float sum = sv + _b1[j]; float th = _th1[j]; if (sum >= th && hidCount < _maxHid) { _hidBuf[hidCount++] = new GradedEvent(j, t, sum, 1); _s[j] = sv - th; _th1[j] = th + _adapt; _ref1[j] = t + _refP; } }
            }
            for (int e = 0; e < hidCount; e++) { var ev = _hidBuf[e]; float t = ev.Timestamp; float x = ev.Amplitude * ev.Polarity; int row = ev.Source * _out; for (int j = 0; j < _out; j++) { float dt = t - _lastTOut[j]; if (dt > 0f) { _vOut[j] *= MathF.Exp(-dt * _outDecay); _lastTOut[j] = t; } _vOut[j] += _w2[row + j] * x; } }
            return hidCount;
        }
        public (double Acc, double AvgHid) Eval(ShdSample[] ds, bool shuffle, Random rng)
        {
            int ok = 0; long tot = 0;
            for (int i = 0; i < ds.Length; i++)
            {
                var src = ds[i].Events; GradedEvent[] evs = src;
                if (shuffle && src.Length > 1) { evs = (GradedEvent[])src.Clone(); var ts = evs.Select(e => e.Timestamp).ToArray(); for (int a = ts.Length - 1; a > 0; a--) { int b = rng.Next(a + 1); (ts[a], ts[b]) = (ts[b], ts[a]); } for (int a = 0; a < evs.Length; a++) evs[a] = evs[a] with { Timestamp = ts[a] }; Array.Sort(evs, (a, b) => a.Timestamp.CompareTo(b.Timestamp)); }
                tot += PredictOne(evs); int best = 0; float bestL = float.NegativeInfinity; for (int j = 0; j < _out; j++) { float l = _vOut[j] + _b2[j]; if (l > bestL) { bestL = l; best = j; } } if (best == ds[i].Label) ok++;
            }
            return (100.0 * ok / ds.Length, tot / (double)ds.Length);
        }
        public (double MedP50, double SilUs) MeasureLatency(ShdSample[] ds)
        {
            int n = Math.Min(100, ds.Length); for (int i = 0; i < 100; i++) PredictOne(ds[i % n].Events);
            var pass = new double[5]; var tBuf = new double[n];
            for (int r = 0; r < 5; r++) { for (int i = 0; i < n; i++) { long t0 = Stopwatch.GetTimestamp(); PredictOne(ds[i].Events); long t1 = Stopwatch.GetTimestamp(); tBuf[i] = (t1 - t0) * 1_000_000.0 / Stopwatch.Frequency; } Array.Sort(tBuf); pass[r] = tBuf[n / 2]; }
            Array.Sort(pass);
            var empty = Array.Empty<GradedEvent>(); for (int i = 0; i < 500; i++) PredictOne(empty);
            var sils = new double[5]; for (int r = 0; r < 5; r++) { long t0 = Stopwatch.GetTimestamp(); for (int i = 0; i < 10000; i++) PredictOne(empty); long t1 = Stopwatch.GetTimestamp(); sils[r] = (t1 - t0) * 1_000_000.0 / (Stopwatch.Frequency * 10000.0); }
            Array.Sort(sils); return (pass[2], sils[2]);
        }
    }

    private static float[] BuildKernelFeatures(ShdSample s) { var f = new float[InputDim * 3]; float tEnd = s.TEnd; var evs = s.Events; for (int i = 0; i < evs.Length; i++) { var e = evs[i]; float dt = MathF.Max(tEnd - e.Timestamp, 0f); for (int k = 0; k < 3; k++) f[k * InputDim + e.Source] += e.Amplitude * MathF.Exp(-dt / TauK3[k]); } return f; }
    private static ShdSample BinFullUtterance(GradedEvent[] src, int label, float binWidth) { if (src.Length == 0) return new ShdSample(Array.Empty<GradedEvent>(), label, 0f); var map = new Dictionary<(int bin, int ch), int>(512); float tEnd = src[^1].Timestamp; for (int i = 0; i < src.Length; i++) { var key = ((int)(src[i].Timestamp / binWidth), src[i].Source); map[key] = map.TryGetValue(key, out int c) ? c + 1 : 1; } var list = new List<GradedEvent>(map.Count); foreach (var kv in map) list.Add(new GradedEvent(kv.Key.ch, (kv.Key.bin + 0.5f) * binWidth, MathF.Log(1f + kv.Value) * 0.25f, 1)); list.Sort((a, b) => a.Timestamp != b.Timestamp ? a.Timestamp.CompareTo(b.Timestamp) : a.Source.CompareTo(b.Source)); return new ShdSample(list.ToArray(), label, tEnd); }
    private static List<ShdSample> LoadShdH5(string h5Path) { using var file = H5File.OpenRead(h5Path); var lds = file.Dataset("/labels"); long[] labelsRaw = lds.Type.Size switch { 1 => lds.Read<byte[]>().Select(x => (long)x).ToArray(), 2 => lds.Read<short[]>().Select(x => (long)x).ToArray(), 4 => lds.Read<int[]>().Select(x => (long)x).ToArray(), _ => lds.Read<long[]>() }; var sg = file.Group("/spikes"); var ta = ReadVlenFloat(sg.Dataset("times")); var ua = ReadVlenInt(sg.Dataset("units")); var res = new List<ShdSample>(labelsRaw.Length); for (int i = 0; i < labelsRaw.Length; i++) { float[] ts = ta[i]; int[] us = ua[i]; int len = Math.Min(ts.Length, us.Length); var evs = new GradedEvent[len]; for (int k = 0; k < len; k++) evs[k] = new GradedEvent(Math.Clamp(us[k], 0, InputDim - 1), ts[k], 1f, 1); Array.Sort(evs, (a, b) => a.Timestamp.CompareTo(b.Timestamp)); res.Add(new ShdSample(evs, (int)labelsRaw[i], len > 0 ? evs[^1].Timestamp : 0f)); } return res; }
    private static float[][] ReadVlenFloat(IH5Dataset ds) { var bt = ds.Type.VariableLength?.BaseType ?? ds.Type; if (bt.Size == 2) { var h = ds.Read<Half[][]>(); var r = new float[h.Length][]; for (int i = 0; i < h.Length; i++) { r[i] = new float[h[i].Length]; for (int k = 0; k < h[i].Length; k++) r[i][k] = (float)h[i][k]; } return r; } if (bt.Size == 4) return ds.Read<float[][]>(); var d = ds.Read<double[][]>(); var rd = new float[d.Length][]; for (int i = 0; i < d.Length; i++) { rd[i] = new float[d[i].Length]; for (int k = 0; k < d[i].Length; k++) rd[i][k] = (float)d[i][k]; } return rd; }
    private static int[][] ReadVlenInt(IH5Dataset ds) { var bt = ds.Type.VariableLength?.BaseType ?? ds.Type; if (bt.Size == 2) { var u = ds.Read<ushort[][]>(); var r = new int[u.Length][]; for (int i = 0; i < u.Length; i++) { r[i] = new int[u[i].Length]; for (int k = 0; k < u[i].Length; k++) r[i][k] = u[i][k]; } return r; } if (bt.Size == 4) return ds.Read<int[][]>(); var l = ds.Read<long[][]>(); var rl = new int[l.Length][]; for (int i = 0; i < l.Length; i++) { rl[i] = new int[l[i].Length]; for (int k = 0; k < l[i].Length; k++) rl[i][k] = (int)l[i][k]; } return rl; }
    private static string FindRepoRoot()
    {
        var dir = new DirectoryInfo(Directory.GetCurrentDirectory());
        while (dir != null && !Directory.Exists(Path.Combine(dir.FullName, "datasets", "standard", "temporal")))
            dir = dir.Parent;
        if (dir != null) return dir.FullName;
        dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && !Directory.Exists(Path.Combine(dir.FullName, "datasets", "standard", "temporal")))
            dir = dir.Parent;
        return dir?.FullName ?? Directory.GetCurrentDirectory();
    }

    private static double Std(double[] xs) { double m = xs.Average(); return Math.Sqrt(xs.Average(x => (x - m) * (x - m))); }
}
