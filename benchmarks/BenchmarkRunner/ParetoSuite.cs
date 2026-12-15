using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Recurrent;
using _103KNN.Neuromorphic.Reservoir;
using _103KNN.Neuromorphic.Training;

namespace BenchmarkRunnerApp;

/// <summary>
/// Pure C# MLP baseline supporting both Dense SIMD (Vector&lt;float&gt;) and Sparse CSR storage.
/// </summary>
internal sealed class SimdMlpBaseline
{
    private readonly int[] _sizes;
    private readonly bool[] _isFull;
    private readonly float[][] _weights;
    private readonly float[][] _biases;
    private readonly float[][] _adamM;
    private readonly float[][] _adamV;
    private readonly float[][] _biasM;
    private readonly float[][] _biasV;
    private readonly int[]?[] _csrRowOffsets;
    private readonly int[]?[] _csrColIndices;
    private readonly float[][] _acts;
    private readonly float[][] _nets;
    private readonly float[][] _deltas;
    private readonly float[][] _gradW;
    private readonly float[][] _gradB;
    private int _adamStep;

    public long ParameterCount { get; }
    public long BinaryBytesWithIndices { get; }

    public SimdMlpBaseline(IReadOnlyList<NeuromorphicLayerMap> maps, int seed)
    {
        int layers = maps.Count;
        _sizes = new int[layers + 1];
        _sizes[0] = maps[0].SourceSize;
        for (int l = 0; l < layers; l++) _sizes[l + 1] = maps[l].TargetSize;

        _isFull = new bool[layers];
        _weights = new float[layers][];
        _biases = new float[layers][];
        _adamM = new float[layers][];
        _adamV = new float[layers][];
        _biasM = new float[layers][];
        _biasV = new float[layers][];
        _csrRowOffsets = new int[layers][];
        _csrColIndices = new int[layers][];
        _acts = new float[layers + 1][];
        _nets = new float[layers][];
        _deltas = new float[layers + 1][];
        _gradW = new float[layers][];
        _gradB = new float[layers][];

        _acts[0] = new float[_sizes[0]];
        _deltas[0] = new float[_sizes[0]];

        var rng = new Random(seed);
        long totalParams = 0;
        for (int l = 0; l < layers; l++)
        {
            int inD = maps[l].SourceSize;
            int outD = maps[l].TargetSize;
            int denseLen = inD * outD;

            var perTarget = new List<int>[outD];
            for (int j = 0; j < outD; j++) perTarget[j] = new List<int>();
            var seen = new HashSet<long>(maps[l].Connections.Count);
            int active = 0;
            foreach (var (src, dst) in maps[l].Connections)
            {
                long key = ((long)dst << 32) | (uint)src;
                if (seen.Add(key))
                {
                    perTarget[dst].Add(src);
                    active++;
                }
            }

            _isFull[l] = active == denseLen;
            int wLen = _isFull[l] ? denseLen : active;
            _weights[l] = new float[wLen];
            _biases[l] = new float[outD];
            _adamM[l] = new float[wLen];
            _adamV[l] = new float[wLen];
            _biasM[l] = new float[outD];
            _biasV[l] = new float[outD];
            _acts[l + 1] = new float[outD];
            _nets[l] = new float[outD];
            _deltas[l + 1] = new float[outD];
            _gradW[l] = new float[wLen];
            _gradB[l] = new float[outD];

            float std = MathF.Sqrt(2.0f / inD);
            if (_isFull[l])
            {
                for (int i = 0; i < wLen; i++)
                    _weights[l][i] = (float)((rng.NextDouble() * 2.0 - 1.0) * std);
            }
            else
            {
                var rOff = new int[outD + 1];
                var cIdx = new int[active];
                int cur = 0;
                for (int j = 0; j < outD; j++)
                {
                    rOff[j] = cur;
                    perTarget[j].Sort();
                    foreach (int src in perTarget[j])
                    {
                        cIdx[cur] = src;
                        _weights[l][cur] = (float)((rng.NextDouble() * 2.0 - 1.0) * std);
                        cur++;
                    }
                }
                rOff[outD] = cur;
                _csrRowOffsets[l] = rOff;
                _csrColIndices[l] = cIdx;
            }

            totalParams += wLen + outD;
        }
        ParameterCount = totalParams;
        long bytes = 0;
        for (int l = 0; l < layers; l++)
        {
            bytes += _weights[l].Length * 4L + _biases[l].Length * 4L;
            if (!_isFull[l])
                bytes += _csrRowOffsets[l]!.Length * 4L + _csrColIndices[l]!.Length * 4L;
        }
        BinaryBytesWithIndices = bytes;
    }

    public float[] Predict(ReadOnlySpan<float> input)
    {
        input.CopyTo(_acts[0]);
        int layers = _weights.Length;
        int vecLen = Vector<float>.Count;

        for (int l = 0; l < layers; l++)
        {
            int inD = _sizes[l];
            int outD = _sizes[l + 1];
            float[] prev = _acts[l];
            float[] curr = _acts[l + 1];
            float[] net = _nets[l];
            float[] w = _weights[l];
            float[] b = _biases[l];
            bool isOut = (l == layers - 1);

            if (_isFull[l])
            {
                for (int j = 0; j < outD; j++)
                {
                    int row = j * inD;
                    float sum = b[j];
                    int i = 0;
                    if (Vector.IsHardwareAccelerated && inD >= vecLen)
                    {
                        var vSum = Vector<float>.Zero;
                        for (; i <= inD - vecLen; i += vecLen)
                            vSum += new Vector<float>(w, row + i) * new Vector<float>(prev, i);
                        sum += Vector.Sum(vSum);
                    }
                    for (; i < inD; i++)
                        sum += w[row + i] * prev[i];

                    net[j] = sum;
                    curr[j] = isOut ? (1.2f / (1.0f + MathF.Exp(-Math.Clamp(sum, -20f, 20f))) - 0.1f) : (sum > 0f ? sum : 0.1f * sum);
                }
            }
            else
            {
                int[] rOff = _csrRowOffsets[l]!;
                int[] cIdx = _csrColIndices[l]!;
                for (int j = 0; j < outD; j++)
                {
                    float sum = b[j];
                    int end = rOff[j + 1];
                    for (int r = rOff[j]; r < end; r++)
                        sum += w[r] * prev[cIdx[r]];

                    net[j] = sum;
                    curr[j] = isOut ? (1.2f / (1.0f + MathF.Exp(-Math.Clamp(sum, -20f, 20f))) - 0.1f) : (sum > 0f ? sum : 0.1f * sum);
                }
            }
        }
        return _acts[layers];
    }

    public float TrainBatch(float[][] inputs, float[][] targets, float lr)
    {
        int layers = _weights.Length;
        for (int l = 0; l < layers; l++)
        {
            Array.Clear(_gradW[l]);
            Array.Clear(_gradB[l]);
        }

        float totalMse = 0f;
        int batchSize = inputs.Length;
        int outDim = _sizes[^1];
        int vecLen = Vector<float>.Count;

        for (int b = 0; b < batchSize; b++)
        {
            float[] pred = Predict(inputs[b]);
            float[] delta = _deltas[layers];
            for (int k = 0; k < outDim; k++)
            {
                float err = pred[k] - targets[b][k];
                totalMse += err * err;
                float sig = Math.Clamp((pred[k] + 0.1f) / 1.2f, 1e-4f, 1.0f - 1e-4f);
                delta[k] = (2.0f * err / outDim) * (1.2f * sig * (1.0f - sig));
            }

            for (int l = layers - 1; l >= 0; l--)
            {
                int inD = _sizes[l];
                int outD = _sizes[l + 1];
                float[] prevAct = _acts[l];
                float[] gw = _gradW[l];
                float[] gb = _gradB[l];
                float[] w = _weights[l];
                float[] prevDelta = _deltas[l];
                if (l > 0) Array.Clear(prevDelta);

                if (_isFull[l])
                {
                    for (int j = 0; j < outD; j++)
                    {
                        float dJ = delta[j];
                        gb[j] += dJ;
                        int row = j * inD;
                        int i = 0;
                        if (Vector.IsHardwareAccelerated && inD >= vecLen)
                        {
                            var vDj = new Vector<float>(dJ);
                            for (; i <= inD - vecLen; i += vecLen)
                            {
                                var vGw = new Vector<float>(gw, row + i) + vDj * new Vector<float>(prevAct, i);
                                vGw.CopyTo(gw, row + i);
                                if (l > 0)
                                {
                                    var vPd = new Vector<float>(prevDelta, i) + vDj * new Vector<float>(w, row + i);
                                    vPd.CopyTo(prevDelta, i);
                                }
                            }
                        }
                        for (; i < inD; i++)
                        {
                            gw[row + i] += dJ * prevAct[i];
                            if (l > 0) prevDelta[i] += dJ * w[row + i];
                        }
                    }
                }
                else
                {
                    int[] rOff = _csrRowOffsets[l]!;
                    int[] cIdx = _csrColIndices[l]!;
                    for (int j = 0; j < outD; j++)
                    {
                        float dJ = delta[j];
                        gb[j] += dJ;
                        int end = rOff[j + 1];
                        for (int r = rOff[j]; r < end; r++)
                        {
                            int i = cIdx[r];
                            gw[r] += dJ * prevAct[i];
                            if (l > 0) prevDelta[i] += dJ * w[r];
                        }
                    }
                }

                if (l > 0)
                {
                    float[] prevNet = _nets[l - 1];
                    for (int i = 0; i < prevDelta.Length; i++)
                        prevDelta[i] *= prevNet[i] > 0f ? 1.0f : 0.1f;
                    delta = prevDelta;
                }
            }
        }

        _adamStep++;
        const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
        float bc1 = 1f - MathF.Pow(beta1, _adamStep);
        float bc2 = 1f - MathF.Pow(beta2, _adamStep);
        float invBatch = 1f / batchSize;
        float lrCorr = lr * MathF.Sqrt(bc2) / bc1;

        for (int l = 0; l < layers; l++)
        {
            for (int j = 0; j < _biases[l].Length; j++)
            {
                float gb = _gradB[l][j] * invBatch;
                _biasM[l][j] = beta1 * _biasM[l][j] + (1f - beta1) * gb;
                _biasV[l][j] = beta2 * _biasV[l][j] + (1f - beta2) * gb * gb;
                _biases[l][j] -= lrCorr * _biasM[l][j] / (MathF.Sqrt(_biasV[l][j]) + eps);
            }
            float[] w = _weights[l], gw = _gradW[l], m = _adamM[l], v = _adamV[l];
            for (int i = 0; i < w.Length; i++)
            {
                float g = gw[i] * invBatch;
                m[i] = beta1 * m[i] + (1f - beta1) * g;
                v[i] = beta2 * v[i] + (1f - beta2) * g * g;
                w[i] -= lrCorr * m[i] / (MathF.Sqrt(v[i]) + eps);
            }
        }

        return totalMse / (batchSize * outDim);
    }
}

internal static class ParetoSuite
{
    private static readonly int[] Seeds = { 103, 202, 307 };
    private static readonly float[] LrCandidates = { 0.002f, 0.005f, 0.01f };

    private sealed class ArchEntry
    {
        public string Name = "";
        public List<double> TestMses = new();
        public int Failures;
        public long Params;
        public long EffSynOps;
        public long LifFired;
        public double ModelKb;
        public double BestLr;
        public Func<float[], float[]> InferFn = null!;
        public List<double> B1SamplesUs = new();
        public List<double> B64SamplesUs = new();
        public long AllocBytesPerInfer;
    }

    public static void Run()
    {
        Console.WriteLine("=== 103KNN vs C# SIMD/CSR MLP — Rigorous Interleaved Pareto Benchmark ===");
        Console.WriteLine("Protocol: Fixed 70/15/15 split, 3-LR validation tuning [0.002, 0.005, 0.01], shared seeds [103, 202, 307],");
        Console.WriteLine("          single-thread interleaved A/B/A/B timing (20 rounds x 100 B=1, 20 rounds x 5 B=64), alloc bytes/infer.");
        Console.WriteLine();

        var smallData = LoadConcreteDataset();
        RunScenario("Small (8-32-16-1, Concrete Tabular)", new[] { 8, 32, 16, 1 }, smallData, epochs: 40);

        var medData = GenerateSparseDataset(500, 64, 4, inputSparsity: 0.70f, seed: 42);
        RunScenario("Medium (64-128-64-4, 70% Sparse Input)", new[] { 64, 128, 64, 4 }, medData, epochs: 20);

        var largeDense = GenerateSparseDataset(320, 784, 10, inputSparsity: 0.00f, seed: 99);
        RunScenario("Large Crossover — 0% Sparse Input (784-256-128-10)", new[] { 784, 256, 128, 10 }, largeDense, epochs: 10);

        var largeMid = GenerateSparseDataset(320, 784, 10, inputSparsity: 0.50f, seed: 99);
        RunScenario("Large Crossover — 50% Sparse Input (784-256-128-10)", new[] { 784, 256, 128, 10 }, largeMid, epochs: 10);

        var largeHigh = GenerateSparseDataset(320, 784, 10, inputSparsity: 0.80f, seed: 99);
        RunScenario("Large Crossover — 80% Sparse Input (784-256-128-10)", new[] { 784, 256, 128, 10 }, largeHigh, epochs: 10);

        var largeUltra = GenerateSparseDataset(320, 784, 10, inputSparsity: 0.95f, seed: 99);
        RunScenario("Large Crossover — 95% Sparse Input (784-256-128-10)", new[] { 784, 256, 128, 10 }, largeUltra, epochs: 10);

        PrintRetainedRamComparison();
    }

    private sealed record SplitData(float[][] TrainX, float[][] TrainY, float[][] ValX, float[][] ValY, float[][] TestX, float[][] TestY);

    private static void RunScenario(string title, int[] sizes, SplitData data, int epochs)
    {
        var entries = new List<ArchEntry>
        {
            TrainMlp("C# SIMD MLP (100%)", sizes, 1.0f, data, epochs),
            TrainMlp("C# CSR MLP (30%)", sizes, 0.30f, data, epochs),
            TrainMlp("C# CSR MLP (10%)", sizes, 0.10f, data, epochs),
            Train103("103KNN Hybrid (100%)", sizes, 1.0f, NeuromorphicExecutionMode.Hybrid, data, epochs),
            Train103("103KNN Hybrid (30%)", sizes, 0.30f, NeuromorphicExecutionMode.Hybrid, data, epochs),
            Train103("103KNN Hybrid (10%)", sizes, 0.10f, NeuromorphicExecutionMode.Hybrid, data, epochs),
            Train103("103KNN Strict (30%)", sizes, 0.30f, NeuromorphicExecutionMode.StrictSpiking, data, epochs),
            Train103("103KNN Frozen Hybrid (100%)", sizes, 1.0f, NeuromorphicExecutionMode.Hybrid, data, epochs, useFrozen: true),
            Train103("103KNN Frozen Hybrid (10%)", sizes, 0.10f, NeuromorphicExecutionMode.Hybrid, data, epochs, useFrozen: true),
            Train103("103KNN Frozen Strict (30%)", sizes, 0.30f, NeuromorphicExecutionMode.StrictSpiking, data, epochs, useFrozen: true),
        };

        // Interleaved A/B/A/B timing across all architectures on single thread
        foreach (var e in entries)
        {
            for (int w = 0; w < 200; w++) _ = e.InferFn(data.TestX[w % data.TestX.Length]);
            long a0 = GC.GetAllocatedBytesForCurrentThread();
            for (int w = 0; w < 200; w++) _ = e.InferFn(data.TestX[w % data.TestX.Length]);
            long a1 = GC.GetAllocatedBytesForCurrentThread();
            e.AllocBytesPerInfer = (a1 - a0) / 200;
        }

        const int Rounds = 20;
        for (int r = 0; r < Rounds; r++)
        {
            foreach (var e in entries)
            {
                for (int i = 0; i < 100; i++)
                {
                    var x = data.TestX[(r * 100 + i) % data.TestX.Length];
                    long t0 = Stopwatch.GetTimestamp();
                    _ = e.InferFn(x);
                    long t1 = Stopwatch.GetTimestamp();
                    e.B1SamplesUs.Add((t1 - t0) * 1_000_000.0 / Stopwatch.Frequency);
                }
            }
            foreach (var e in entries)
            {
                for (int b = 0; b < 5; b++)
                {
                    long t0 = Stopwatch.GetTimestamp();
                    for (int i = 0; i < 64; i++)
                        _ = e.InferFn(data.TestX[(b * 64 + i) % data.TestX.Length]);
                    long t1 = Stopwatch.GetTimestamp();
                    e.B64SamplesUs.Add(((t1 - t0) * 1_000_000.0 / Stopwatch.Frequency) / 64.0);
                }
            }
        }

        Console.WriteLine($"### {title}");
        Console.WriteLine("| Architecture | Tuned LR | Test MSE (mean ± std) | Fails | Params | Eff. SynOps | LIF Fired | Model KB | Alloc B/inf | B=1 Med (µs) | B=1 p95 (µs) | B=64 Med (µs/s) |");
        Console.WriteLine("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        foreach (var e in entries)
        {
            e.B1SamplesUs.Sort();
            e.B64SamplesUs.Sort();
            double b1Med = e.B1SamplesUs[e.B1SamplesUs.Count / 2];
            double b1P95 = e.B1SamplesUs[Math.Min((int)(e.B1SamplesUs.Count * 0.95), e.B1SamplesUs.Count - 1)];
            double b64Med = e.B64SamplesUs[e.B64SamplesUs.Count / 2];
            string lifStr = e.LifFired >= 0 ? e.LifFired.ToString("N0") : "-";
            Console.WriteLine($"| {e.Name} | {e.BestLr:F3} | {Mean(e.TestMses):F5} ± {Std(e.TestMses):F5} | {e.Failures}/{Seeds.Length} | {e.Params:N0} | {e.EffSynOps:N0} | {lifStr} | {e.ModelKb:F1} | {e.AllocBytesPerInfer} | {b1Med:F2} | {b1P95:F2} | {b64Med:F2} |");
        }
        Console.WriteLine();
    }

    private static ArchEntry TrainMlp(string name, int[] sizes, float density, SplitData data, int epochs)
    {
        float bestLr = LrCandidates[0];
        double bestVal = double.PositiveInfinity;
        foreach (float lr in LrCandidates)
        {
            var m = new SimdMlpBaseline(BuildMaps(sizes, density, Seeds[0]), Seeds[0]);
            TrainEpochs((bx, by) => m.TrainBatch(bx, by, lr), data.TrainX, data.TrainY, epochs, Seeds[0]);
            var (valMse, _) = EvalMseAndCollapse(x => m.Predict(x), data.ValX, data.ValY);
            if (valMse < bestVal) { bestVal = valMse; bestLr = lr; }
        }

        var entry = new ArchEntry { Name = name, BestLr = bestLr, LifFired = -1 };
        SimdMlpBaseline? lastModel = null;
        foreach (int seed in Seeds)
        {
            var m = new SimdMlpBaseline(BuildMaps(sizes, density, seed), seed);
            TrainEpochs((bx, by) => m.TrainBatch(bx, by, bestLr), data.TrainX, data.TrainY, epochs, seed);
            var (testMse, collapsed) = EvalMseAndCollapse(x => m.Predict(x), data.TestX, data.TestY);
            entry.TestMses.Add(testMse);
            if (collapsed || testMse > 0.05) entry.Failures++;
            entry.Params = m.ParameterCount;
            entry.EffSynOps = m.ParameterCount;
            entry.ModelKb = m.BinaryBytesWithIndices / 1024.0;
            lastModel = m;
        }
        entry.InferFn = x => lastModel!.Predict(x);
        return entry;
    }

    private static ArchEntry Train103(string name, int[] sizes, float density, NeuromorphicExecutionMode mode, SplitData data, int epochs, bool useFrozen = false)
    {
        var cfg = new CognitiveConfig
        {
            ExecutionMode = mode,
            EncodingMode = TimeToFirstSpikeMode.GlobalScale,
            GlobalEncodingScale = 1.0f
        };

        float bestLr = LrCandidates[0];
        double bestVal = double.PositiveInfinity;
        foreach (float lr in LrCandidates)
        {
            using var net = new NeuromorphicFeedforwardNetwork(BuildMaps(sizes, density, Seeds[0]), cfg, Seeds[0]);
            TrainEpochs((bx, by) => net.TrainStep(bx, by, lr, 0f), data.TrainX, data.TrainY, epochs, Seeds[0]);
            var (valMse, _) = EvalMseAndCollapse(x => net.Predict(x), data.ValX, data.ValY);
            if (valMse < bestVal) { bestVal = valMse; bestLr = lr; }
        }

        var entry = new ArchEntry { Name = name, BestLr = bestLr };
        NeuromorphicFeedforwardNetwork? lastNet = null;
        foreach (int seed in Seeds)
        {
            var net = new NeuromorphicFeedforwardNetwork(BuildMaps(sizes, density, seed), cfg, seed);
            TrainEpochs((bx, by) => net.TrainStep(bx, by, bestLr, 0f), data.TrainX, data.TrainY, epochs, seed);
            var (testMse, collapsed) = EvalMseAndCollapse(x => net.Predict(x), data.TestX, data.TestY);
            entry.TestMses.Add(testMse);
            if (collapsed || testMse > 0.05) entry.Failures++;
            entry.Params = net.Layers.Sum(l => (long)l.ActiveConnectionCount + l.OutputDim);

            long ops = 0, lif = 0;
            for (int i = 0; i < data.TestX.Length; i++)
            {
                net.Predict(data.TestX[i], out var m);
                ops += m.SynapticOpsCount;
                lif += m.LifFiredCount;
            }
            entry.EffSynOps = ops / data.TestX.Length;
            entry.LifFired = lif / data.TestX.Length;

            string tmp = Path.Combine(Path.GetTempPath(), $"103k_p_{Guid.NewGuid():N}.103k");
            try
            {
                NeuromorphicModelPersistence.SaveBinary(net, tmp);
                entry.ModelKb = new FileInfo(tmp).Length / 1024.0;
            }
            finally { if (File.Exists(tmp)) File.Delete(tmp); }

            lastNet?.Dispose();
            lastNet = net;
        }
        var dest = new float[sizes[^1]];
        if (useFrozen)
        {
            var frozen = lastNet!.Freeze();
            lastNet.Dispose();
            entry.InferFn = x => { frozen.Predict(x, dest); return dest; };
        }
        else
        {
            entry.InferFn = x => { lastNet!.Predict(x, dest); return dest; };
        }
        return entry;
    }

    private static void PrintRetainedRamComparison()
    {
        Console.WriteLine("### Retained Heap Array Footprint (Large 784-256-128-10, after 1 Predict)");
        Console.WriteLine("| Config | Trainable Net (KiB / Arrays) | Frozen Net (KiB / Arrays) | Reduction | `.103k` v2 Float32 (KiB) |");
        Console.WriteLine("|---|---:|---:|---:|---:|");

        int[] sizes = { 784, 256, 128, 10 };
        var configs = new[]
        {
            ("Hybrid (100%)", 1.0f, NeuromorphicExecutionMode.Hybrid),
            ("Strict (30%)", 0.30f, NeuromorphicExecutionMode.StrictSpiking),
            ("Hybrid (10%)", 0.10f, NeuromorphicExecutionMode.Hybrid),
        };
        var dummyX = new float[784];
        var dummyDest = new float[10];

        foreach (var (label, density, mode) in configs)
        {
            using var net = new NeuromorphicFeedforwardNetwork(BuildMaps(sizes, density, 103), new CognitiveConfig { ExecutionMode = mode }, seed: 103);
            net.Predict(dummyX, dummyDest);
            var (trBytes, trArrays) = MeasureReachableArrays(net);

            using var frozen = net.Freeze();
            frozen.Predict(dummyX, dummyDest);
            var (frBytes, frArrays) = MeasureReachableArrays(frozen);

            string tmp = Path.Combine(Path.GetTempPath(), $"103k_ram_{Guid.NewGuid():N}.103k");
            double diskKib;
            try
            {
                NeuromorphicModelPersistence.SaveBinary(net, tmp);
                diskKib = new FileInfo(tmp).Length / 1024.0;
            }
            finally { if (File.Exists(tmp)) File.Delete(tmp); }

            double ratio = trBytes / (double)Math.Max(frBytes, 1);
            Console.WriteLine($"| {label} | {trBytes / 1024.0:F1} KiB ({trArrays}) | {frBytes / 1024.0:F1} KiB ({frArrays}) | {ratio:F1}x | {diskKib:F1} |");
        }
        Console.WriteLine();
    }

    private static (long Bytes, int ArrayCount) MeasureReachableArrays(object root)
    {
        var visited = new HashSet<object>(ReferenceEqualityComparer.Instance);
        var stack = new Stack<object>();
        stack.Push(root);
        visited.Add(root);
        long bytes = 0;
        int arrays = 0;

        while (stack.Count > 0)
        {
            var obj = stack.Pop();
            if (obj is Array arr)
            {
                arrays++;
                var elemType = arr.GetType().GetElementType()!;
                int elemSize = elemType.IsValueType && !elemType.IsEnum
                    ? (elemType == typeof(bool) || elemType == typeof(byte) || elemType == typeof(sbyte) ? 1 :
                       elemType == typeof(short) || elemType == typeof(ushort) ? 2 :
                       elemType == typeof(long) || elemType == typeof(double) ? 8 :
                       elemType == typeof(int) || elemType == typeof(uint) || elemType == typeof(float) ? 4 :
                       IntPtr.Size)
                    : IntPtr.Size;
                bytes += 24 + (long)arr.Length * elemSize;
                if (!elemType.IsValueType)
                {
                    foreach (var item in arr)
                    {
                        if (item != null && visited.Add(item)) stack.Push(item);
                    }
                }
                continue;
            }

            var type = obj.GetType();
            if (type.IsPrimitive || type.IsEnum || type == typeof(string)) continue;
            for (var t = type; t != null && t != typeof(object); t = t.BaseType)
            {
                var fields = t.GetFields(System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly);
                foreach (var f in fields)
                {
                    if (f.FieldType.IsPrimitive || f.FieldType.IsEnum) continue;
                    var val = f.GetValue(obj);
                    if (val != null && visited.Add(val)) stack.Push(val);
                }
            }
        }
        return (bytes, arrays);
    }

    private static List<NeuromorphicLayerMap> BuildMaps(int[] sizes, float density, int seed)
    {
        var maps = new List<NeuromorphicLayerMap>(sizes.Length - 1);
        if (density >= 0.999f)
        {
            for (int l = 0; l < sizes.Length - 1; l++)
                maps.Add(new NeuromorphicLayerMap(sizes[l], sizes[l + 1]));
            return maps;
        }

        var rng = new Random(seed + 17);
        for (int l = 0; l < sizes.Length - 1; l++)
        {
            int inD = sizes[l], outD = sizes[l + 1];
            int targetPerInput = Math.Max(1, (int)MathF.Round(outD * density));
            var conns = new List<(int, int)>(inD * targetPerInput);
            for (int s = 0; s < inD; s++)
            {
                var chosen = new HashSet<int>();
                while (chosen.Count < targetPerInput)
                    chosen.Add(rng.Next(outD));
                foreach (int t in chosen)
                    conns.Add((s, t));
            }
            maps.Add(new NeuromorphicLayerMap(inD, outD, conns));
        }
        return maps;
    }

    private static void TrainEpochs(Func<float[][], float[][], float> stepFn, float[][] x, float[][] y, int epochs, int seed)
    {
        var rng = new Random(seed);
        const int batchSize = 64;
        for (int ep = 0; ep < epochs; ep++)
        {
            int[] perm = Enumerable.Range(0, x.Length).OrderBy(_ => rng.Next()).ToArray();
            for (int s = 0; s < x.Length; s += batchSize)
            {
                int len = Math.Min(batchSize, x.Length - s);
                var bx = new float[len][];
                var by = new float[len][];
                for (int b = 0; b < len; b++) { bx[b] = x[perm[s + b]]; by[b] = y[perm[s + b]]; }
                stepFn(bx, by);
            }
        }
    }

    private static (double Mse, bool Collapsed) EvalMseAndCollapse(Func<float[], float[]> predFn, float[][] x, float[][] y)
    {
        double sq = 0;
        int outD = y[0].Length;
        var p0Vals = new List<double>(x.Length);
        for (int i = 0; i < x.Length; i++)
        {
            var p = predFn(x[i]);
            p0Vals.Add(p[0]);
            for (int k = 0; k < outD; k++)
            {
                double e = p[k] - y[i][k];
                sq += e * e;
            }
        }
        double mse = sq / (x.Length * outD);
        bool collapsed = double.IsNaN(mse) || double.IsInfinity(mse) || Std(p0Vals) < 1e-4;
        return (mse, collapsed);
    }

    private static SplitData LoadConcreteDataset()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && !Directory.Exists(Path.Combine(dir.FullName, "datasets")))
            dir = dir.Parent;
        string path = Path.Combine(dir!.FullName, "datasets", "standard", "regression", "concrete_strength.csv");

        var xs = new List<float[]>();
        var ys = new List<float[]>();
        foreach (string line in File.ReadLines(path))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            var parts = line.Split(',');
            if (parts.Length < 9 || !float.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out _)) continue;
            var x = new float[8];
            for (int i = 0; i < 8; i++) x[i] = float.Parse(parts[i], CultureInfo.InvariantCulture);
            var y = new[] { float.Parse(parts[8], CultureInfo.InvariantCulture) };
            xs.Add(x); ys.Add(y);
        }

        var rng = new Random(103);
        int[] perm = Enumerable.Range(0, xs.Count).OrderBy(_ => rng.Next()).ToArray();
        int nTr = (int)(xs.Count * 0.70);
        int nVal = (int)(xs.Count * 0.15);
        var trX = perm.Take(nTr).Select(i => xs[i]).ToArray();
        var trY = perm.Take(nTr).Select(i => ys[i]).ToArray();
        var vaX = perm.Skip(nTr).Take(nVal).Select(i => xs[i]).ToArray();
        var vaY = perm.Skip(nTr).Take(nVal).Select(i => ys[i]).ToArray();
        var teX = perm.Skip(nTr + nVal).Select(i => xs[i]).ToArray();
        var teY = perm.Skip(nTr + nVal).Select(i => ys[i]).ToArray();

        Normalize(trX, vaX, teX, 8);
        Normalize(trY, vaY, teY, 1);
        return new SplitData(trX, trY, vaX, vaY, teX, teY);
    }

    private static void Normalize(float[][] train, float[][] val, float[][] test, int dim)
    {
        for (int d = 0; d < dim; d++)
        {
            float min = float.PositiveInfinity, max = float.NegativeInfinity;
            foreach (var r in train) { if (r[d] < min) min = r[d]; if (r[d] > max) max = r[d]; }
            float range = max - min;
            foreach (var r in train) r[d] = range == 0f ? 0f : (r[d] - min) / range;
            foreach (var r in val) r[d] = range == 0f ? 0f : (r[d] - min) / range;
            foreach (var r in test) r[d] = range == 0f ? 0f : (r[d] - min) / range;
        }
    }

    private static SplitData GenerateSparseDataset(int total, int inDim, int outDim, float inputSparsity, int seed)
    {
        var rng = new Random(seed);
        float[][] GenX(int n)
        {
            var arr = new float[n][];
            for (int i = 0; i < n; i++)
            {
                arr[i] = new float[inDim];
                for (int d = 0; d < inDim; d++)
                    arr[i][d] = rng.NextDouble() >= inputSparsity ? (float)rng.NextDouble() : 0f;
            }
            return arr;
        }
        float[][] GenY(float[][] x)
        {
            var arr = new float[x.Length][];
            for (int i = 0; i < x.Length; i++)
            {
                arr[i] = new float[outDim];
                for (int k = 0; k < outDim; k++)
                {
                    float s = 0f;
                    for (int d = k; d < inDim; d += outDim) s += x[i][d];
                    arr[i][k] = Math.Clamp(s / Math.Max(1f, inDim / (float)outDim * (1f - inputSparsity) * 1.5f), 0f, 1f);
                }
            }
            return arr;
        }
        int nTr = (int)(total * 0.70), nVal = (int)(total * 0.15), nTe = total - nTr - nVal;
        var trX = GenX(nTr); var vaX = GenX(nVal); var teX = GenX(nTe);
        return new SplitData(trX, GenY(trX), vaX, GenY(vaX), teX, GenY(teX));
    }

    private static double Mean(IEnumerable<double> v) => v.Average();
    private static double Std(IEnumerable<double> v)
    {
        var a = v.ToArray();
        if (a.Length <= 1) return 0;
        double m = a.Average();
        return Math.Sqrt(a.Sum(x => (x - m) * (x - m)) / (a.Length - 1));
    }

    public static void RunTemporal() => TemporalSuite.Run();

    private static void RunTemporalDataset(string title, string fileName)
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && !Directory.Exists(Path.Combine(dir.FullName, "datasets")))
            dir = dir.Parent;
        string path = Path.Combine(dir!.FullName, "datasets", "standard", "temporal", fileName);

        var xs = new List<float[]>();
        var ys = new List<float[]>();
        foreach (string line in File.ReadLines(path))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            var parts = line.Split(',');
            if (parts.Length < 2 || !float.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out float xVal)) continue;
            if (!float.TryParse(parts[1], NumberStyles.Float, CultureInfo.InvariantCulture, out float yVal)) continue;
            xs.Add(new[] { xVal });
            ys.Add(new[] { yVal });
        }

        int nTr = (int)(xs.Count * 0.70);
        var trX = xs.Take(nTr).ToArray();
        var trY = ys.Take(nTr).ToArray();
        var teX = xs.Skip(nTr).ToArray();
        var teY = ys.Skip(nTr).ToArray();

        Console.WriteLine($"### {title} (Train={trX.Length}, Test={teX.Length})");
        Console.WriteLine("| Architecture | Train MSE | Test MSE | Train Time (ms) | Step Med (µs) |");
        Console.WriteLine("|---|---:|---:|---:|---:|");

        // 1. NeuromorphicRecurrentNetwork (BPTT + Adam)
        using var rec = new NeuromorphicRecurrentNetwork(1, 32, 1, seed: 103);
        var swRec = Stopwatch.StartNew();
        double recTrainMse = 0;
        for (int ep = 0; ep < 60; ep++)
            recTrainMse = rec.TrainSequence(trX, trY, learningRate: 0.01f, stdpRate: 0f, truncationLength: 20);
        swRec.Stop();
        var recPreds = rec.ProcessSequence(teX);
        double recTestMse = EvalSeqMse(recPreds, teY);
        double recStepUs = MeasureStepMedian(x => rec.Step(x), teX);
        Console.WriteLine($"| NeuromorphicRecurrent (H=32, BPTT+Adam) | {recTrainMse:F6} | {recTestMse:F6} | {swRec.Elapsed.TotalMilliseconds:F1} | {recStepUs:F2} |");

        // 2. NeuromorphicReservoirNetwork (Ridge)
        using var res = new NeuromorphicReservoirNetwork(1, 100, 1, seed: 103);
        var swRes = Stopwatch.StartNew();
        double resTrainMse = res.TrainReadout(trX, trY, ridgeLambda: 1e-4f);
        swRes.Stop();
        var resPreds = res.ProcessSequence(teX);
        double resTestMse = EvalSeqMse(resPreds, teY);
        double resStepUs = MeasureStepMedian(x => res.Step(x), teX);
        Console.WriteLine($"| NeuromorphicReservoir (R=100, Ridge) | {resTrainMse:F6} | {resTestMse:F6} | {swRes.Elapsed.TotalMilliseconds:F1} | {resStepUs:F2} |");
        Console.WriteLine();
    }

    private static double EvalSeqMse(float[][] preds, float[][] targets)
    {
        double sq = 0;
        for (int i = 0; i < preds.Length; i++)
        {
            double e = preds[i][0] - targets[i][0];
            sq += e * e;
        }
        return sq / preds.Length;
    }

    private static double MeasureStepMedian(Func<float[], float[]> stepFn, float[][] seq)
    {
        for (int w = 0; w < 200; w++) _ = stepFn(seq[w % seq.Length]);
        const int N = 1000;
        var times = new double[N];
        for (int i = 0; i < N; i++)
        {
            var x = seq[i % seq.Length];
            long t0 = Stopwatch.GetTimestamp();
            _ = stepFn(x);
            long t1 = Stopwatch.GetTimestamp();
            times[i] = (t1 - t0) * 1_000_000.0 / Stopwatch.Frequency;
        }
        Array.Sort(times);
        return times[N / 2];
    }

    public static void RunBatchAndSize()
    {
        Console.WriteLine("=== CSR v2 Exact Size & PredictBatch Scaling (Large 784-256-128-10) ===");
        Console.WriteLine($"CPU logical processors: {Environment.ProcessorCount}");
        Console.WriteLine();

        // 1. Exact Model Size for Large 784-256-128-10 at 10% density
        int[] sizes = { 784, 256, 128, 10 };
        var maps10 = BuildMaps(sizes, 0.10f, seed: 103);
        using var net10 = new NeuromorphicFeedforwardNetwork(maps10, new CognitiveConfig { ExecutionMode = NeuromorphicExecutionMode.StrictSpiking }, seed: 103);
        long activeConns = 0;
        long outBiasCount = 0;
        long v1Bytes = 60; // header(60)
        long mlpCsrUshortBytes = 0;
        for (int l = 0; l < net10.Layers.Count; l++)
        {
            var layer = net10.Layers[l];
            outBiasCount += layer.OutputDim;
            if (layer.IsFullyConnected)
            {
                long wCount = (long)layer.InputDim * layer.OutputDim;
                activeConns += wCount;
                v1Bytes += 9 + wCount * 4 + layer.OutputDim * 4;
                mlpCsrUshortBytes += wCount * 4 + layer.OutputDim * 4;
            }
            else
            {
                int ac = layer.ActiveConnectionCount;
                activeConns += ac;
                v1Bytes += 9 + 4 + (long)ac * 8 + (long)ac * 4 + layer.OutputDim * 4;
                mlpCsrUshortBytes += (long)(layer.OutputDim + 1) * 4 + (long)ac * 2 + (long)ac * 4 + layer.OutputDim * 4;
            }
        }

        string tmpF32 = Path.Combine(Path.GetTempPath(), $"103k_size_f32_{Guid.NewGuid():N}.103k");
        string tmpI8 = Path.Combine(Path.GetTempPath(), $"103k_size_i8_{Guid.NewGuid():N}.103k");
        long v2F32Bytes, v2I8Bytes;
        try
        {
            NeuromorphicModelPersistence.SaveBinary(net10, tmpF32, quantizeInt8: false);
            NeuromorphicModelPersistence.SaveBinary(net10, tmpI8, quantizeInt8: true);
            v2F32Bytes = new FileInfo(tmpF32).Length;
            v2I8Bytes = new FileInfo(tmpI8).Length;
        }
        finally
        {
            if (File.Exists(tmpF32)) File.Delete(tmpF32);
            if (File.Exists(tmpI8)) File.Delete(tmpI8);
        }

        Console.WriteLine($"### Model Size: Large 784-256-128-10 @ 10% density (ActiveConns={activeConns}, Biases={outBiasCount})");
        Console.WriteLine("| Format | Bytes | KB (1024) | Notes |");
        Console.WriteLine("|---|---:|---:|---|");
        Console.WriteLine($"| `.103k` v1 (int32 Src/Dst pairs, float32) | {v1Bytes} | {v1Bytes / 1024.0:F2} | Legacy pair-list format |");
        Console.WriteLine($"| `.103k` v2 (CSR ushort ColIdx, float32) | {v2F32Bytes} | {v2F32Bytes / 1024.0:F2} | Includes 60B header + layer metadata |");
        Console.WriteLine($"| `.103k` v2 (CSR ushort ColIdx, int8) | {v2I8Bytes} | {v2I8Bytes / 1024.0:F2} | Quantized int8 weights + per-layer scale |");
        Console.WriteLine($"| CSR MLP raw payload (ushort ColIdx, float32) | {mlpCsrUshortBytes} | {mlpCsrUshortBytes / 1024.0:F2} | Same CSR accounting without file header |");
        Console.WriteLine();

        // 2. PredictBatch Scaling across B = 1, 8, 16, 64, 256 (80% sparse input)
        var mapsDense = BuildMaps(sizes, 1.0f, seed: 103);
        var maps30 = BuildMaps(sizes, 0.30f, seed: 103);
        using var netHybrid = new NeuromorphicFeedforwardNetwork(mapsDense, new CognitiveConfig { ExecutionMode = NeuromorphicExecutionMode.Hybrid }, seed: 103);
        using var netStrict30 = new NeuromorphicFeedforwardNetwork(maps30, new CognitiveConfig { ExecutionMode = NeuromorphicExecutionMode.StrictSpiking }, seed: 103);
        var mlpDense = new SimdMlpBaseline(mapsDense, seed: 103);
        var mlpCsr30 = new SimdMlpBaseline(maps30, seed: 103);

        var rng = new Random(103);
        int[] batchSizes = { 1, 8, 16, 64, 256 };
        Console.WriteLine($"### Batch Inference Latency & Per-Sample Cost (Large 784-256-128-10, 80% sparse input)");
        Console.WriteLine($"| Batch | 103KNN Hybrid Seq (1T) µs/sample | 103KNN Hybrid Batch ({Environment.ProcessorCount}T) µs/sample | 103KNN Strict30 Seq (1T) µs/sample | 103KNN Strict30 Batch ({Environment.ProcessorCount}T) µs/sample | SIMD MLP (1T) µs/sample | CSR MLP 30% (1T) µs/sample |");
        Console.WriteLine("|---:|---:|---:|---:|---:|---:|---:|");

        foreach (int b in batchSizes)
        {
            var inputs = new float[b][];
            var dests = new float[b][];
            for (int i = 0; i < b; i++)
            {
                inputs[i] = new float[784];
                dests[i] = new float[10];
                for (int d = 0; d < 784; d++)
                    inputs[i][d] = rng.NextDouble() >= 0.80 ? (float)rng.NextDouble() : 0f;
            }

            double hybSeq = MeasureBatchPerSample(b, () => netHybrid.PredictBatch(inputs, dests, maxDegreeOfParallelism: 1));
            double hybPar = MeasureBatchPerSample(b, () => netHybrid.PredictBatch(inputs, dests, maxDegreeOfParallelism: -1));
            double strSeq = MeasureBatchPerSample(b, () => netStrict30.PredictBatch(inputs, dests, maxDegreeOfParallelism: 1));
            double strPar = MeasureBatchPerSample(b, () => netStrict30.PredictBatch(inputs, dests, maxDegreeOfParallelism: -1));
            double mlpD = MeasureBatchPerSample(b, () =>
            {
                for (int i = 0; i < b; i++) _ = mlpDense.Predict(inputs[i]);
            });
            double mlpC = MeasureBatchPerSample(b, () =>
            {
                for (int i = 0; i < b; i++) _ = mlpCsr30.Predict(inputs[i]);
            });

            Console.WriteLine($"| {b} | {hybSeq:F2} | {hybPar:F2} | {strSeq:F2} | {strPar:F2} | {mlpD:F2} | {mlpC:F2} |");
        }
        Console.WriteLine();
    }

    private static double MeasureBatchPerSample(int batchSize, Action action)
    {
        for (int w = 0; w < 20; w++) action();
        const int iters = 150;
        var times = new double[iters];
        for (int i = 0; i < iters; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            action();
            long t1 = Stopwatch.GetTimestamp();
            times[i] = ((t1 - t0) * 1_000_000.0 / Stopwatch.Frequency) / batchSize;
        }
        Array.Sort(times);
        return times[iters / 2];
    }
}
