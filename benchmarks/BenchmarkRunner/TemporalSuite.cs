using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Recurrent;
using _103KNN.Neuromorphic.Reservoir;
using _103KNN.Neuromorphic.Training;

namespace BenchmarkRunnerApp;

internal static class TemporalSuite
{
    private static readonly int[] Seeds = { 103, 206, 309 };

    public static void Run()
    {
        Console.WriteLine("=== Temporal Validation Suite (Real Generated Series + Baselines, 3 Seeds) ===");
        Console.WriteLine($"CPU logical processors: {Environment.ProcessorCount}");
        Console.WriteLine();

        RunSeriesBenchmark(
            "Mackey-Glass (tau=17, Euler dt=1, a=0.2, b=0.1, n=10, 1-step ahead)",
            GenerateMackeyGlass(totalSteps: 2500, burnIn: 500),
            trainLen: 1500, valLen: 400, testLen: 600, washout: 50);

        RunSeriesBenchmark(
            "NARMA-10 (real 10th-order recurrence, u~U(0,0.5), 1-step ahead)",
            GenerateNarma10(totalSteps: 2500, burnIn: 100, seed: 777),
            trainLen: 1500, valLen: 400, testLen: 600, washout: 50);

        RunDelayedXorBenchmark(delay: 4);
        RunDelayedXorBenchmark(delay: 14);
    }

    private static void RunSeriesBenchmark(
        string title,
        (float[][] X, float[][] Y) series,
        int trainLen,
        int valLen,
        int testLen,
        int washout)
    {
        // Temporal split: Train | Val | Test (no shuffling, no test leakage)
        var rawTrX = series.X[..trainLen];
        var rawTrY = series.Y[..trainLen];
        var rawVaX = series.X[trainLen..(trainLen + valLen)];
        var rawVaY = series.Y[trainLen..(trainLen + valLen)];
        var rawTeX = series.X[(trainLen + valLen)..(trainLen + valLen + testLen)];
        var rawTeY = series.Y[(trainLen + valLen)..(trainLen + valLen + testLen)];

        // Min-Max normalization fitted strictly on Train
        float minX = rawTrX.Min(v => v[0]), maxX = rawTrX.Max(v => v[0]);
        float minY = rawTrY.Min(v => v[0]), maxY = rawTrY.Max(v => v[0]);
        float spanX = MathF.Max(maxX - minX, 1e-6f);
        float spanY = MathF.Max(maxY - minY, 1e-6f);

        float[][] NormX(float[][] src) => src.Select(v => new[] { Math.Clamp((v[0] - minX) / spanX, 0f, 1f) }).ToArray();
        float[][] NormY(float[][] src) => src.Select(v => new[] { Math.Clamp((v[0] - minY) / spanY, 0f, 1f) }).ToArray();

        var trX = NormX(rawTrX); var trY = NormY(rawTrY);
        var vaX = NormX(rawVaX); var vaY = NormY(rawVaY);
        var teX = NormX(rawTeX); var teY = NormY(rawTeY);

        // Baselines (evaluated after washout on Test)
        double testStd = Std(teY.Skip(washout).Select(v => (double)v[0]).ToArray());
        double persistMse = EvalPersistenceMse(teY, washout);
        double persistNrmse = Math.Sqrt(persistMse) / Math.Max(testStd, 1e-9);

        double trainMean = trY.Skip(washout).Average(v => (double)v[0]);
        double meanMse = EvalConstantMse(teY, trainMean, washout);
        double meanNrmse = Math.Sqrt(meanMse) / Math.Max(testStd, 1e-9);

        // Static MLP baseline (1-32-1, no temporal memory)
        var mlpMses = new List<double>();
        var mlpTimes = new List<double>();
        double mlpStepUs = 0;
        var mlpMaps = new List<NeuromorphicLayerMap> { new(1, 32), new(32, 1) };
        foreach (int seed in Seeds)
        {
            var mlp = new SimdMlpBaseline(mlpMaps, seed);
            var sw = Stopwatch.StartNew();
            for (int ep = 0; ep < 30; ep++)
                mlp.TrainBatch(trX, trY, 0.01f);
            sw.Stop();
            mlpTimes.Add(sw.Elapsed.TotalMilliseconds);
            var preds = teX.Select(x => mlp.Predict(x)).ToArray();
            mlpMses.Add(EvalMseAfterWashout(preds, teY, washout));
            if (seed == Seeds[0]) mlpStepUs = MeasureStepMedian(x => mlp.Predict(x), teX);
        }

        // NeuromorphicReservoir: tune on Validation
        float[] lambdas = { 1e-2f, 1e-3f, 1e-4f };
        float[] leaks = { 0.2f, 0.4f, 0.7f };
        float[] radii = { 0.8f, 0.95f };
        float[] scalings = { 0.5f, 1.0f };

        float bestLam = 1e-3f, bestLeak = 0.4f, bestRad = 0.9f, bestScale = 1.0f;
        double bestValMse = double.MaxValue;
        foreach (float lam in lambdas)
        foreach (float leak in leaks)
        foreach (float rad in radii)
        foreach (float sc in scalings)
        {
            using var res = new NeuromorphicReservoirNetwork(1, 100, 1, seed: Seeds[0], spectralRadius: rad, sparsity: 0.1f, inputScaling: sc, leakingRate: leak);
            res.TrainReadout(trX, trY, ridgeLambda: lam);
            res.ResetState();
            var vaPreds = res.ProcessSequence(vaX);
            double vm = EvalMseAfterWashout(vaPreds, vaY, washout);
            if (vm < bestValMse)
            {
                bestValMse = vm;
                bestLam = lam; bestLeak = leak; bestRad = rad; bestScale = sc;
            }
        }

        var resMses = new List<double>();
        var resTimes = new List<double>();
        double resStepUs = 0;
        foreach (int seed in Seeds)
        {
            using var res = new NeuromorphicReservoirNetwork(1, 100, 1, seed: seed, spectralRadius: bestRad, sparsity: 0.1f, inputScaling: bestScale, leakingRate: bestLeak);
            var sw = Stopwatch.StartNew();
            res.TrainReadout(trX, trY, ridgeLambda: bestLam);
            sw.Stop();
            resTimes.Add(sw.Elapsed.TotalMilliseconds);
            res.ResetState();
            var tePreds = res.ProcessSequence(teX);
            resMses.Add(EvalMseAfterWashout(tePreds, teY, washout));
            if (seed == Seeds[0]) resStepUs = MeasureStepMedian(x => res.Step(x), teX);
        }

        // NeuromorphicRecurrent: tune LR on Validation
        float[] recLrs = { 0.005f, 0.01f };
        float bestRecLr = 0.005f;
        double bestRecVal = double.MaxValue;
        foreach (float lr in recLrs)
        {
            using var rec = new NeuromorphicRecurrentNetwork(1, 32, 1, seed: Seeds[0], recurrenceType: RecurrenceType.Sparse, recurrentSparsity: 0.2f);
            for (int ep = 0; ep < 25; ep++)
                rec.TrainSequence(trX, trY, learningRate: lr, stdpRate: 0f, truncationLength: 20);
            rec.ResetState();
            var vaPreds = rec.ProcessSequence(vaX);
            double vm = EvalMseAfterWashout(vaPreds, vaY, washout);
            if (vm < bestRecVal)
            {
                bestRecVal = vm;
                bestRecLr = lr;
            }
        }

        var recMses = new List<double>();
        var recTimes = new List<double>();
        double recStepUs = 0;
        foreach (int seed in Seeds)
        {
            using var rec = new NeuromorphicRecurrentNetwork(1, 32, 1, seed: seed, recurrenceType: RecurrenceType.Sparse, recurrentSparsity: 0.2f);
            var sw = Stopwatch.StartNew();
            for (int ep = 0; ep < 25; ep++)
                rec.TrainSequence(trX, trY, learningRate: bestRecLr, stdpRate: 0f, truncationLength: 20);
            sw.Stop();
            recTimes.Add(sw.Elapsed.TotalMilliseconds);
            rec.ResetState();
            var tePreds = rec.ProcessSequence(teX);
            recMses.Add(EvalMseAfterWashout(tePreds, teY, washout));
            if (seed == Seeds[0]) recStepUs = MeasureStepMedian(x => rec.Step(x), teX);
        }

        Console.WriteLine($"### {title}");
        Console.WriteLine($"Split: Train={trainLen}, Val={valLen}, Test={testLen}, Washout={washout}, Seeds=3");
        Console.WriteLine($"Tuned Reservoir: R=100, lambda={bestLam:E0}, leak={bestLeak:F1}, rho={bestRad:F2}, inScale={bestScale:F1} | Tuned Recurrent: H=32, lr={bestRecLr}");
        Console.WriteLine("| Architecture | Test MSE (mean ± std) | Test NRMSE (mean ± std) | Train Time (ms) | Step Med (µs) |");
        Console.WriteLine("|---|---|---|---:|---:|");
        Console.WriteLine($"| Baseline: Persistence (y_hat=y_{{t-1}}) | {persistMse:F6} ± 0.000000 | {persistNrmse:F4} ± 0.0000 | 0.0 | - |");
        Console.WriteLine($"| Baseline: Train Mean | {meanMse:F6} ± 0.000000 | {meanNrmse:F4} ± 0.0000 | 0.0 | - |");
        PrintSeriesRow("Baseline: Static SIMD MLP (1-32-1)", mlpMses, testStd, mlpTimes, mlpStepUs);
        PrintSeriesRow("103KNN Reservoir (R=100, Ridge)", resMses, testStd, resTimes, resStepUs);
        PrintSeriesRow("103KNN Recurrent (H=32, BPTT)", recMses, testStd, recTimes, recStepUs);
        Console.WriteLine();
    }

    private static void RunDelayedXorBenchmark(int delay)
    {
        const int seqLen = 120;
        var trSeqs = GenerateDelayedXorSequences(count: 16, seqLen: seqLen, delay: delay, seed: 100 + delay);
        var teSeqs = GenerateDelayedXorSequences(count: 12, seqLen: seqLen, delay: delay, seed: 900 + delay);

        var resAccs = new List<double>();
        var recAccs = new List<double>();
        var resTimes = new List<double>();
        var recTimes = new List<double>();

        // Concatenate sequences for Reservoir Ridge fit with washout per sequence
        var allTrX = trSeqs.SelectMany(s => s.X).ToArray();
        var allTrY = trSeqs.SelectMany(s => s.Y).ToArray();

        foreach (int seed in Seeds)
        {
            using var res = new NeuromorphicReservoirNetwork(1, 128, 1, seed: seed, spectralRadius: 0.90f, sparsity: 0.15f, inputScaling: 1.0f, leakingRate: 0.4f);
            var swRes = Stopwatch.StartNew();
            res.TrainReadout(allTrX, allTrY, ridgeLambda: 1e-2f);
            swRes.Stop();
            resTimes.Add(swRes.Elapsed.TotalMilliseconds);

            int ok = 0, tot = 0;
            foreach (var seq in teSeqs)
            {
                res.ResetState();
                var preds = res.ProcessSequence(seq.X);
                for (int t = delay + 5; t < seqLen; t++)
                {
                    bool predBit = preds[t][0] >= 0.5f;
                    bool trueBit = seq.Y[t][0] >= 0.5f;
                    if (predBit == trueBit) ok++;
                    tot++;
                }
            }
            resAccs.Add(100.0 * ok / tot);

            using var rec = new NeuromorphicRecurrentNetwork(1, 32, 1, seed: seed, recurrenceType: RecurrenceType.Sparse, recurrentSparsity: 0.25f);
            var swRec = Stopwatch.StartNew();
            for (int ep = 0; ep < 15; ep++)
                foreach (var seq in trSeqs)
                    rec.TrainSequence(seq.X, seq.Y, learningRate: 0.01f, stdpRate: 0f, truncationLength: Math.Max(delay + 4, 16));
            swRec.Stop();
            recTimes.Add(swRec.Elapsed.TotalMilliseconds);

            ok = 0; tot = 0;
            foreach (var seq in teSeqs)
            {
                rec.ResetState();
                var preds = rec.ProcessSequence(seq.X);
                for (int t = delay + 5; t < seqLen; t++)
                {
                    bool predBit = preds[t][0] >= 0.5f;
                    bool trueBit = seq.Y[t][0] >= 0.5f;
                    if (predBit == trueBit) ok++;
                    tot++;
                }
            }
            recAccs.Add(100.0 * ok / tot);
        }

        Console.WriteLine($"### Delayed XOR (delay={delay}, seqLen={seqLen}, Train=16, Test=12, Seeds=3)");
        Console.WriteLine("| Architecture | Test Accuracy % (mean ± std) | Train Time (ms) |");
        Console.WriteLine("|---|---|---:|");
        Console.WriteLine($"| 103KNN Reservoir (R=128, Ridge) | {Mean(resAccs):F2}% ± {Std(resAccs):F2}% | {Mean(resTimes):F1} |");
        Console.WriteLine($"| 103KNN Recurrent (H=32, BPTT) | {Mean(recAccs):F2}% ± {Std(recAccs):F2}% | {Mean(recTimes):F1} |");
        Console.WriteLine();
    }

    private static (float[][] X, float[][] Y) GenerateMackeyGlass(int totalSteps, int burnIn)
    {
        const int tau = 17;
        const double a = 0.2, b = 0.1, n = 10.0;
        int len = totalSteps + burnIn + tau + 2;
        var x = new double[len];
        for (int i = 0; i <= tau; i++) x[i] = 1.2;
        for (int t = tau; t < len - 1; t++)
        {
            double xt = x[t];
            double xtau = x[t - tau];
            x[t + 1] = xt + (a * xtau / (1.0 + Math.Pow(xtau, n))) - b * xt;
        }
        int start = burnIn + tau;
        var xs = new float[totalSteps][];
        var ys = new float[totalSteps][];
        for (int i = 0; i < totalSteps; i++)
        {
            xs[i] = new[] { (float)x[start + i] };
            ys[i] = new[] { (float)x[start + i + 1] };
        }
        return (xs, ys);
    }

    private static (float[][] X, float[][] Y) GenerateNarma10(int totalSteps, int burnIn, int seed)
    {
        var rng = new Random(seed);
        int len = totalSteps + burnIn + 15;
        var u = new double[len];
        var y = new double[len];
        for (int i = 0; i < len; i++) u[i] = rng.NextDouble() * 0.5;
        for (int t = 10; t < len - 1; t++)
        {
            double sumY = 0;
            for (int i = 0; i < 10; i++) sumY += y[t - i];
            y[t + 1] = 0.3 * y[t] + 0.05 * y[t] * sumY + 1.5 * u[t - 9] * u[t] + 0.1;
        }
        int start = burnIn + 10;
        var xs = new float[totalSteps][];
        var ys = new float[totalSteps][];
        for (int i = 0; i < totalSteps; i++)
        {
            xs[i] = new[] { (float)u[start + i] };
            ys[i] = new[] { (float)y[start + i + 1] };
        }
        return (xs, ys);
    }

    private static List<(float[][] X, float[][] Y)> GenerateDelayedXorSequences(int count, int seqLen, int delay, int seed)
    {
        var rng = new Random(seed);
        var list = new List<(float[][] X, float[][] Y)>(count);
        for (int s = 0; s < count; s++)
        {
            var bits = new int[seqLen];
            var xs = new float[seqLen][];
            var ys = new float[seqLen][];
            for (int t = 0; t < seqLen; t++)
            {
                bits[t] = rng.Next(2);
                xs[t] = new[] { (float)bits[t] };
                int target = t >= delay ? (bits[t] ^ bits[t - delay]) : 0;
                ys[t] = new[] { (float)target };
            }
            list.Add((xs, ys));
        }
        return list;
    }

    private static void PrintSeriesRow(string name, List<double> mses, double testStd, List<double> times, double stepUs)
    {
        var nrmses = mses.Select(m => Math.Sqrt(m) / Math.Max(testStd, 1e-9)).ToList();
        Console.WriteLine($"| {name} | {Mean(mses):F6} ± {Std(mses):F6} | {Mean(nrmses):F4} ± {Std(nrmses):F4} | {Mean(times):F1} | {stepUs:F2} |");
    }

    private static double EvalMseAfterWashout(float[][] preds, float[][] targets, int washout)
    {
        double sq = 0;
        int count = 0;
        for (int i = washout; i < preds.Length; i++)
        {
            double e = preds[i][0] - targets[i][0];
            sq += e * e;
            count++;
        }
        return sq / Math.Max(count, 1);
    }

    private static double EvalPersistenceMse(float[][] targets, int washout)
    {
        double sq = 0;
        int count = 0;
        for (int i = Math.Max(washout, 1); i < targets.Length; i++)
        {
            double e = targets[i - 1][0] - targets[i][0];
            sq += e * e;
            count++;
        }
        return sq / Math.Max(count, 1);
    }

    private static double EvalConstantMse(float[][] targets, double c, int washout)
    {
        double sq = 0;
        int count = 0;
        for (int i = washout; i < targets.Length; i++)
        {
            double e = c - targets[i][0];
            sq += e * e;
            count++;
        }
        return sq / Math.Max(count, 1);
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

    private static double Mean(IReadOnlyList<double> v) => v.Average();
    private static double Std(IReadOnlyList<double> v)
    {
        if (v.Count <= 1) return 0;
        double m = v.Average();
        return Math.Sqrt(v.Sum(x => (x - m) * (x - m)) / v.Count);
    }
}
