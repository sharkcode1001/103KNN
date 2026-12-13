using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Training;
using Xunit;
using Xunit.Abstractions;

namespace _103KNN.Neuromorphic.Tests;

public class HybridVsStrictGeneralizationTests(ITestOutputHelper output)
{
    private static readonly int[] Seeds = [103, 202, 307, 409, 521];

    private static string FindRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && !Directory.Exists(Path.Combine(dir.FullName, "datasets")))
            dir = dir.Parent;
        return dir?.FullName ?? throw new DirectoryNotFoundException("No se encontró la carpeta datasets/.");
    }

    private static (float[][] Inputs, float[][] Targets) LoadCsv(string path, int inDim, int outDim)
    {
        var inputs = new List<float[]>();
        var targets = new List<float[]>();
        foreach (string rawLine in File.ReadLines(path))
        {
            if (string.IsNullOrWhiteSpace(rawLine)) continue;
            string[] parts = rawLine.Split([',', ';', '\t'], StringSplitOptions.TrimEntries);
            if (parts.Length < inDim + outDim) continue;

            if (!float.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out _))
                continue; // skip header

            var x = new float[inDim];
            var y = new float[outDim];
            bool ok = true;
            for (int i = 0; i < inDim; i++)
                if (!float.TryParse(parts[i], NumberStyles.Float, CultureInfo.InvariantCulture, out x[i])) { ok = false; break; }
            for (int k = 0; k < outDim && ok; k++)
                if (!float.TryParse(parts[inDim + k], NumberStyles.Float, CultureInfo.InvariantCulture, out y[k])) { ok = false; break; }

            if (ok)
            {
                inputs.Add(x);
                targets.Add(y);
            }
        }
        return (inputs.ToArray(), targets.ToArray());
    }

    private static (float[] Min, float[] Max) ComputeMinMax(float[][] data, int dim)
    {
        var min = new float[dim];
        var max = new float[dim];
        Array.Fill(min, float.PositiveInfinity);
        Array.Fill(max, float.NegativeInfinity);

        foreach (var row in data)
        {
            for (int i = 0; i < dim; i++)
            {
                if (row[i] < min[i]) min[i] = row[i];
                if (row[i] > max[i]) max[i] = row[i];
            }
        }
        return (min, max);
    }

    private static float[][] Normalize(float[][] data, float[] min, float[] max)
    {
        var res = new float[data.Length][];
        for (int r = 0; r < data.Length; r++)
        {
            var row = new float[min.Length];
            for (int i = 0; i < min.Length; i++)
            {
                float range = max[i] - min[i];
                row[i] = range == 0f ? 0f : (data[r][i] - min[i]) / range;
            }
            res[r] = row;
        }
        return res;
    }

    private static float EvaluateNormalizedMse(NeuromorphicTrainableNetwork net, float[][] x, float[][] y)
    {
        double sq = 0;
        int outDim = y[0].Length;
        for (int i = 0; i < x.Length; i++)
        {
            float[] pred = net.Predict(x[i]);
            for (int k = 0; k < outDim; k++)
            {
                double e = pred[k] - y[i][k];
                sq += e * e;
            }
        }
        return (float)(sq / (x.Length * outDim));
    }

    private sealed record RunResult(
        int Seed, int BestEpoch,
        double TrainMse, double ValMse, double TestMse, double TestMaeOrig, double GenGap,
        double LifFired, double PropagatedEvents, double SynapticOps,
        double TrainTotalMs, double MsPerEpoch,
        double InferMeanUs, double InferP50Us, double InferP95Us);

    private static RunResult RunSingle(
        NeuromorphicLayerMap[] topology,
        CognitiveConfig config,
        float[][] rawX, float[][] rawY,
        int seed, int maxEpochs, int inferRepeats)
    {
        int n = rawX.Length;
        int inDim = rawX[0].Length;
        int outDim = rawY[0].Length;

        // Deterministic 70 / 15 / 15 split per seed
        var splitRng = new Random(seed);
        int[] perm = Enumerable.Range(0, n).OrderBy(_ => splitRng.Next()).ToArray();
        int nTrain = (int)(n * 0.70);
        int nVal = (int)(n * 0.15);

        var trainRawX = perm.Take(nTrain).Select(i => rawX[i]).ToArray();
        var trainRawY = perm.Take(nTrain).Select(i => rawY[i]).ToArray();
        var valRawX = perm.Skip(nTrain).Take(nVal).Select(i => rawX[i]).ToArray();
        var valRawY = perm.Skip(nTrain).Take(nVal).Select(i => rawY[i]).ToArray();
        var testRawX = perm.Skip(nTrain + nVal).Select(i => rawX[i]).ToArray();
        var testRawY = perm.Skip(nTrain + nVal).Select(i => rawY[i]).ToArray();

        // Min-Max strictly on Train (70%) -> zero data leakage
        var (minIn, maxIn) = ComputeMinMax(trainRawX, inDim);
        var (minOut, maxOut) = ComputeMinMax(trainRawY, outDim);

        var trainX = Normalize(trainRawX, minIn, maxIn);
        var trainY = Normalize(trainRawY, minOut, maxOut);
        var valX = Normalize(valRawX, minIn, maxIn);
        var valY = Normalize(valRawY, minOut, maxOut);
        var testX = Normalize(testRawX, minIn, maxIn);
        var testY = Normalize(testRawY, minOut, maxOut);

        var net = new NeuromorphicTrainableNetwork(topology, config, seed: seed);
        var batchRng = new Random(seed);
        const int batchSize = 64;

        float bestValMse = float.PositiveInfinity;
        int bestEpoch = 0;
        var bestWeights = net.Layers.Select(l => (float[])l.Weights.Clone()).ToArray();
        var bestBiases = net.Layers.Select(l => (float[])l.Biases.Clone()).ToArray();

        var swTrain = Stopwatch.StartNew();
        for (int ep = 1; ep <= maxEpochs; ep++)
        {
            int[] idx = Enumerable.Range(0, trainX.Length).OrderBy(_ => batchRng.Next()).ToArray();
            for (int start = 0; start < trainX.Length; start += batchSize)
            {
                int len = Math.Min(batchSize, trainX.Length - start);
                var bx = new float[len][];
                var by = new float[len][];
                for (int b = 0; b < len; b++)
                {
                    bx[b] = trainX[idx[start + b]];
                    by[b] = trainY[idx[start + b]];
                }
                net.TrainStep(bx, by, learningRate: 0.005f, stdpRate: 0.002f);
            }

            if (ep % 5 == 0 || ep == maxEpochs)
            {
                float valMse = EvaluateNormalizedMse(net, valX, valY);
                if (valMse < bestValMse)
                {
                    bestValMse = valMse;
                    bestEpoch = ep;
                    for (int l = 0; l < net.Layers.Count; l++)
                    {
                        Array.Copy(net.Layers[l].Weights, bestWeights[l], bestWeights[l].Length);
                        Array.Copy(net.Layers[l].Biases, bestBiases[l], bestBiases[l].Length);
                    }
                }
            }
        }
        swTrain.Stop();

        // Restore best validation checkpoint for final Train/Val/Test evaluation
        for (int l = 0; l < net.Layers.Count; l++)
        {
            Array.Copy(bestWeights[l], net.Layers[l].Weights, bestWeights[l].Length);
            Array.Copy(bestBiases[l], net.Layers[l].Biases, bestBiases[l].Length);
        }

        double finalTrainMse = EvaluateNormalizedMse(net, trainX, trainY);
        double finalValMse = EvaluateNormalizedMse(net, valX, valY);

        // Warmup
        for (int w = 0; w < 50; w++)
            net.Predict(testX[w % testX.Length]);

        double sqTest = 0, maeOrig = 0;
        double lifSum = 0, evSum = 0, synSum = 0;
        for (int i = 0; i < testX.Length; i++)
        {
            float[] pred = net.Predict(testX[i], out var m);
            lifSum += m.LifFiredCount;
            evSum += m.PropagatedEventCount;
            synSum += m.SynapticOpsCount;

            for (int k = 0; k < outDim; k++)
            {
                double e = pred[k] - testY[i][k];
                sqTest += e * e;

                float range = maxOut[k] - minOut[k];
                double predOrig = pred[k] * range + minOut[k];
                maeOrig += Math.Abs(predOrig - testRawY[i][k]);
            }
        }
        double finalTestMse = sqTest / (testX.Length * outDim);
        double finalTestMaeOrig = maeOrig / (testX.Length * outDim);

        // Repeated pure inference latency measurement
        var latUs = new List<double>(testX.Length * inferRepeats);
        for (int r = 0; r < inferRepeats; r++)
        {
            for (int i = 0; i < testX.Length; i++)
            {
                long t0 = Stopwatch.GetTimestamp();
                net.Predict(testX[i]);
                long t1 = Stopwatch.GetTimestamp();
                latUs.Add((t1 - t0) * 1_000_000.0 / Stopwatch.Frequency);
            }
        }
        latUs.Sort();
        double inferMean = latUs.Average();
        double inferP50 = latUs[latUs.Count / 2];
        double inferP95 = latUs[(int)(latUs.Count * 0.95)];

        return new RunResult(
            Seed: seed, BestEpoch: bestEpoch,
            TrainMse: finalTrainMse, ValMse: finalValMse, TestMse: finalTestMse,
            TestMaeOrig: finalTestMaeOrig, GenGap: finalTestMse - finalTrainMse,
            LifFired: lifSum / testX.Length,
            PropagatedEvents: evSum / testX.Length,
            SynapticOps: synSum / testX.Length,
            TrainTotalMs: swTrain.Elapsed.TotalMilliseconds,
            MsPerEpoch: swTrain.Elapsed.TotalMilliseconds / maxEpochs,
            InferMeanUs: inferMean, InferP50Us: inferP50, InferP95Us: inferP95);
    }

    private static (double Mean, double Std) MeanStd(IEnumerable<double> vals)
    {
        var arr = vals.ToArray();
        double m = arr.Average();
        double s = Math.Sqrt(arr.Average(v => (v - m) * (v - m)));
        return (m, s);
    }

    [Fact]
    [Trait("Category", "Slow")]
    public void ExecuteGeneralizationProtocol_HybridVsStrictSpiking_ThreeRealDatasets()
    {
        string root = FindRepoRoot();
        var datasets = new (string Label, string File, int InDim, int OutDim, int Epochs, int InferRepeats)[]
        {
            ("ENB2012 (768, 8-32-16-2)", "ENB2012_data 8 in 2 out.csv", 8, 2, 300, 20),
            ("Concrete (1030, 8-32-16-1)", "Concrete Compressive Strength 8 in 1 out.csv", 8, 1, 300, 20),
            ("Housing (20433, 8-32-16-1)", "housing 8 in 1 out.csv", 8, 1, 200, 5)
        };

        foreach (var ds in datasets)
        {
            string path = Path.Combine(root, "datasets", ds.File);
            var (rawX, rawY) = LoadCsv(path, ds.InDim, ds.OutDim);
            NeuromorphicLayerMap[] topo() => [new(ds.InDim, 32), new(32, 16), new(16, ds.OutDim)];
            int totalConnections = ds.InDim * 32 + 32 * 16 + 16 * ds.OutDim;

            foreach (var mode in new[] { NeuromorphicExecutionMode.Hybrid, NeuromorphicExecutionMode.StrictSpiking })
            {
                var cfg = new CognitiveConfig
                {
                    BaseThreshold = 0.25f,
                    MembraneDecay = 0.90f,
                    ThresholdDecay = 0.95f,
                    ThresholdAdaptationRate = 0.02f,
                    LateralInhibitionFactor = 0.05f,
                    TimeWindow = 1.0f,
                    ExecutionMode = mode,
                    EncodingMode = TimeToFirstSpikeMode.PerSampleRelative
                };

                var runs = new List<RunResult>(Seeds.Length);
                foreach (int seed in Seeds)
                {
                    var r = RunSingle(topo(), cfg, rawX, rawY, seed, ds.Epochs, ds.InferRepeats);
                    runs.Add(r);
                    output.WriteLine(
                        $"SEED | {ds.Label} | {mode} | s={r.Seed} | bestEp={r.BestEpoch} | " +
                        $"Train={r.TrainMse:F6} | Val={r.ValMse:F6} | Test={r.TestMse:F6} | Gap={r.GenGap:+0.000000;-0.000000} | " +
                        $"MAE_orig={r.TestMaeOrig:F4} | LIF={r.LifFired:F1} | Ev={r.PropagatedEvents:F1} | " +
                        $"Syn={r.SynapticOps:F1}/{totalConnections} ({100.0 * r.SynapticOps / totalConnections:F1}%) | " +
                        $"TrainMs={r.TrainTotalMs:F1} ({r.MsPerEpoch:F2}/ep) | InferMean={r.InferMeanUs:F2}us p50={r.InferP50Us:F2}us p95={r.InferP95Us:F2}us");
                }

                var (trM, trS) = MeanStd(runs.Select(x => x.TrainMse));
                var (vaM, vaS) = MeanStd(runs.Select(x => x.ValMse));
                var (teM, teS) = MeanStd(runs.Select(x => x.TestMse));
                var (gpM, gpS) = MeanStd(runs.Select(x => x.GenGap));
                var (maM, maS) = MeanStd(runs.Select(x => x.TestMaeOrig));
                var (epM, epS) = MeanStd(runs.Select(x => (double)x.BestEpoch));
                var (liM, liS) = MeanStd(runs.Select(x => x.LifFired));
                var (evM, evS) = MeanStd(runs.Select(x => x.PropagatedEvents));
                var (syM, syS) = MeanStd(runs.Select(x => x.SynapticOps));
                var (tmM, tmS) = MeanStd(runs.Select(x => x.TrainTotalMs));
                var (meM, meS) = MeanStd(runs.Select(x => x.MsPerEpoch));
                var (imM, imS) = MeanStd(runs.Select(x => x.InferMeanUs));
                var (p5M, p5S) = MeanStd(runs.Select(x => x.InferP50Us));
                var (p9M, p9S) = MeanStd(runs.Select(x => x.InferP95Us));

                output.WriteLine(
                    $"SUMMARY | {ds.Label} | {mode} | BestEp={epM:F1}±{epS:F1} | " +
                    $"Train={trM:F6}±{trS:F6} | Val={vaM:F6}±{vaS:F6} | Test={teM:F6}±{teS:F6} | Gap={gpM:+0.000000;-0.000000}±{gpS:F6} | " +
                    $"MAE_orig={maM:F4}±{maS:F4} | LIF={liM:F1}±{liS:F1} | Ev={evM:F1}±{evS:F1} | " +
                    $"Syn={syM:F1}±{syS:F1}/{totalConnections} ({100.0 * syM / totalConnections:F1}%) | " +
                    $"TrainMs={tmM:F1}±{tmS:F1} ({meM:F2}±{meS:F2} ms/ep) | " +
                    $"InferMean={imM:F2}±{imS:F2}us p50={p5M:F2}±{p5S:F2}us p95={p9M:F2}±{p9S:F2}us");

                Assert.True(double.IsFinite(teM));
            }
        }
    }
}
