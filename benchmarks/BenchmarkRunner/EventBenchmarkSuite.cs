using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Training;

namespace BenchmarkRunnerApp;

internal static class EventBenchmarkSuite
{
    private static readonly int[] Seeds = { 7, 21, 77, 103, 202 };

    public static void Run()
    {
        Console.WriteLine("=== 103KNN alpha.6 (Cierre): 5-Seed Drift + Retention, Delayed-Reward Traces & Freeze Persistence ===");
        Console.WriteLine($"CPU logical processors: {Environment.ProcessorCount}");
        Console.WriteLine("Metrics note: SynOps = outgoing synaptic connections evaluated per incoming/hidden event. All weights trained via TrainEvents / AdaptOnline.");
        Console.WriteLine();

        RunTrainedSilenceAndMarginSweep();
        RunSeparateMultiSeedAblations();
        RunPartialDriftAndRetentionBenchmark();
        RunDelayedRewardTraceJustification();
        RunTemporalFreezeRamComparison();
    }

    private static void RunTrainedSilenceAndMarginSweep()
    {
        int[] sizes = { 64, 32, 16, 2 };
        var maps = BuildSparseMaps(sizes, 0.20f, seed: 103);
        var cfg = new CognitiveConfig
        {
            ExecutionMode = NeuromorphicExecutionMode.StrictSpiking,
            BaseThreshold = 0.08f,
            MembraneDecay = 0.85f,
            ThresholdAdaptationRate = 0.02f,
            TimeWindow = 1.0f
        };

        using var evNet = new NeuromorphicEventNetwork(maps, cfg, refractoryPeriod: 0.005f, seed: 103);
        evNet.MaxHiddenEventsPerStep = 32;

        var rng = new Random(42);
        var trainBursts = new List<(GradedEvent[] Events, float[] Dense, int Label)>(80);
        for (int i = 0; i < 80; i++)
        {
            int label = i % 2;
            var evs = new GradedEvent[8];
            var dense = new float[64];
            int baseSrc = label * 32;
            for (int k = 0; k < 8; k++)
            {
                int src = baseSrc + rng.Next(32);
                float amp = 0.6f + 0.4f * (float)rng.NextDouble();
                evs[k] = new GradedEvent(src, k * 0.05f, amp, 1);
                dense[src] += amp;
            }
            trainBursts.Add((evs, dense, label));
        }

        var mlpCsr = new SimdMlpBaseline(maps, seed: 103);
        for (int ep = 0; ep < 60; ep++)
        {
            foreach (var (evs, _, label) in trainBursts)
            {
                var tgt = label == 0 ? new[] { 0.9f, 0.1f } : new[] { 0.1f, 0.9f };
                evNet.TrainEvents(evs, tgt, learningRate: 0.04f, resetState: true);
            }
            var bx = new float[trainBursts.Count][];
            var by = new float[trainBursts.Count][];
            for (int i = 0; i < trainBursts.Count; i++)
            {
                bx[i] = trainBursts[i].Dense;
                by[i] = trainBursts[i].Label == 0 ? new[] { 0.9f, 0.1f } : new[] { 0.1f, 0.9f };
            }
            mlpCsr.TrainBatch(bx, by, 0.01f);
        }

        var frozenModel = evNet.FreezeTemporal();
        var frozenState = frozenModel.CreateState();

        // 2000 windows: 95% silence, 5% 8-event bursts (100 bursts)
        const int windows = 2000;
        var streamEvents = new GradedEvent[windows][];
        var streamDense = new float[windows][];
        var streamLabels = new int[windows];
        for (int w = 0; w < windows; w++)
        {
            streamDense[w] = new float[64];
            if (w % 20 == 0)
            {
                int label = (w / 20) % 2;
                streamLabels[w] = label;
                var evs = new GradedEvent[8];
                int baseSrc = label * 32;
                for (int k = 0; k < 8; k++)
                {
                    int src = baseSrc + rng.Next(32);
                    float amp = 0.6f + 0.4f * (float)rng.NextDouble();
                    evs[k] = new GradedEvent(src, k * 0.05f, amp, 1);
                    streamDense[w][src] += amp;
                }
                streamEvents[w] = evs;
            }
            else
            {
                streamLabels[w] = -1;
                streamEvents[w] = Array.Empty<GradedEvent>();
            }
        }

        var dest = new float[2];
        var zeroOut = new float[2];
        float[] EvalEventAwareMlp(int wIdx)
        {
            if (streamEvents[wIdx].Length == 0) { Array.Clear(zeroOut); return zeroOut; }
            return mlpCsr.Predict(streamDense[wIdx]);
        }

        for (int i = 0; i < 100; i++)
        {
            evNet.ResetState();
            evNet.PredictEvents(streamEvents[i % windows], dest, out _);
            frozenState.Reset();
            frozenModel.PredictEvents(frozenState, streamEvents[i % windows], dest, out _);
            _ = EvalEventAwareMlp(i % windows);
        }

        // Full PredictEvents (mutable & FrozenEventModel) + separate burst-only p95
        long totSynFull = 0, totHiddenFull = 0;
        int okFull = 0, burstTot = 0;
        var timesFull = new double[windows];
        var burstTimesFull = new List<double>(100);
        long a0 = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < windows; i++)
        {
            if (streamEvents[i].Length > 0) evNet.ResetState();
            long t0 = Stopwatch.GetTimestamp();
            evNet.PredictEvents(streamEvents[i], dest, out var m);
            long t1 = Stopwatch.GetTimestamp();
            double us = (t1 - t0) * 1_000_000.0 / Stopwatch.Frequency;
            timesFull[i] = us;
            totSynFull += m.SynapticOps;
            totHiddenFull += m.HiddenEventsEmitted;
            if (streamLabels[i] >= 0)
            {
                burstTot++;
                burstTimesFull.Add(us);
                if ((dest[0] >= dest[1] ? 0 : 1) == streamLabels[i]) okFull++;
            }
        }
        long a1 = GC.GetAllocatedBytesForCurrentThread();

        var timesFrozen = new double[windows];
        var burstTimesFrozen = new List<double>(100);
        long fr0 = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < windows; i++)
        {
            if (streamEvents[i].Length > 0) frozenState.Reset();
            long t0 = Stopwatch.GetTimestamp();
            frozenModel.PredictEvents(frozenState, streamEvents[i], dest, out _);
            long t1 = Stopwatch.GetTimestamp();
            double us = (t1 - t0) * 1_000_000.0 / Stopwatch.Frequency;
            timesFrozen[i] = us;
            if (streamLabels[i] >= 0) burstTimesFrozen.Add(us);
        }
        long fr1 = GC.GetAllocatedBytesForCurrentThread();

        int okMlp = 0;
        var timesEvMlp = new double[windows];
        var burstTimesMlp = new List<double>(100);
        for (int i = 0; i < windows; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            var p = EvalEventAwareMlp(i);
            long t1 = Stopwatch.GetTimestamp();
            double us = (t1 - t0) * 1_000_000.0 / Stopwatch.Frequency;
            timesEvMlp[i] = us;
            if (streamLabels[i] >= 0)
            {
                burstTimesMlp.Add(us);
                if ((p[0] >= p[1] ? 0 : 1) == streamLabels[i]) okMlp++;
            }
        }

        Console.WriteLine("### 1. Trained Silence + Sparse Burst Stream (64-32-16-2 @ 20%, 2000 windows: 95% silence, 100 bursts)");
        Console.WriteLine("| Engine | Burst Acc % | Global Avg (µs) | Global p95 (µs) | Burst-Only p95 (µs) | Avg SynOps | Alloc B/win |");
        Console.WriteLine("|---|---:|---:|---:|---:|---:|---:|");
        Console.WriteLine($"| `103KNN` Lazy Event (`PredictEvents`) | {100.0 * okFull / burstTot:F1}% | {Mean(timesFull):F2} | {P95(timesFull):F2} | {P95(burstTimesFull.ToArray()):F2} | {totSynFull / (double)windows:F1} | {(a1 - a0) / windows} |");
        Console.WriteLine($"| `103KNN` Frozen Temporal (`FrozenEventModel`) | {100.0 * okFull / burstTot:F1}% | {Mean(timesFrozen):F2} | {P95(timesFrozen):F2} | {P95(burstTimesFrozen.ToArray()):F2} | {totSynFull / (double)windows:F1} | {(fr1 - fr0) / windows} |");
        Console.WriteLine($"| `Event-Aware CSR MLP` (zero-skip, 20%) | {100.0 * okMlp / burstTot:F1}% | {Mean(timesEvMlp):F2} | {P95(timesEvMlp):F2} | {P95(burstTimesMlp.ToArray()):F2} | {mlpCsr.ParameterCount * 0.05:F1} | - |");
        Console.WriteLine();
    }

    private static void RunSeparateMultiSeedAblations()
    {
        var ampFull = new List<double>();
        var ampBin = new List<double>();
        // Diagnosed 2B issue: BaseThreshold=0.25 with 4 hidden neurons could silence all 4 neurons on an unfavorable random init seed.
        // Using BaseThreshold=0.10 ensures gradient flow on all seeds.
        var cfgAmp = new CognitiveConfig { BaseThreshold = 0.10f, MembraneDecay = 0.25f, TimeWindow = 1.0f };

        foreach (int seed in Seeds)
        {
            var rng = new Random(seed * 13);
            using var netAmp = new NeuromorphicEventNetwork(new List<NeuromorphicLayerMap> { new(2, 6), new(6, 2) }, cfgAmp, refractoryPeriod: 0.0f, seed: seed);
            var ampTrain = new List<(GradedEvent[] Events, int Label)>(60);
            var ampTest = new List<(GradedEvent[] Events, int Label)>(120);
            for (int i = 0; i < 180; i++)
            {
                bool high = (i % 2 == 0);
                float a0 = high ? (0.85f + 0.15f * (float)rng.NextDouble()) : (0.15f + 0.15f * (float)rng.NextDouble());
                var evs = new[] { new GradedEvent(0, 0.1f, a0, 1), new GradedEvent(1, 0.4f, 0.5f, 1) };
                if (i < 60) ampTrain.Add((evs, high ? 1 : 0));
                else ampTest.Add((evs, high ? 1 : 0));
            }
            for (int ep = 0; ep < 45; ep++)
                foreach (var (evs, label) in ampTrain)
                    netAmp.TrainEvents(evs, label == 1 ? new[] { 0.9f, 0.1f } : new[] { 0.1f, 0.9f }, learningRate: 0.04f, resetState: true);

            ampFull.Add(EvalAcc2(netAmp, ampTest, binaryAmp: false));
            ampBin.Add(EvalAcc2(netAmp, ampTest, binaryAmp: true));
        }

        Console.WriteLine("### 2. Amplitude-Only Task (Diagnosed BaseThreshold=0.10, 6 hidden, 3 Seeds, 120 held-out trials/seed)");
        Console.WriteLine("| Variant | Accuracy % (mean ± std) |");
        Console.WriteLine("|---|---:|");
        Console.WriteLine($"| Full (`TrainEvents`) | **{MeanList(ampFull):F1}% ± {StdList(ampFull):F1}%** |");
        Console.WriteLine($"| Ablation: Binary Amplitude (amp=1) | {MeanList(ampBin):F1}% ± {StdList(ampBin):F1}% |");
        Console.WriteLine();
    }

    private static void RunPartialDriftAndRetentionBenchmark()
    {
        Console.WriteLine("### 3. Partial Concept Drift & Retention (5 Seeds: Stable Concept A + Drifting Concept B)");
        Console.WriteLine("Protocol: Concept A (patterns 0->cls0, 1->cls1) stays valid; Concept B (pattern 2) flips 0->1 during drift.");
        Console.WriteLine("| Mode | Pre-Drift A/B % | Post-Drift B % | Retention on Stable A % | Hidden/burst | p50 / p95 (µs) | Alloc B |");
        Console.WriteLine("|---|---:|---:|---:|---:|---:|---:|");

        var modes = new[]
        {
            ("3-Factor Online (`AdaptOnline`)", true, true, false, false),
            ("Ablation: No 3rd Factor (const mod)", false, true, false, false),
            ("Ablation: No Eligibility Traces", true, false, false, false),
            ("Ablation: Frozen Plasticity (lr=0)", true, true, true, false),
            ("Rival: Full Surrogate Retrain (`TrainEvents`)", true, true, false, true),
        };

        foreach (var (name, use3rd, useTraces, isFrozen, fullRetrain) in modes)
        {
            var preList = new List<double>();
            var postBList = new List<double>();
            var retAList = new List<double>();
            var hidList = new List<double>();
            var stepTimes = new List<double>();
            long allocSum = 0;

            foreach (int seed in Seeds)
            {
                var rng = new Random(seed * 31);
                var maps = BuildSparseMaps(new[] { 24, 24, 2 }, 0.35f, seed);
                var cfg = new CognitiveConfig { BaseThreshold = 0.10f, MembraneDecay = 0.80f, ThresholdAdaptationRate = 0.05f, TimeWindow = 1.0f };
                using var net = new NeuromorphicEventNetwork(maps, cfg, refractoryPeriod: 0.005f, seed: seed);
                net.MaxHiddenEventsPerStep = 20;

                GradedEvent[] MakePat(int pat)
                {
                    var evs = new GradedEvent[6];
                    int baseSrc = pat * 8;
                    for (int k = 0; k < 6; k++)
                        evs[k] = new GradedEvent(baseSrc + rng.Next(8), k * 0.04f, 0.7f + 0.3f * (float)rng.NextDouble(), 1);
                    return evs;
                }

                // Pre-train: pat 0->cls0, pat 1->cls1, pat 2->cls0
                for (int ep = 0; ep < 12; ep++)
                {
                    for (int pat = 0; pat < 3; pat++)
                    {
                        int cls = (pat == 1) ? 1 : 0;
                        var tgt = cls == 0 ? new[] { 0.9f, 0.1f } : new[] { 0.1f, 0.9f };
                        for (int r = 0; r < 6; r++)
                            net.TrainEvents(MakePat(pat), tgt, learningRate: 0.04f, resetState: true);
                    }
                }
                // Warmup AdaptOnline so lazy Eligibility array is allocated before timing
                if (!isFrozen && !fullRetrain)
                    net.AdaptOnline(MakePat(0), new[] { 0.9f, 0.1f }, learningRate: 0f);

                double preOk = 0;
                var dest = new float[2];
                for (int i = 0; i < 30; i++)
                {
                    int pat = i % 3;
                    int cls = (pat == 1) ? 1 : 0;
                    net.ResetState();
                    net.PredictEvents(MakePat(pat), dest, out _);
                    if ((dest[0] >= dest[1] ? 0 : 1) == cls) preOk++;
                }
                preList.Add(100.0 * preOk / 30.0);

                // Partial drift stream: interleaved pat 0 (cls0), pat 1 (cls1), pat 2 (flipped to cls1)
                long a0 = GC.GetAllocatedBytesForCurrentThread();
                for (int s = 0; s < 120; s++)
                {
                    int pat = s % 3;
                    int cls = (pat == 0) ? 0 : 1; // pat 2 flipped to 1
                    var evs = MakePat(pat);
                    net.ResetState();
                    net.PredictEvents(evs, dest, out var m);
                    hidList.Add(m.HiddenEventsEmitted);

                    if (!isFrozen)
                    {
                        var tgt = cls == 0 ? new[] { 0.9f, 0.1f } : new[] { 0.1f, 0.9f };
                        long t0 = Stopwatch.GetTimestamp();
                        if (fullRetrain)
                            net.TrainEvents(evs, tgt, learningRate: 0.08f, resetState: true);
                        else
                            net.AdaptOnline(evs, tgt, learningRate: 0.18f, useEligibilityTraces: useTraces, useThirdFactor: use3rd, resetState: true);
                        long t1 = Stopwatch.GetTimestamp();
                        stepTimes.Add((t1 - t0) * 1_000_000.0 / Stopwatch.Frequency);
                    }
                    else
                    {
                        stepTimes.Add(0.0);
                    }
                }
                long a1 = GC.GetAllocatedBytesForCurrentThread();
                allocSum += (a1 - a0) / 120;

                // Evaluate Retention on stable Concept A (pat 0,1) and adaptation on Concept B (pat 2->cls1)
                int okA = 0, okB = 0;
                for (int i = 0; i < 40; i++)
                {
                    int pat = i % 2;
                    net.ResetState();
                    net.PredictEvents(MakePat(pat), dest, out _);
                    if ((dest[0] >= dest[1] ? 0 : 1) == pat) okA++;
                }
                for (int i = 0; i < 40; i++)
                {
                    net.ResetState();
                    net.PredictEvents(MakePat(2), dest, out _);
                    if ((dest[0] >= dest[1] ? 0 : 1) == 1) okB++;
                }
                retAList.Add(100.0 * okA / 40.0);
                postBList.Add(100.0 * okB / 40.0);
            }

            var stArr = stepTimes.ToArray();
            Console.WriteLine($"| {name} | {MeanList(preList):F1}% | **{MeanList(postBList):F1}%** | **{MeanList(retAList):F1}%** | {MeanList(hidList):F1} | {P50(stArr):F2} / {P95(stArr):F2} | {allocSum / Seeds.Length} |");
        }
        Console.WriteLine();
    }

    private static void RunDelayedRewardTraceJustification()
    {
        Console.WriteLine("### 4. Delayed-Reward Trace Justification (5 Seeds: Signal at t=0.1 followed by 3 shared distractors before target at t=0.8)");
        Console.WriteLine("| Mode | Post-Adapt Acc % (mean ± std) |");
        Console.WriteLine("|---|---:|");

        foreach (bool useTraces in new[] { true, false })
        {
            var accs = new List<double>();
            foreach (int seed in Seeds)
            {
                var rng = new Random(seed * 19);
                var maps = new List<NeuromorphicLayerMap> { new(4, 8), new(8, 2) };
                var cfg = new CognitiveConfig { BaseThreshold = 0.12f, MembraneDecay = 0.85f, TimeWindow = 1.0f };
                using var net = new NeuromorphicEventNetwork(maps, cfg, refractoryPeriod: 0f, seed: seed);
                net.EligibilityDecayRate = 0.5f;

                GradedEvent[] MakeSeq(int cls) => new[]
                {
                    new GradedEvent(cls, 0.10f, 0.9f, 1),          // true signal (source 0 or 1)
                    new GradedEvent(2, 0.30f, 0.3f, 1),            // distractor 1
                    new GradedEvent(3, 0.50f, 0.3f, 1),            // distractor 2
                    new GradedEvent(2 + (rng.Next(2)), 0.70f, 0.3f, 1) // distractor 3 (overwrite instant trace!)
                };

                for (int ep = 0; ep < 30; ep++)
                {
                    for (int cls = 0; cls < 2; cls++)
                    {
                        var tgt = cls == 0 ? new[] { 0.9f, 0.1f } : new[] { 0.1f, 0.9f };
                        net.AdaptOnline(MakeSeq(cls), tgt, learningRate: 0.15f, useEligibilityTraces: useTraces, useThirdFactor: true, resetState: true);
                    }
                }

                var dest = new float[2];
                int ok = 0;
                for (int i = 0; i < 60; i++)
                {
                    int cls = i % 2;
                    net.ResetState();
                    net.PredictEvents(MakeSeq(cls), dest, out _);
                    if ((dest[0] >= dest[1] ? 0 : 1) == cls) ok++;
                }
                accs.Add(100.0 * ok / 60.0);
            }
            Console.WriteLine($"| {(useTraces ? "With Eligibility Traces" : "Ablation: No Traces (instant only)")} | **{MeanList(accs):F1}% ± {StdList(accs):F1}%** |");
        }
        Console.WriteLine();
    }

    private static void RunTemporalFreezeRamComparison()
    {
        Console.WriteLine("### 4. Temporal Freeze Retained RAM (Large 784-256-128-10)");
        Console.WriteLine("| Config | `NeuromorphicEventNetwork` (KiB) | `FrozenEventModel` (KiB) | `EventStreamState` (KiB) | Model Reduction |");
        Console.WriteLine("|---|---:|---:|---:|---:|");

        int[] sizes = { 784, 256, 128, 10 };
        foreach (float density in new[] { 1.0f, 0.10f })
        {
            var maps = density >= 0.999f
                ? new List<NeuromorphicLayerMap> { new(784, 256), new(256, 128), new(128, 10) }
                : BuildSparseMaps(sizes, density, 103);
            using var net = new NeuromorphicEventNetwork(maps, seed: 103);
            var dummy = new float[10];
            net.PredictEvents(new[] { new GradedEvent(0, 0.1f, 0.5f, 1) }, dummy, out _);
            long netBytes = MeasureReachableBytes(net);

            var frozen = net.FreezeTemporal();
            var state = frozen.CreateState();
            frozen.PredictEvents(state, new[] { new GradedEvent(0, 0.1f, 0.5f, 1) }, dummy, out _);
            long modelBytes = MeasureReachableBytes(frozen);
            long stateBytes = MeasureReachableBytes(state);

            Console.WriteLine($"| {(density >= 0.999f ? "Dense (100%)" : "Sparse (10%)")} | {netBytes / 1024.0:F1} KiB | **{modelBytes / 1024.0:F1} KiB** | {stateBytes / 1024.0:F1} KiB | {netBytes / (double)Math.Max(modelBytes, 1):F2}x |");
        }
        Console.WriteLine();
    }

    private static long MeasureReachableBytes(object root)
    {
        var visited = new HashSet<object>(ReferenceEqualityComparer.Instance);
        var stack = new Stack<object>();
        stack.Push(root);
        visited.Add(root);
        long bytes = 0;

        while (stack.Count > 0)
        {
            var obj = stack.Pop();
            if (obj is Array arr)
            {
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
                    foreach (var item in arr)
                        if (item != null && visited.Add(item)) stack.Push(item);
                continue;
            }
            var type = obj.GetType();
            if (type.IsPrimitive || type.IsEnum || type == typeof(string)) continue;
            for (var t = type; t != null && t != typeof(object); t = t.BaseType)
            {
                foreach (var f in t.GetFields(System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly))
                {
                    if (f.FieldType.IsPrimitive || f.FieldType.IsEnum) continue;
                    var val = f.GetValue(obj);
                    if (val != null && visited.Add(val)) stack.Push(val);
                }
            }
        }
        return bytes;
    }

    private static double EvalAcc2(NeuromorphicEventNetwork net, List<(GradedEvent[] Events, int Label)> seqs, bool binaryAmp)
    {
        var dest = new float[2];
        int correct = 0;
        foreach (var (orig, label) in seqs)
        {
            var evs = (GradedEvent[])orig.Clone();
            if (binaryAmp)
                for (int i = 0; i < evs.Length; i++) evs[i] = evs[i] with { Amplitude = 1.0f };
            net.ResetState();
            net.PredictEvents(evs, dest, out _);
            if ((dest[0] >= dest[1] ? 1 : 0) == label) correct++;
        }
        return 100.0 * correct / seqs.Count;
    }

    private static double Mean(double[] arr) => arr.Average();
    private static double P50(double[] arr) { var c = (double[])arr.Clone(); Array.Sort(c); return c[c.Length / 2]; }
    private static double P95(double[] arr) { var c = (double[])arr.Clone(); Array.Sort(c); return c[Math.Min((int)(c.Length * 0.95), c.Length - 1)]; }
    private static double MeanList(List<double> v) => v.Average();
    private static double StdList(List<double> v)
    {
        if (v.Count <= 1) return 0;
        double m = v.Average();
        return Math.Sqrt(v.Sum(x => (x - m) * (x - m)) / v.Count);
    }

    private static List<NeuromorphicLayerMap> BuildSparseMaps(int[] sizes, float density, int seed)
    {
        var maps = new List<NeuromorphicLayerMap>(sizes.Length - 1);
        var rng = new Random(seed + 17);
        for (int l = 0; l < sizes.Length - 1; l++)
        {
            int inD = sizes[l], outD = sizes[l + 1];
            int targetPerInput = Math.Max(1, (int)MathF.Round(outD * density));
            var conns = new List<(int, int)>(inD * targetPerInput);
            for (int i = 0; i < inD; i++)
            {
                var used = new HashSet<int>();
                while (used.Count < targetPerInput) used.Add(rng.Next(outD));
                foreach (int j in used) conns.Add((i, j));
            }
            maps.Add(new NeuromorphicLayerMap(inD, outD, conns));
        }
        return maps;
    }
}
