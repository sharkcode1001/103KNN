using System;
using System.Collections.Generic;
using System.IO;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Training;
using _103KNN.Temporal;
using Xunit;

namespace _103KNN.Neuromorphic.Tests;

public sealed class TemporalMultiTauTests
{
    [Fact]
    public void K1_IsNumericallyEquivalentToCoreEventNetwork()
    {
        float lam = -MathF.Log(0.35f) / 1.0f;
        var rng = new Random(1234);
        var w1OutByIn = new float[32 * 5];
        var w1InByOut = new float[5 * 32];
        for (int src = 0; src < 5; src++)
            for (int dst = 0; dst < 32; dst++)
            {
                float w = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.35);
                w1OutByIn[dst * 5 + src] = w;
                w1InByOut[src * 32 + dst] = w;
            }
        var b1 = new float[32];
        var w2OutByIn = new float[4 * 32];
        var w2InByOut = new float[32 * 4];
        for (int src = 0; src < 32; src++)
            for (int dst = 0; dst < 4; dst++)
            {
                float w = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.25);
                w2OutByIn[dst * 32 + src] = w;
                w2InByOut[src * 4 + dst] = w;
            }
        var b2 = new float[4];

        var cfg = new CognitiveConfig { BaseThreshold = 0.10f, MembraneDecay = 0.35f, ThresholdDecay = 1.0f, ThresholdAdaptationRate = 0.02f, TimeWindow = 1.0f };
        using var core = new NeuromorphicEventNetwork(new List<NeuromorphicLayerMap> { new(5, 32), new(32, 4) }, cfg, refractoryPeriod: 0.005f, seed: 1);
        core.SetDenseWeights(0, w1OutByIn, b1);
        core.SetDenseWeights(1, w2OutByIn, b2);
        core.MaxHiddenEventsPerStep = 32;

        var temp = new TemporalMultiTauNetwork(5, 32, 4, new[] { lam }, outDecayRate: lam, baseThreshold: 0.10f, thresholdAdaptationRate: 0.02f, refractoryPeriod: 0.005f, seed: 1);
        temp.SetWeights(w1InByOut, b1, w2InByOut, b2);
        temp.MaxHiddenEventsPerStep = 32;

        var evs = new[]
        {
            new GradedEvent(0, 0.00f, 0.75f, 1),
            new GradedEvent(2, 0.08f, 0.85f, 1),
            new GradedEvent(3, 0.13f, 0.85f, 1),
            new GradedEvent(4, 0.18f, 0.85f, 1),
        };
        var dCore = new float[4];
        var dTemp = new float[4];
        core.ResetState();
        core.PredictEvents(evs, dCore, out var mCore);
        temp.ResetState();
        temp.PredictEvents(evs, dTemp, out var mTemp);

        Assert.Equal(mCore.HiddenEventsEmitted, mTemp.HiddenEventsEmitted);
        for (int c = 0; c < 4; c++)
        {
            float sigTemp = 1.2f / (1.0f + MathF.Exp(-Math.Clamp(dTemp[c], -20f, 20f))) - 0.1f;
            Assert.InRange(MathF.Abs(dCore[c] - sigTemp), 0f, 1e-5f);
        }
    }

    [Fact]
    public void FreezeAndBinaryPersistence_MatchMutableNetworkExactly()
    {
        var net = new TemporalMultiTauNetwork(5, 16, 4, TemporalMultiTauNetwork.DefaultLambdasK3, seed: 42);
        var evs = new[]
        {
            new GradedEvent(0, 0.00f, 0.50f, 1),
            new GradedEvent(1, 0.08f, 0.85f, 1),
            new GradedEvent(2, 0.13f, 0.85f, 1),
            new GradedEvent(3, 0.18f, 0.85f, 1),
        };
        net.TrainEventsCrossEntropy(evs, targetClass: 2, learningRate: 0.003f);

        var frozen = net.Freeze();
        var state = frozen.CreateState();
        var dMut = new float[4];
        var dFrz = new float[4];
        var dLoad = new float[4];

        net.ResetState();
        net.PredictEvents(evs, dMut, out var mMut);
        state.Reset();
        frozen.PredictEvents(state, evs, dFrz, out var mFrz);

        Assert.Equal(mMut.HiddenEventsEmitted, mFrz.HiddenEventsEmitted);
        Assert.Equal(mMut.SynapticOps, mFrz.SynapticOps);
        for (int c = 0; c < 4; c++) Assert.Equal(dMut[c], dFrz[c]);

        // Silence returns cached output with 0 SynOps
        var dSil = new float[4];
        frozen.PredictEvents(state, ReadOnlySpan<GradedEvent>.Empty, dSil, out var mSil);
        Assert.Equal(0, mSil.SynapticOps);
        Assert.Equal(0, mSil.HiddenEventsEmitted);
        for (int c = 0; c < 4; c++) Assert.Equal(dFrz[c], dSil[c]);

        string tmp = Path.Combine(Path.GetTempPath(), $"103t_{Guid.NewGuid():N}.bin");
        try
        {
            frozen.SaveBinary(tmp);
            var loaded = FrozenTemporalModel.LoadBinary(tmp);
            var stLoad = loaded.CreateState();
            loaded.PredictEvents(stLoad, evs, dLoad, out var mLoad);
            Assert.Equal(mFrz.HiddenEventsEmitted, mLoad.HiddenEventsEmitted);
            for (int c = 0; c < 4; c++) Assert.Equal(dFrz[c], dLoad[c]);
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    [Fact]
    public void Accounting_MatchesDeclaredFormulas()
    {
        var net = new TemporalMultiTauNetwork(5, 64, 4, TemporalMultiTauNetwork.DefaultLambdasK3, seed: 7);
        Assert.Equal(3, net.CompartmentCount);
        Assert.Equal(5 * 64 * 3 + 64 + 64 * 4 + 4, net.ParameterCount); // 1,284
        Assert.Equal(64 * 3, net.HiddenStateFloats); // 192
    }

    [Fact]
    public void BatchAccumulation_ThresholdDecay_LoadFromFrozen_And_BoundsCheck_Work()
    {
        var net = new TemporalMultiTauNetwork(5, 16, 4, TemporalMultiTauNetwork.DefaultLambdasK3, seed: 99)
        {
            ThresholdDecayRate = 4.0f,
            MaxHiddenEventsPerStep = 0 // Unlimited spikes parity test
        };

        var evsA = new[]
        {
            new GradedEvent(0, 0.00f, 0.9f, 1),
            new GradedEvent(1, 0.05f, 1.0f, 1),
            new GradedEvent(4, 0.20f, 1.0f, 1)
        };
        var evsB = new[]
        {
            new GradedEvent(0, 0.00f, 0.9f, 1),
            new GradedEvent(3, 0.14f, 1.0f, 1),
            new GradedEvent(4, 0.20f, 1.0f, 1)
        };

        net.BeginBatch();
        float l1 = net.AccumulateEventsCrossEntropy(evsA, targetClass: 1, resetState: true, sampleWeight: 1.0f);
        float l2 = net.AccumulateEventsCrossEntropy(evsB, targetClass: 3, resetState: true, sampleWeight: -0.5f);
        Assert.True(l1 > 0f && float.IsFinite(l1));
        Assert.True(l2 > 0f && float.IsFinite(l2));
        net.ApplyBatch(0.005f);

        var frozen = net.Freeze();
        Assert.Equal(4.0f, frozen.ThresholdDecayRate);

        string tmp = Path.Combine(Path.GetTempPath(), $"103t_roundtrip_{Guid.NewGuid():N}.103t");
        try
        {
            frozen.SaveBinary(tmp);
            var loadedFrozen = FrozenTemporalModel.LoadBinary(tmp);
            Assert.Equal(4.0f, loadedFrozen.ThresholdDecayRate);

            var restored = new TemporalMultiTauNetwork(5, 16, 4, TemporalMultiTauNetwork.DefaultLambdasK3, seed: 1)
            {
                ThresholdDecayRate = loadedFrozen.ThresholdDecayRate,
                MaxHiddenEventsPerStep = 0
            };
            restored.LoadFromFrozen(loadedFrozen);

            var outOrig = new float[4];
            var outRest = new float[4];
            net.ResetState();
            net.PredictEvents(evsA, outOrig, out _);
            restored.ResetState();
            restored.PredictEvents(evsA, outRest, out _);
            for (int i = 0; i < 4; i++) Assert.Equal(outOrig[i], outRest[i], 6);

            // Out-of-bounds event source is rejected cleanly
            var badEvs = new[] { new GradedEvent(5, 0.05f, 1.0f, 1) };
            Assert.Throws<ArgumentOutOfRangeException>(() => restored.PredictEvents(badEvs, outRest, out _));
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }
}
