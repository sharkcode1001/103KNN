using System;
using System.Collections.Generic;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Training;
using Xunit;

namespace _103KNN.Neuromorphic.Tests;

public sealed class EventMiniBatchTests
{
    [Fact]
    public void MiniBatch_SizeOne_MatchesTrainEventsCrossEntropy()
    {
        var maps = new List<NeuromorphicLayerMap> { new(5, 16), new(16, 4) };
        var cfg = new CognitiveConfig { BaseThreshold = 0.10f, MembraneDecay = 0.35f, ThresholdAdaptationRate = 0.02f, TimeWindow = 1.0f };

        using var online = new NeuromorphicEventNetwork(maps, cfg, refractoryPeriod: 0.005f, seed: 77);
        using var batched = new NeuromorphicEventNetwork(maps, cfg, refractoryPeriod: 0.005f, seed: 77);
        online.MaxHiddenEventsPerStep = 32;
        batched.MaxHiddenEventsPerStep = 32;

        var evs = new[]
        {
            new GradedEvent(0, 0.00f, 0.50f, 1),
            new GradedEvent(1, 0.08f, 0.85f, 1),
            new GradedEvent(2, 0.13f, 0.85f, 1),
            new GradedEvent(3, 0.18f, 0.85f, 1),
        };

        float lossOnline = online.TrainEventsCrossEntropy(evs, targetClass: 2, learningRate: 0.003f, resetState: true, useAdam: true, denseAdam: false, useMembraneDecayForTrace: false);

        batched.BeginMiniBatch();
        float lossBatched = batched.AccumulateEventsCrossEntropy(evs, targetClass: 2, resetState: true, useMembraneDecayForTrace: false);
        batched.ApplyMiniBatchAdam(learningRate: 0.003f);

        Assert.InRange(MathF.Abs(lossOnline - lossBatched), 0f, 1e-6f);

        var dOnline = new float[4];
        var dBatched = new float[4];
        online.ResetState();
        online.PredictEvents(evs, dOnline, out _);
        batched.ResetState();
        batched.PredictEvents(evs, dBatched, out _);
        for (int c = 0; c < 4; c++)
            Assert.InRange(MathF.Abs(dOnline[c] - dBatched[c]), 0f, 1e-5f);
    }

    [Fact]
    public void MiniBatch_SizeFour_AccumulatesAndUpdatesWithoutError()
    {
        var maps = new List<NeuromorphicLayerMap> { new(5, 16), new(16, 4) };
        var cfg = new CognitiveConfig { BaseThreshold = 0.10f, MembraneDecay = 0.60f, ThresholdAdaptationRate = 0.02f, TimeWindow = 1.0f };
        using var net = new NeuromorphicEventNetwork(maps, cfg, refractoryPeriod: 0.005f, seed: 11);

        var evs = new[]
        {
            new GradedEvent(0, 0.00f, 0.75f, 1),
            new GradedEvent(2, 0.10f, 0.85f, 1),
            new GradedEvent(4, 0.20f, 0.85f, 1),
        };
        var before = new float[4];
        net.ResetState();
        net.PredictEvents(evs, before, out _);

        net.BeginMiniBatch();
        for (int i = 0; i < 4; i++)
            net.AccumulateEventsCrossEntropy(evs, targetClass: i, resetState: true);
        net.ApplyMiniBatchAdam(learningRate: 0.001f);

        var after = new float[4];
        net.ResetState();
        net.PredictEvents(evs, after, out _);
        Assert.NotEqual(before, after);
    }
}
