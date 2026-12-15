using System;
using System.Collections.Generic;

namespace _103KNN.Studio;

public enum BenchmarkSessionType
{
    FeedforwardNeural = 0,
    TemporalSequential = 1,
    TabularEnsembles = 2
}

public sealed class BenchmarkConfig
{
    public BenchmarkSessionType SessionType { get; set; } = BenchmarkSessionType.FeedforwardNeural;
    public int NumRuns { get; set; } = 5;
    public int WarmupRuns { get; set; } = 3;
    public int[] Seeds { get; set; } = { 42, 123, 456, 789, 101112 };
    public ParamsMatchMode MatchMode { get; set; } = ParamsMatchMode.None;
    public bool UseTrainTestSplit { get; set; } = true;
    public bool ChronologicalSplit { get; set; } = false;
    public double TestSplitRatio { get; set; } = 0.2;
}

public enum ParamsMatchMode
{
    None,
    Params,
    Flops
}

/// <summary>
/// Isolated state for a single comparator session so incompatible model families
/// never share results, curves, datasets, or split protocols.
/// </summary>
public sealed class BenchmarkSessionState
{
    public BenchmarkSessionType SessionType { get; }
    public List<BenchmarkResultItem> DisplayResults { get; } = new();
    public List<BenchmarkResultAggregated> AggregatedResults { get; } = new();
    public List<LearningCurvePoint> LearningCurvePoints { get; } = new();
    public List<ParetoPoint> ParetoPoints { get; } = new();
    public bool IsScalabilityChart { get; set; }
    public string? ActiveDatasetName { get; set; }
    public float[][]? RawInputs { get; set; }
    public float[][]? RawTargets { get; set; }

    public BenchmarkSessionState(BenchmarkSessionType sessionType)
    {
        SessionType = sessionType;
    }

    public static NetworkArchitectureType[] GetArchitecturesForSession(BenchmarkSessionType sessionType) => sessionType switch
    {
        BenchmarkSessionType.FeedforwardNeural => new[]
        {
            NetworkArchitectureType.Neuromorphic,
            NetworkArchitectureType.PureCSharpSimdMlp,
            NetworkArchitectureType.StandardMlp,
            NetworkArchitectureType.ResNetTabular,
            NetworkArchitectureType.Nowral,
            NetworkArchitectureType.NewNow
        },
        BenchmarkSessionType.TemporalSequential => new[]
        {
            NetworkArchitectureType.NeuromorphicRecurrent,
            NetworkArchitectureType.NeuromorphicReservoir,
            NetworkArchitectureType.Lstm,
            NetworkArchitectureType.LibQuid
        },
        BenchmarkSessionType.TabularEnsembles => new[]
        {
            NetworkArchitectureType.Neuromorphic,
            NetworkArchitectureType.FastTree,
            NetworkArchitectureType.FastForest
        },
        _ => Array.Empty<NetworkArchitectureType>()
    };

    public static string[] GetDatasetCategoriesForSession(BenchmarkSessionType sessionType) => sessionType switch
    {
        BenchmarkSessionType.TemporalSequential => new[] { "temporal" },
        _ => new[] { "regression", "classification" }
    };
}
