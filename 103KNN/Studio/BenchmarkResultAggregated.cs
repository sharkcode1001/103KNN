using System.Collections.Generic;

namespace _103KNN.Studio;

public sealed class BenchmarkResultAggregated
{
    public string Architecture { get; set; } = "";
    public double MeanTrainMse { get; set; }
    public double StdTrainMse { get; set; }
    public double MeanTestMse { get; set; }
    public double StdTestMse { get; set; }
    public double MeanEpochs { get; set; }
    public double StdEpochs { get; set; }
    public double MeanTotalMs { get; set; }
    public double StdTotalMs { get; set; }
    public double MeanInferenceUs { get; set; }
    public double StdInferenceUs { get; set; }
    public double MeanPureInferenceUs { get; set; }
    public double StdPureInferenceUs { get; set; }
    public long OpsOrSpikes { get; set; }
    public long MeanLifFired { get; set; }
    public long MeanPropagatedEvents { get; set; }
    public long MeanSynapticOps { get; set; }
    public long MeanPeakWorkingSetMB { get; set; }
    public long MeanPeakManagedMB { get; set; }
    public long MeanActiveSynapses { get; set; }
    public double MeanModelSizeKb { get; set; }
    public List<BenchmarkResultItem> RawRuns { get; set; } = new();
    public string Status { get; set; } = "";
    public bool IsNeuromorphic { get; set; }

    public string MeanTrainMseDisplay => $"{MeanTrainMse:F6} ± {StdTrainMse:F6}";
    public string MeanTestMseDisplay => $"{MeanTestMse:F6} ± {StdTestMse:F6}";
    public string MeanEpochsDisplay => $"{MeanEpochs:F1} ± {StdEpochs:F1}";
    public string MeanTotalMsDisplay => $"{MeanTotalMs:F1} ± {StdTotalMs:F1} ms";
    public string MeanInferenceDisplay => $"{MeanInferenceUs:F1} ± {StdInferenceUs:F1} µs";
    public string MeanPureInferenceDisplay => $"{MeanPureInferenceUs:F1} ± {StdPureInferenceUs:F1} µs";
    public string MemoryDisplay => $"{MeanPeakWorkingSetMB} MB (WS) / {MeanPeakManagedMB} MB (Managed)";
    public string ModelSizeDisplay => $"{MeanModelSizeKb:F1} KB";
    public string OpsDisplay => IsNeuromorphic
        ? $"LIF:{MeanLifFired:N0} | Ev:{MeanPropagatedEvents:N0} | Syn:{MeanSynapticOps:N0}"
        : $"{OpsOrSpikes:N0}";
}