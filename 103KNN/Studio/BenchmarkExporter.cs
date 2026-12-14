using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;

namespace _103KNN.Studio;

public static class BenchmarkExporter
{
    public static string ToCsv(IEnumerable<BenchmarkResultAggregated> results)
    {
        var sb = new StringBuilder();
        sb.AppendLine("Architecture,MeanTrainMSE,StdTrainMSE,MeanTestMSE,StdTestMSE,MeanEpochs,StdEpochs,MeanTotalMs,StdTotalMs,MeanInferenceUs,StdInferenceUs,MeanPureInferenceUs,StdPureInferenceUs,OpsOrSpikes,MeanLifFired,MeanPropagatedEvents,MeanSynapticOps,MeanActiveSynapses,MeanModelSizeKB,MeanPeakWorkingSetMB,MeanPeakManagedMB,Status");
        
        foreach (var r in results)
        {
            sb.AppendLine($"{EscapeCsv(r.Architecture)},{r.MeanTrainMse:F8},{r.StdTrainMse:F8},{r.MeanTestMse:F8},{r.StdTestMse:F8},{r.MeanEpochs:F2},{r.StdEpochs:F2},{r.MeanTotalMs:F2},{r.StdTotalMs:F2},{r.MeanInferenceUs:F2},{r.StdInferenceUs:F2},{r.MeanPureInferenceUs:F2},{r.StdPureInferenceUs:F2},{r.OpsOrSpikes},{r.MeanLifFired},{r.MeanPropagatedEvents},{r.MeanSynapticOps},{r.MeanActiveSynapses},{r.MeanModelSizeKb:F2},{r.MeanPeakWorkingSetMB},{r.MeanPeakManagedMB},{EscapeCsv(r.Status)}");
        }
        return sb.ToString();
    }

    public static string ToJson(IEnumerable<BenchmarkResultAggregated> results)
    {
        var opts = new JsonSerializerOptions { WriteIndented = true };
        return JsonSerializer.Serialize(results.ToList(), opts);
    }

    public static string ToLatex(IEnumerable<BenchmarkResultAggregated> results)
    {
        var sb = new StringBuilder();
        sb.AppendLine("% 103KNN Neural Studio — Benchmark Report");
        sb.AppendLine($"% Generated: {DateTime.Now:yyyy-MM-dd HH:mm:ss}");
        sb.AppendLine();
        sb.AppendLine("\\begin{table}[htbp]");
        sb.AppendLine("\\centering");
        sb.AppendLine("\\caption{Architecture Comparison}");
        sb.AppendLine("\\label{tab:arch-comparison}");
        sb.AppendLine("\\begin{tabular}{lrrrrrrrrr}");
        sb.AppendLine("\\toprule");
        sb.AppendLine("Architecture & Train MSE & Test MSE & Epochs & Time (ms) & Infer (\\mu s) & Pure Infer (\\mu s) & Memory (MB) & Ops/Spikes \\\\");
        sb.AppendLine("\\midrule");
        
        foreach (var r in results)
        {
            string ops = r.IsNeuromorphic 
                ? $"LIF:{r.MeanLifFired:N0} Ev:{r.MeanPropagatedEvents:N0} Syn:{r.MeanSynapticOps:N0}"
                : r.OpsOrSpikes.ToString("N0");
            string mem = $"{r.MeanPeakWorkingSetMB} / {r.MeanPeakManagedMB}";
            
            sb.AppendLine($"{EscapeLatex(r.Architecture)} & {r.MeanTrainMse:F6} $\\pm$ {r.StdTrainMse:F6} & {r.MeanTestMse:F6} $\\pm$ {r.StdTestMse:F6} & {r.MeanEpochs:F1} $\\pm$ {r.StdEpochs:F1} & {r.MeanTotalMs:F1} $\\pm$ {r.StdTotalMs:F1} & {r.MeanInferenceUs:F1} $\\pm$ {r.StdInferenceUs:F1} & {r.MeanPureInferenceUs:F1} $\\pm$ {r.StdPureInferenceUs:F1} & {EscapeLatex(mem)} & {EscapeLatex(ops)} \\\\");
        }
        
        sb.AppendLine("\\bottomrule");
        sb.AppendLine("\\end{tabular}");
        sb.AppendLine("\\end{table}");
        return sb.ToString();
    }

    public static string ToMarkdown(IEnumerable<BenchmarkResultAggregated> results)
    {
        var sb = new StringBuilder();
        sb.AppendLine("# 103KNN Neural Studio — Benchmark Report");
        sb.AppendLine($"- **Timestamp:** {DateTime.Now:yyyy-MM-dd HH:mm:ss}");
        sb.AppendLine();
        sb.AppendLine("| Architecture | Train MSE (mean ± std) | Test MSE (mean ± std) | Epochs (mean ± std) | Total Time (mean ± std) | Infer Norm (mean ± std) | Pure Infer (mean ± std) | Active Synapses | Model Size | Memory (WS/Managed MB) | Ops / SNN Metrics | Result |");
        sb.AppendLine("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|");
        
        foreach (var r in results)
        {
            sb.AppendLine($"| {r.Architecture} | {r.MeanTrainMse:F6} ± {r.StdTrainMse:F6} | {r.MeanTestMse:F6} ± {r.StdTestMse:F6} | {r.MeanEpochs:F1} ± {r.StdEpochs:F1} | {r.MeanTotalMs:F1} ± {r.StdTotalMs:F1} ms | {r.MeanInferenceUs:F1} ± {r.StdInferenceUs:F1} µs | {r.MeanPureInferenceUs:F1} ± {r.StdPureInferenceUs:F1} µs | {r.MeanActiveSynapses:N0} | {r.ModelSizeDisplay} | {r.MemoryDisplay} | {r.OpsDisplay} | {r.Status} |");
        }
        
        sb.AppendLine();
        sb.AppendLine("## Raw Runs Detail");
        sb.AppendLine();
        foreach (var r in results)
        {
            sb.AppendLine($"### {r.Architecture}");
            sb.AppendLine("| Run | Train MSE | Test MSE | Epochs | Total Time (ms) | Infer Norm (µs) | Pure Infer (µs) | Memory (WS/Managed MB) |");
            sb.AppendLine("|---:|---:|---:|---:|---:|---:|---:|---:|");
            for (int i = 0; i < r.RawRuns.Count; i++)
            {
                var run = r.RawRuns[i];
                sb.AppendLine($"| {i + 1} | {run.FinalMse:F6} | {(run.TestMse?.ToString("F6") ?? "N/A")} | {run.EpochsRun} | {run.TotalMs:F1} | {run.InferenceUsPerSample:F1} | {run.PureInferenceUsPerSample:F1} | {run.PeakWorkingSetMB} / {run.PeakManagedMB} |");
            }
            sb.AppendLine();
        }
        return sb.ToString();
    }

    public static void SaveAllFormats(IEnumerable<BenchmarkResultAggregated> results, string basePath)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(basePath) ?? ".");
        
        File.WriteAllText(basePath + ".csv", ToCsv(results));
        File.WriteAllText(basePath + ".json", ToJson(results));
        File.WriteAllText(basePath + ".tex", ToLatex(results));
        File.WriteAllText(basePath + ".md", ToMarkdown(results));
    }

    private static string EscapeCsv(string s) => s.Contains(",") || s.Contains("\"") ? $"\"{s.Replace("\"", "\"\"")}\"" : s;
    
    private static string EscapeLatex(string s) => s
        .Replace("&", "\\&")
        .Replace("_", "\\_")
        .Replace("%", "\\%")
        .Replace("#", "\\#")
        .Replace("$", "\\$")
        .Replace("~", "\\textasciitilde{}")
        .Replace("^", "\\textasciicircum{}");
}