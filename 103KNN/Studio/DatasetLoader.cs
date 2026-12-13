using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace _103KNN.Studio;

public sealed class DatasetInfo
{
    public string Category { get; set; } = "";
    public string FileName { get; set; } = "";
    public string DisplayName { get; set; } = "";
    public string Task { get; set; } = "";
    public int InputDim { get; set; }
    public int OutputDim { get; set; }
    public int Samples { get; set; }
    public string SuggestedTopology { get; set; } = "";
    public float TargetMse { get; set; }
    public int MaxEpochs { get; set; }
    public string Description { get; set; } = "";
    public string FullPath { get; set; } = "";

    public override string ToString() => $"{DisplayName} ({Category}) - {InputDim}→{OutputDim}, {Samples} samples";
}

public static class DatasetLoader
{
    private static readonly string StandardDatasetsRoot = ResolveStandardDatasetsRoot();
    private static readonly JsonSerializerOptions JsonOpts = new() { PropertyNameCaseInsensitive = true };

    private static string ResolveStandardDatasetsRoot()
    {
        var dir = new DirectoryInfo(AppDomain.CurrentDomain.BaseDirectory);
        while (dir != null)
        {
            var candidate = Path.Combine(dir.FullName, "datasets", "standard");
            if (Directory.Exists(candidate))
                return candidate;
            dir = dir.Parent;
        }
        return Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "datasets", "standard");
    }

    public static IEnumerable<DatasetInfo> ListStandard() =>
        ListStandard("regression", "classification", "temporal");

    public static IEnumerable<DatasetInfo> ListStandard(params string[] categories)
    {
        if (categories == null || categories.Length == 0)
            categories = new[] { "regression", "classification", "temporal" };
        foreach (var cat in categories)
        {
            var catPath = Path.Combine(StandardDatasetsRoot, cat);
            var metaPath = Path.Combine(catPath, "metadata.json");
            if (!File.Exists(metaPath)) continue;

            Dictionary<string, DatasetMetadata>? metadata = null;
            try
            {
                var json = File.ReadAllText(metaPath);
                metadata = JsonSerializer.Deserialize<Dictionary<string, DatasetMetadata>>(json, JsonOpts);
            }
            catch { continue; }
            
            if (metadata == null) continue;

            foreach (var kvp in metadata)
            {
                var filePath = Path.Combine(catPath, kvp.Key);
                if (!File.Exists(filePath)) continue;

                yield return new DatasetInfo
                {
                    Category = cat,
                    FileName = kvp.Key,
                    DisplayName = kvp.Value.Name,
                    Task = kvp.Value.Task,
                    InputDim = kvp.Value.InputDim,
                    OutputDim = kvp.Value.OutputDim,
                    Samples = kvp.Value.Samples,
                    SuggestedTopology = kvp.Value.SuggestedTopology,
                    TargetMse = kvp.Value.TargetMse,
                    MaxEpochs = kvp.Value.MaxEpochs,
                    Description = kvp.Value.Description,
                    FullPath = filePath
                };
            }
        }
    }

    public static DatasetInfo? LoadStandard(string category, string fileName)
    {
        return ListStandard().FirstOrDefault(d => d.Category == category && d.FileName == fileName);
    }

    public static DatasetInfo LoadCustom(string filePath)
    {
        if (!File.Exists(filePath))
            throw new FileNotFoundException("Dataset file not found", filePath);

        var lines = File.ReadAllLines(filePath).Where(l => !string.IsNullOrWhiteSpace(l)).ToArray();
        if (lines.Length == 0)
            throw new InvalidOperationException("Empty dataset file");

        var header = lines[0].Split(new[] { ',', ';', '\t' }, StringSplitOptions.RemoveEmptyEntries);
        int cols = header.Length;

        return new DatasetInfo
        {
            Category = "custom",
            FileName = Path.GetFileName(filePath),
            DisplayName = Path.GetFileNameWithoutExtension(filePath),
            Task = "regression",
            InputDim = cols - 1,
            OutputDim = 1,
            Samples = lines.Length - 1,
            SuggestedTopology = $"{cols - 1}-32-16-1",
            TargetMse = 0.001f,
            MaxEpochs = 2000,
            Description = "Custom dataset",
            FullPath = filePath
        };
    }

    public static (float[][] Inputs, float[][] Targets) LoadData(DatasetInfo info, int inputCount, int outputCount)
    {
        var lines = File.ReadAllLines(info.FullPath)
            .Where(l => !string.IsNullOrWhiteSpace(l))
            .Skip(1) // skip header
            .ToArray();

        var inputs = new float[lines.Length][];
        var targets = new float[lines.Length][];

        for (int i = 0; i < lines.Length; i++)
        {
            var parts = lines[i].Split(new[] { ',', ';', '\t' }, StringSplitOptions.RemoveEmptyEntries)
                .Select(p => p.Trim()).ToArray();

            bool isSingleClassIndex = parts.Length == inputCount + 1 && outputCount > 1;
            if (!isSingleClassIndex && parts.Length != inputCount + outputCount)
                throw new InvalidOperationException($"Row {i + 1} has {parts.Length} columns, expected {inputCount + outputCount} (or {inputCount + 1} with class index)");

            inputs[i] = new float[inputCount];
            targets[i] = new float[outputCount];

            for (int j = 0; j < inputCount; j++)
                inputs[i][j] = float.Parse(parts[j], System.Globalization.CultureInfo.InvariantCulture);

            if (isSingleClassIndex)
            {
                int classIdx = (int)MathF.Round(float.Parse(parts[inputCount], System.Globalization.CultureInfo.InvariantCulture));
                if (classIdx < 0 || classIdx >= outputCount)
                    throw new InvalidOperationException($"Row {i + 1} class index {classIdx} out of range [0, {outputCount - 1}]");
                targets[i][classIdx] = 1.0f;
            }
            else
            {
                for (int j = 0; j < outputCount; j++)
                    targets[i][j] = float.Parse(parts[inputCount + j], System.Globalization.CultureInfo.InvariantCulture);
            }
        }

        return (inputs, targets);
    }

    private class DatasetMetadata
    {
        public string Name { get; set; } = "";
        public string Task { get; set; } = "";
        public int InputDim { get; set; }
        public int OutputDim { get; set; }
        public int Samples { get; set; }
        public string SuggestedTopology { get; set; } = "";
        public float TargetMse { get; set; }
        public int MaxEpochs { get; set; }
        public string Description { get; set; } = "";
    }
}