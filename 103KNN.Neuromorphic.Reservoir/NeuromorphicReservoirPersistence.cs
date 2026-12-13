using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using _103KNN.Neuromorphic.Core;

namespace _103KNN.Neuromorphic.Reservoir;

public static class NeuromorphicReservoirPersistence
{
    private const int FormatVersion = 1;

    private sealed class ReservoirModelPackage
    {
        public int FormatVersion { get; set; } = 1;
        public int InputSize { get; set; }
        public int ReservoirSize { get; set; }
        public int OutputSize { get; set; }
        public float SpectralRadius { get; set; }
        public float Sparsity { get; set; }
        public float InputScaling { get; set; }
        public float LeakingRate { get; set; }
        public int Seed { get; set; }
        public CognitiveConfig Config { get; set; } = new();
        public float[] InputWeights { get; set; } = Array.Empty<float>();
        public int[] InputWeightSources { get; set; } = Array.Empty<int>();
        public int[] InputWeightTargets { get; set; } = Array.Empty<int>();
        public List<ReservoirConnectionData> ReservoirConnections { get; set; } = new();
        public float[] ReadoutWeights { get; set; } = Array.Empty<float>();
        public float[] ReadoutBiases { get; set; } = Array.Empty<float>();
        public float[]? MinIn { get; set; }
        public float[]? MaxIn { get; set; }
        public float[]? MinOut { get; set; }
        public float[]? MaxOut { get; set; }
    }

    private sealed class ReservoirConnectionData
    {
        public int Source { get; set; }
        public int Target { get; set; }
        public float Weight { get; set; }
    }

    public static void Save(
        NeuromorphicReservoirNetwork network,
        string baseFilePath,
        float[]? minIn = null,
        float[]? maxIn = null,
        float[]? minOut = null,
        float[]? maxOut = null)
    {
        ArgumentNullException.ThrowIfNull(network);
        ArgumentException.ThrowIfNullOrWhiteSpace(baseFilePath);

        var pkg = new ReservoirModelPackage
        {
            InputSize = network.InputSize,
            ReservoirSize = network.ReservoirSize,
            OutputSize = network.OutputSize,
            SpectralRadius = network.SpectralRadius,
            Sparsity = network.Sparsity,
            InputScaling = network.InputScaling,
            LeakingRate = network.LeakingRate,
            Seed = network.Seed,
            Config = network.Config,
            MinIn = minIn ?? network.MinIn,
            MaxIn = maxIn ?? network.MaxIn,
            MinOut = minOut ?? network.MinOut,
            MaxOut = maxOut ?? network.MaxOut
        };

        // Save input weights (sparse)
        var inputWeights = network.InputWeights;
        var sources = new List<int>();
        var targets = new List<int>();
        var weights = new List<float>();

        int inputSize = network.InputSize;
        int reservoirSize = network.ReservoirSize;

        for (int r = 0; r < reservoirSize; r++)
        {
            for (int i = 0; i < inputSize; i++)
            {
                float w = inputWeights[r * inputSize + i];
                if (w != 0f)
                {
                    sources.Add(r);
                    targets.Add(i);
                    weights.Add(w);
                }
            }
        }

        pkg.InputWeightSources = sources.ToArray();
        pkg.InputWeightTargets = targets.ToArray();
        pkg.InputWeights = weights.ToArray();

        // Save reservoir connections
        var connections = network.Reservoir.Connections;
        for (int src = 0; src < connections.Length; src++)
        {
            foreach (var conn in connections[src])
            {
                pkg.ReservoirConnections.Add(new ReservoirConnectionData
                {
                    Source = src,
                    Target = conn.Target,
                    Weight = conn.Weight
                });
            }
        }

        // Save readout weights using public API
        var (readoutWeights, readoutBiases) = network.GetReadoutWeights();
        pkg.ReadoutWeights = readoutWeights;
        pkg.ReadoutBiases = readoutBiases;

        string jsonPath = baseFilePath.EndsWith(".json", StringComparison.OrdinalIgnoreCase)
            ? baseFilePath
            : baseFilePath + ".json";

        var json = JsonSerializer.Serialize(pkg, new JsonSerializerOptions { WriteIndented = true });
        WriteAllTextAtomic(jsonPath, json);
    }

    private static void WriteAllTextAtomic(string path, string content)
    {
        string dir = Path.GetDirectoryName(Path.GetFullPath(path)) ?? ".";
        Directory.CreateDirectory(dir);
        string tmpPath = Path.Combine(dir, $".{Path.GetFileName(path)}.{Guid.NewGuid():N}.tmp");
        try
        {
            File.WriteAllText(tmpPath, content);
            File.Move(tmpPath, path, overwrite: true);
        }
        finally
        {
            if (File.Exists(tmpPath))
                File.Delete(tmpPath);
        }
    }

    public static NeuromorphicReservoirNetwork Load(string baseFilePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseFilePath);

        string jsonPath = baseFilePath.EndsWith(".json", StringComparison.OrdinalIgnoreCase)
            ? baseFilePath
            : baseFilePath + ".json";

        if (!File.Exists(jsonPath))
            throw new FileNotFoundException("Archivo de modelo Reservoir no encontrado.", jsonPath);

        var pkg = JsonSerializer.Deserialize<ReservoirModelPackage>(
            File.ReadAllText(jsonPath),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true })
            ?? throw new InvalidOperationException("No se pudo deserializar el modelo Reservoir.");

        if (pkg.FormatVersion != FormatVersion)
            throw new InvalidDataException($"Versión de formato no soportada: {pkg.FormatVersion}.");

        // Reconstruct network using saved seed for identical topology
        var network = new NeuromorphicReservoirNetwork(
            pkg.InputSize,
            pkg.ReservoirSize,
            pkg.OutputSize,
            pkg.Config,
            seed: pkg.Seed,
            spectralRadius: pkg.SpectralRadius,
            sparsity: pkg.Sparsity,
            inputScaling: pkg.InputScaling,
            leakingRate: pkg.LeakingRate
        );

        // Restore input weights
        var inputWeights = network.InputWeights;
        if (pkg.InputWeights.Length > 0)
        {
            Array.Clear(inputWeights);
            for (int i = 0; i < pkg.InputWeights.Length; i++)
            {
                int r = pkg.InputWeightSources[i];
                int inIdx = pkg.InputWeightTargets[i];
                inputWeights[r * pkg.InputSize + inIdx] = pkg.InputWeights[i];
            }
        }

        // Restore reservoir connections
        if (pkg.ReservoirConnections.Count > 0)
        {
            var connections = network.Reservoir.Connections;
            foreach (var list in connections)
                list.Clear();

            foreach (var connData in pkg.ReservoirConnections)
            {
                connections[connData.Source].Add(new NeuromorphicReservoirNetwork.ReservoirConnection(connData.Target, connData.Weight));
            }
        }
        
        // Restore readout weights using public API
        if (pkg.ReadoutWeights.Length > 0 || pkg.ReadoutBiases.Length > 0)
        {
            network.SetReadoutWeights(pkg.ReadoutWeights, pkg.ReadoutBiases);
        }

        // Restore normalization scales
        network.MinIn = pkg.MinIn;
        network.MaxIn = pkg.MaxIn;
        network.MinOut = pkg.MinOut;
        network.MaxOut = pkg.MaxOut;

        return network;
    }
}