using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Training;

namespace _103KNN.Neuromorphic.Recurrent;

public static class NeuromorphicRecurrentPersistence
{
    private const int FormatVersion = 1;

    private sealed class RecurrentModelPackage
    {
        public int FormatVersion { get; set; } = 1;
        public int InputSize { get; set; }
        public int HiddenSize { get; set; }
        public int OutputSize { get; set; }
        public CognitiveConfig Config { get; set; } = new();
        public float[] RecurrentWeights { get; set; } = Array.Empty<float>();
        public int[] RecurrentSources { get; set; } = Array.Empty<int>();
        public int[] RecurrentTargets { get; set; } = Array.Empty<int>();
        public List<SerializedLayer> BackboneLayers { get; set; } = new();
        public float[]? MinIn { get; set; }
        public float[]? MaxIn { get; set; }
        public float[]? MinOut { get; set; }
        public float[]? MaxOut { get; set; }
    }

    private sealed class SerializedLayer
    {
        public int SourceSize { get; set; }
        public int TargetSize { get; set; }
        public List<SerializedConnection> Connections { get; set; } = new();
        public float[] Weights { get; set; } = Array.Empty<float>();
        public float[] Biases { get; set; } = Array.Empty<float>();
    }

    private sealed class SerializedConnection
    {
        public int Source { get; set; }
        public int Target { get; set; }
    }

    public static void Save(
        NeuromorphicRecurrentNetwork network,
        string baseFilePath,
        float[]? minIn = null,
        float[]? maxIn = null,
        float[]? minOut = null,
        float[]? maxOut = null)
    {
        ArgumentNullException.ThrowIfNull(network);
        ArgumentException.ThrowIfNullOrWhiteSpace(baseFilePath);

        var pkg = new RecurrentModelPackage
        {
            InputSize = network.InputSize,
            HiddenSize = network.HiddenSize,
            OutputSize = network.OutputSize,
            Config = network.Config,
            MinIn = minIn ?? network.MinIn,
            MaxIn = maxIn ?? network.MaxIn,
            MinOut = minOut ?? network.MinOut,
            MaxOut = maxOut ?? network.MaxOut
        };

        // Save recurrent connections
        var recurrentConns = network.GetType().GetField("_recurrentConnections", 
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)?
            .GetValue(network) as System.Collections.IList;
        
        if (recurrentConns != null)
        {
            var sources = new List<int>();
            var targets = new List<int>();
            var weights = new List<float>();
            
            foreach (var conn in recurrentConns)
            {
                var src = (int)conn.GetType().GetProperty("Source")!.GetValue(conn)!;
                var dst = (int)conn.GetType().GetProperty("Target")!.GetValue(conn)!;
                var w = (float)conn.GetType().GetProperty("Weight")!.GetValue(conn)!;
                sources.Add(src);
                targets.Add(dst);
                weights.Add(w);
            }
            
            pkg.RecurrentSources = sources.ToArray();
            pkg.RecurrentTargets = targets.ToArray();
            pkg.RecurrentWeights = weights.ToArray();
        }

        // Save backbone layers
        var backbone = network.GetType().GetField("_backbone", 
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)?
            .GetValue(network) as NeuromorphicFeedforwardNetwork;
        
        if (backbone != null)
        {
            backbone.ExecuteWithReadLock(() =>
            {
                for (int l = 0; l < backbone.Maps.Count; l++)
                {
                    var layer = backbone.Layers[l];
                    var map = backbone.Maps[l];

                    var sLayer = new SerializedLayer
                    {
                        SourceSize = layer.InputDim,
                        TargetSize = layer.OutputDim,
                        Biases = (float[])layer.Biases.Clone(),
                        Weights = (float[])layer.Weights.Clone()
                    };

                    foreach (var (src, dst) in map.Connections)
                    {
                        sLayer.Connections.Add(new SerializedConnection { Source = src, Target = dst });
                    }

                    pkg.BackboneLayers.Add(sLayer);
                }
            });
        }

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

    public static NeuromorphicRecurrentNetwork Load(string baseFilePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseFilePath);

        string jsonPath = baseFilePath.EndsWith(".json", StringComparison.OrdinalIgnoreCase)
            ? baseFilePath
            : baseFilePath + ".json";

        if (!File.Exists(jsonPath))
            throw new FileNotFoundException("Archivo de modelo recurrente no encontrado.", jsonPath);

        var pkg = JsonSerializer.Deserialize<RecurrentModelPackage>(
            File.ReadAllText(jsonPath),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true })
            ?? throw new InvalidOperationException("No se pudo deserializar el modelo recurrente.");

        if (pkg.FormatVersion != FormatVersion)
            throw new InvalidDataException($"Versión de formato no soportada: {pkg.FormatVersion}.");

        // Reconstruct network
        var network = new NeuromorphicRecurrentNetwork(
            pkg.InputSize,
            pkg.HiddenSize,
            pkg.OutputSize,
            pkg.Config
        );

        // Restore recurrent connections (replace the randomly initialized ones)
        var recurrentConns = network.GetType().GetField("_recurrentConnections", 
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)?
            .GetValue(network) as System.Collections.IList;
        
        if (recurrentConns != null && pkg.RecurrentSources.Length > 0)
        {
            recurrentConns.Clear();
            var connType = recurrentConns.GetType().GetGenericArguments()[0];
            
            for (int i = 0; i < pkg.RecurrentSources.Length; i++)
            {
                var conn = Activator.CreateInstance(connType, 
                    pkg.RecurrentSources[i], pkg.RecurrentTargets[i], pkg.RecurrentWeights[i]);
                recurrentConns.Add(conn);
            }
        }

        // Restore backbone weights
        var backbone = network.GetType().GetField("_backbone", 
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)?
            .GetValue(network) as NeuromorphicFeedforwardNetwork;
        
        if (backbone != null && pkg.BackboneLayers.Count == backbone.Layers.Count)
        {
            for (int l = 0; l < backbone.Layers.Count; l++)
            {
                var layer = backbone.Layers[l];
                var sLayer = pkg.BackboneLayers[l];

                if (sLayer.Biases?.Length != layer.OutputDim)
                    throw new InvalidDataException($"Capa {l}: Biases length mismatch.");
                if (sLayer.Weights?.Length != layer.Weights.Length)
                    throw new InvalidDataException($"Capa {l}: Weights length mismatch.");

                Array.Copy(sLayer.Biases, layer.Biases, layer.OutputDim);
                Array.Copy(sLayer.Weights, layer.Weights, layer.Weights.Length);
            }
        }

        // Restore normalization scales
        network.GetType().GetProperty("MinIn")?.SetValue(network, pkg.MinIn);
        network.GetType().GetProperty("MaxIn")?.SetValue(network, pkg.MaxIn);
        network.GetType().GetProperty("MinOut")?.SetValue(network, pkg.MinOut);
        network.GetType().GetProperty("MaxOut")?.SetValue(network, pkg.MaxOut);

        return network;
    }
}