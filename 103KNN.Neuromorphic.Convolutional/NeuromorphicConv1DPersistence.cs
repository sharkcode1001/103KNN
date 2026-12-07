using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using _103KNN.Neuromorphic.Core;

namespace _103KNN.Neuromorphic.Convolutional;

public static class NeuromorphicConv1DPersistence
{
    private const int FormatVersion = 1;

    private sealed class Conv1DModelPackage
    {
        public int FormatVersion { get; set; } = 1;
        public int InputChannels { get; set; }
        public int InputLength { get; set; }
        public CognitiveConfig Config { get; set; } = new();
        public List<Conv1DLayerData> Layers { get; set; } = new();
        public float[]? MinIn { get; set; }
        public float[]? MaxIn { get; set; }
        public float[]? MinOut { get; set; }
        public float[]? MaxOut { get; set; }
    }

    private sealed class Conv1DLayerData
    {
        public int InputChannels { get; set; }
        public int OutputChannels { get; set; }
        public int KernelSize { get; set; }
        public int Stride { get; set; }
        public int Dilation { get; set; }
        public int InputLength { get; set; }
        public int OutputLength { get; set; }
        public float[] Weights { get; set; } = Array.Empty<float>();  // [outCh, inCh, kernelSize]
        public float[] Biases { get; set; } = Array.Empty<float>();   // [outCh]
    }

    public static void Save(
        NeuromorphicConv1DNetwork network,
        string baseFilePath,
        float[]? minIn = null,
        float[]? maxIn = null,
        float[]? minOut = null,
        float[]? maxOut = null)
    {
        ArgumentNullException.ThrowIfNull(network);
        ArgumentException.ThrowIfNullOrWhiteSpace(baseFilePath);

        var pkg = new Conv1DModelPackage
        {
            InputChannels = network.InputChannels,
            InputLength = network.InputLength,
            Config = network.Config,
            MinIn = minIn ?? network.MinIn,
            MaxIn = maxIn ?? network.MaxIn,
            MinOut = minOut ?? network.MinOut,
            MaxOut = maxOut ?? network.MaxOut
        };

        foreach (var layer in network.Layers)
        {
            var layerData = new Conv1DLayerData
            {
                InputChannels = layer.InputChannels,
                OutputChannels = layer.OutputChannels,
                KernelSize = layer.KernelSize,
                Stride = layer.Stride,
                Dilation = layer.Dilation,
                InputLength = layer.InputLength,
                OutputLength = layer.OutputLength,
                Weights = (float[])layer.Weights.Clone(),
                Biases = (float[])layer.Biases.Clone()
            };
            pkg.Layers.Add(layerData);
        }

        string jsonPath = baseFilePath.EndsWith(".json", StringComparison.OrdinalIgnoreCase)
            ? baseFilePath
            : baseFilePath + ".json";

        var json = JsonSerializer.Serialize(pkg, new JsonSerializerOptions { WriteIndented = true });
        File.WriteAllText(jsonPath, json);
    }

    public static NeuromorphicConv1DNetwork Load(string baseFilePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseFilePath);

        string jsonPath = baseFilePath.EndsWith(".json", StringComparison.OrdinalIgnoreCase)
            ? baseFilePath
            : baseFilePath + ".json";

        if (!File.Exists(jsonPath))
            throw new FileNotFoundException("Archivo de modelo Conv1D no encontrado.", jsonPath);

        var pkg = JsonSerializer.Deserialize<Conv1DModelPackage>(
            File.ReadAllText(jsonPath),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true })
            ?? throw new InvalidOperationException("No se pudo deserializar el modelo Conv1D.");

        if (pkg.FormatVersion != FormatVersion)
            throw new InvalidDataException($"Versión de formato no soportada: {pkg.FormatVersion}.");

        // Reconstruct layer configs
        var layerConfigs = new List<Conv1DLayerConfig>();
        foreach (var ld in pkg.Layers)
        {
            layerConfigs.Add(new Conv1DLayerConfig(
                ld.InputChannels, ld.OutputChannels, ld.KernelSize, ld.Stride, ld.Dilation));
        }

        var network = new NeuromorphicConv1DNetwork(
            pkg.InputChannels, pkg.InputLength, layerConfigs, pkg.Config);

        // Restore weights and biases
        for (int i = 0; i < network.Layers.Count; i++)
        {
            var layer = network.Layers[i];
            var ld = pkg.Layers[i];

            if (ld.Weights?.Length != layer.Weights.Length)
                throw new InvalidDataException($"Capa {i}: Weights length mismatch.");
            if (ld.Biases?.Length != layer.Biases.Length)
                throw new InvalidDataException($"Capa {i}: Biases length mismatch.");

            Array.Copy(ld.Weights, layer.Weights, layer.Weights.Length);
            Array.Copy(ld.Biases, layer.Biases, layer.Biases.Length);
        }

        // Restore normalization scales
        network.MinIn = pkg.MinIn;
        network.MaxIn = pkg.MaxIn;
        network.MinOut = pkg.MinOut;
        network.MaxOut = pkg.MaxOut;

        return network;
    }
}