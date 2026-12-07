using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using _103KNN.Neuromorphic.Core;

namespace _103KNN.Neuromorphic.Convolutional;

public static class NeuromorphicConv2DPersistence
{
    private const int FormatVersion = 1;

    private sealed class Conv2DModelPackage
    {
        public int FormatVersion { get; set; } = 1;
        public int InputChannels { get; set; }
        public int InputHeight { get; set; }
        public int InputWidth { get; set; }
        public CognitiveConfig Config { get; set; } = new();
        public List<Conv2DLayerData> Layers { get; set; } = new();
        public float[]? MinIn { get; set; }
        public float[]? MaxIn { get; set; }
        public float[]? MinOut { get; set; }
        public float[]? MaxOut { get; set; }
    }

    private sealed class Conv2DLayerData
    {
        public int InputChannels { get; set; }
        public int OutputChannels { get; set; }
        public int KernelHeight { get; set; }
        public int KernelWidth { get; set; }
        public int StrideHeight { get; set; }
        public int StrideWidth { get; set; }
        public int DilationHeight { get; set; }
        public int DilationWidth { get; set; }
        public int InputHeight { get; set; }
        public int InputWidth { get; set; }
        public int OutputHeight { get; set; }
        public int OutputWidth { get; set; }
        public float[] Weights { get; set; } = Array.Empty<float>();
        public float[] Biases { get; set; } = Array.Empty<float>();
    }

    public static void Save(
        NeuromorphicConv2DNetwork network,
        string baseFilePath,
        float[]? minIn = null,
        float[]? maxIn = null,
        float[]? minOut = null,
        float[]? maxOut = null)
    {
        ArgumentNullException.ThrowIfNull(network);
        ArgumentException.ThrowIfNullOrWhiteSpace(baseFilePath);

        var pkg = new Conv2DModelPackage
        {
            InputChannels = network.InputChannels,
            InputHeight = network.InputHeight,
            InputWidth = network.InputWidth,
            Config = network.Config,
            MinIn = minIn ?? network.MinIn,
            MaxIn = maxIn ?? network.MaxIn,
            MinOut = minOut ?? network.MinOut,
            MaxOut = maxOut ?? network.MaxOut
        };

        foreach (var layer in network.Layers)
        {
            pkg.Layers.Add(new Conv2DLayerData
            {
                InputChannels = layer.InputChannels,
                OutputChannels = layer.OutputChannels,
                KernelHeight = layer.KernelHeight,
                KernelWidth = layer.KernelWidth,
                StrideHeight = layer.StrideHeight,
                StrideWidth = layer.StrideWidth,
                DilationHeight = layer.DilationHeight,
                DilationWidth = layer.DilationWidth,
                InputHeight = layer.InputHeight,
                InputWidth = layer.InputWidth,
                OutputHeight = layer.OutputHeight,
                OutputWidth = layer.OutputWidth,
                Weights = (float[])layer.Weights.Clone(),
                Biases = (float[])layer.Biases.Clone()
            });
        }

        string jsonPath = baseFilePath.EndsWith(".json", StringComparison.OrdinalIgnoreCase)
            ? baseFilePath
            : baseFilePath + ".json";

        var json = JsonSerializer.Serialize(pkg, new JsonSerializerOptions { WriteIndented = true });
        File.WriteAllText(jsonPath, json);
    }

    public static NeuromorphicConv2DNetwork Load(string baseFilePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseFilePath);

        string jsonPath = baseFilePath.EndsWith(".json", StringComparison.OrdinalIgnoreCase)
            ? baseFilePath
            : baseFilePath + ".json";

        if (!File.Exists(jsonPath))
            throw new FileNotFoundException("Archivo de modelo Conv2D no encontrado.", jsonPath);

        var pkg = JsonSerializer.Deserialize<Conv2DModelPackage>(
            File.ReadAllText(jsonPath),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true })
            ?? throw new InvalidOperationException("No se pudo deserializar el modelo Conv2D.");

        if (pkg.FormatVersion != FormatVersion)
            throw new InvalidDataException($"Versión de formato no soportada: {pkg.FormatVersion}.");

        var layerConfigs = new List<Conv2DLayerConfig>();
        foreach (var ld in pkg.Layers)
        {
            layerConfigs.Add(new Conv2DLayerConfig(
                ld.InputChannels,
                ld.OutputChannels,
                ld.KernelHeight,
                ld.KernelWidth,
                ld.StrideHeight,
                ld.StrideWidth,
                ld.DilationHeight,
                ld.DilationWidth));
        }

        var network = new NeuromorphicConv2DNetwork(
            pkg.InputChannels, pkg.InputHeight, pkg.InputWidth, layerConfigs, pkg.Config);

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

        network.MinIn = pkg.MinIn;
        network.MaxIn = pkg.MaxIn;
        network.MinOut = pkg.MinOut;
        network.MaxOut = pkg.MaxOut;

        return network;
    }
}
