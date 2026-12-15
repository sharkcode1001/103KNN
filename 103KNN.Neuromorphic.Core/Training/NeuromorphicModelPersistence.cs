using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using _103KNN.Neuromorphic.Core;

namespace _103KNN.Neuromorphic.Training;

public static class NeuromorphicModelPersistence
{
    private const int InferenceFormatVersion = 1;
    private const int CheckpointFormatVersion = 2;

    private sealed class SerializedConnection
    {
        public int Source { get; set; }
        public int Target { get; set; }
    }

    private sealed class SerializedLayer
    {
        public int SourceSize { get; set; }
        public int TargetSize { get; set; }
        public List<SerializedConnection> Connections { get; set; } = new();
        public float[] Weights { get; set; } = Array.Empty<float>();
        public float[] Biases { get; set; } = Array.Empty<float>();
        public float[]? AdamM { get; set; }
        public float[]? AdamV { get; set; }
        public float[]? BiasM { get; set; }
        public float[]? BiasV { get; set; }
    }

    private sealed class NeuromorphicModelPackage
    {
        public int FormatVersion { get; set; } = InferenceFormatVersion;
        public int AdamStep { get; set; }
        public CognitiveConfig Config { get; set; } = new();
        public List<SerializedLayer> Layers { get; set; } = new();
        public float[]? MinIn { get; set; }
        public float[]? MaxIn { get; set; }
        public float[]? MinOut { get; set; }
        public float[]? MaxOut { get; set; }
    }

    public static void Save(
        NeuromorphicFeedforwardNetwork network,
        string baseFilePath,
        float[]? minIn = null,
        float[]? maxIn = null,
        float[]? minOut = null,
        float[]? maxOut = null)
        => SaveInternal(network, baseFilePath, includeOptimizerState: false, minIn, maxIn, minOut, maxOut);

    /// <summary>
    /// Guarda un checkpoint completo de entrenamiento (incluyendo <c>AdamStep</c>, <c>AdamM</c>, <c>AdamV</c>, <c>BiasM</c> y <c>BiasV</c>)
    /// para reanudar entrenamiento sin perder el estado del optimizador.
    /// </summary>
    public static void SaveCheckpoint(
        NeuromorphicFeedforwardNetwork network,
        string baseFilePath,
        float[]? minIn = null,
        float[]? maxIn = null,
        float[]? minOut = null,
        float[]? maxOut = null)
        => SaveInternal(network, baseFilePath, includeOptimizerState: true, minIn, maxIn, minOut, maxOut);

    private static void SaveInternal(
        NeuromorphicFeedforwardNetwork network,
        string baseFilePath,
        bool includeOptimizerState,
        float[]? minIn,
        float[]? maxIn,
        float[]? minOut,
        float[]? maxOut)
    {
        ArgumentNullException.ThrowIfNull(network);
        ArgumentException.ThrowIfNullOrWhiteSpace(baseFilePath);

        NeuromorphicModelPackage pkg = null!;
        network.ExecuteWithReadLock(() =>
        {
            pkg = new NeuromorphicModelPackage
            {
                FormatVersion = includeOptimizerState ? CheckpointFormatVersion : InferenceFormatVersion,
                AdamStep = includeOptimizerState ? network.AdamStep : 0,
                Config = network.Config,
                MinIn = minIn ?? (float[]?)network.MinIn?.Clone(),
                MaxIn = maxIn ?? (float[]?)network.MaxIn?.Clone(),
                MinOut = minOut ?? (float[]?)network.MinOut?.Clone(),
                MaxOut = maxOut ?? (float[]?)network.MaxOut?.Clone()
            };

            for (int l = 0; l < network.Layers.Count; l++)
            {
                var layer = network.Layers[l];
                var map = network.Maps[l];

                var sLayer = new SerializedLayer
                {
                    SourceSize = layer.InputDim,
                    TargetSize = layer.OutputDim,
                    Biases = (float[])layer.Biases.Clone(),
                    Weights = (float[])layer.Weights.Clone()
                };

                if (includeOptimizerState)
                {
                    if (layer.IsFullyConnected)
                    {
                        sLayer.AdamM = (float[])layer.AdamM.Clone();
                        sLayer.AdamV = (float[])layer.AdamV.Clone();
                    }
                    else
                    {
                        int denseLen = layer.OutputDim * layer.InputDim;
                        var denseM = new float[denseLen];
                        var denseV = new float[denseLen];
                        for (int j = 0; j < layer.OutputDim; j++)
                        {
                            int rowOffset = j * layer.InputDim;
                            for (int r = layer.RowOffsets![j]; r < layer.RowOffsets[j + 1]; r++)
                            {
                                int idx = rowOffset + layer.ColIndices![r];
                                denseM[idx] = layer.AdamM[r];
                                denseV[idx] = layer.AdamV[r];
                            }
                        }
                        sLayer.AdamM = denseM;
                        sLayer.AdamV = denseV;
                    }
                    sLayer.BiasM = (float[])layer.BiasM.Clone();
                    sLayer.BiasV = (float[])layer.BiasV.Clone();
                }

                foreach (var (src, dst) in map.Connections)
                {
                    sLayer.Connections.Add(new SerializedConnection { Source = src, Target = dst });
                }

                pkg.Layers.Add(sLayer);
            }
        });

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

    private static void ValidateFiniteArray(float[] arr, string fieldName)
    {
        for (int i = 0; i < arr.Length; i++)
        {
            if (!float.IsFinite(arr[i]))
                throw new InvalidDataException($"El campo '{fieldName}' contiene un valor no finito en el índice {i}.");
        }
    }

    public static NeuromorphicFeedforwardNetwork Load(string baseFilePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseFilePath);

        string jsonPath = baseFilePath.EndsWith(".json", StringComparison.OrdinalIgnoreCase)
            ? baseFilePath
            : baseFilePath + ".json";

        if (!File.Exists(jsonPath))
            throw new FileNotFoundException("Archivo de modelo neuromórfico no encontrado.", jsonPath);

        var pkg = JsonSerializer.Deserialize<NeuromorphicModelPackage>(
            File.ReadAllText(jsonPath),
            new JsonSerializerOptions { PropertyNameCaseInsensitive = true })
            ?? throw new InvalidOperationException("No se pudo deserializar el modelo neuromórfico.");

        if (pkg.FormatVersion != InferenceFormatVersion && pkg.FormatVersion != CheckpointFormatVersion)
            throw new InvalidDataException($"Versión de formato no soportada: {pkg.FormatVersion}.");
        if (pkg.Layers == null || pkg.Layers.Count == 0)
            throw new InvalidDataException("El modelo deserializado no contiene capas.");
        if (pkg.AdamStep < 0)
            throw new InvalidDataException($"AdamStep inválido: {pkg.AdamStep}.");

        var maps = new List<NeuromorphicLayerMap>(pkg.Layers.Count);
        foreach (var sl in pkg.Layers)
        {
            if (sl == null)
                throw new InvalidDataException("El modelo contiene una capa nula.");
            if (sl.Connections == null || sl.Connections.Count == 0)
                throw new InvalidDataException("La capa deserializada no contiene conexiones.");
            var conns = new List<(int, int)>(sl.Connections.Count);
            foreach (var c in sl.Connections)
                conns.Add((c.Source, c.Target));

            maps.Add(new NeuromorphicLayerMap(sl.SourceSize, sl.TargetSize, conns));
        }

        var network = new NeuromorphicFeedforwardNetwork(maps, pkg.Config);

        for (int l = 0; l < network.Layers.Count; l++)
        {
            var layer = network.Layers[l];
            var sl = pkg.Layers[l];

            if (sl.Biases == null || sl.Biases.Length != layer.OutputDim)
                throw new InvalidDataException($"Capa {l}: longitud de Biases ({sl.Biases?.Length ?? 0}) no coincide con OutputDim ({layer.OutputDim}).");
            int expectedWLen = layer.OutputDim * layer.InputDim;
            if (sl.Weights == null || sl.Weights.Length != expectedWLen)
                throw new InvalidDataException($"Capa {l}: longitud de Weights ({sl.Weights?.Length ?? 0}) no coincide con {expectedWLen}.");

            ValidateFiniteArray(sl.Biases, $"Layers[{l}].Biases");
            ValidateFiniteArray(sl.Weights, $"Layers[{l}].Weights");

            Array.Copy(sl.Biases, layer.Biases, layer.OutputDim);
            if (layer.IsFullyConnected)
            {
                Array.Copy(sl.Weights, layer.RawWeights, expectedWLen);
            }
            else
            {
                for (int j = 0; j < layer.OutputDim; j++)
                {
                    int rowOffset = j * layer.InputDim;
                    for (int r = layer.RowOffsets![j]; r < layer.RowOffsets[j + 1]; r++)
                        layer.RawWeights[r] = sl.Weights[rowOffset + layer.ColIndices![r]];
                }
            }
            layer.SyncTransposedWeights();

            if (pkg.FormatVersion == CheckpointFormatVersion)
            {
                if (sl.AdamM == null || sl.AdamM.Length != expectedWLen)
                    throw new InvalidDataException($"Capa {l}: longitud de AdamM inválida en checkpoint.");
                if (sl.AdamV == null || sl.AdamV.Length != expectedWLen)
                    throw new InvalidDataException($"Capa {l}: longitud de AdamV inválida en checkpoint.");
                if (sl.BiasM == null || sl.BiasM.Length != layer.BiasM.Length)
                    throw new InvalidDataException($"Capa {l}: longitud de BiasM inválida en checkpoint.");
                if (sl.BiasV == null || sl.BiasV.Length != layer.BiasV.Length)
                    throw new InvalidDataException($"Capa {l}: longitud de BiasV inválida en checkpoint.");

                ValidateFiniteArray(sl.AdamM, $"Layers[{l}].AdamM");
                ValidateFiniteArray(sl.AdamV, $"Layers[{l}].AdamV");
                ValidateFiniteArray(sl.BiasM, $"Layers[{l}].BiasM");
                ValidateFiniteArray(sl.BiasV, $"Layers[{l}].BiasV");

                if (layer.IsFullyConnected)
                {
                    Array.Copy(sl.AdamM, layer.AdamM, expectedWLen);
                    Array.Copy(sl.AdamV, layer.AdamV, expectedWLen);
                }
                else
                {
                    for (int j = 0; j < layer.OutputDim; j++)
                    {
                        int rowOffset = j * layer.InputDim;
                        for (int r = layer.RowOffsets![j]; r < layer.RowOffsets[j + 1]; r++)
                        {
                            int idx = rowOffset + layer.ColIndices![r];
                            layer.AdamM[r] = sl.AdamM[idx];
                            layer.AdamV[r] = sl.AdamV[idx];
                        }
                    }
                }
                Array.Copy(sl.BiasM, layer.BiasM, layer.BiasM.Length);
                Array.Copy(sl.BiasV, layer.BiasV, layer.BiasV.Length);
            }
        }

        int expectedIn = network.Layers[0].InputDim;
        int expectedOut = network.Layers[^1].OutputDim;
        if ((pkg.MinIn == null) != (pkg.MaxIn == null) ||
            (pkg.MinIn != null && (pkg.MinIn.Length != expectedIn || pkg.MaxIn!.Length != expectedIn)))
            throw new InvalidDataException($"Las escalas MinIn/MaxIn deben ser nulas o tener longitud {expectedIn}.");
        if ((pkg.MinOut == null) != (pkg.MaxOut == null) ||
            (pkg.MinOut != null && (pkg.MinOut.Length != expectedOut || pkg.MaxOut!.Length != expectedOut)))
            throw new InvalidDataException($"Las escalas MinOut/MaxOut deben ser nulas o tener longitud {expectedOut}.");

        if (pkg.MinIn != null)
        {
            ValidateFiniteArray(pkg.MinIn, nameof(pkg.MinIn));
            ValidateFiniteArray(pkg.MaxIn!, nameof(pkg.MaxIn));
        }
        if (pkg.MinOut != null)
        {
            ValidateFiniteArray(pkg.MinOut, nameof(pkg.MinOut));
            ValidateFiniteArray(pkg.MaxOut!, nameof(pkg.MaxOut));
        }

        network.AdamStep = pkg.FormatVersion == CheckpointFormatVersion ? pkg.AdamStep : 0;
        network.MinIn = pkg.MinIn;
        network.MaxIn = pkg.MaxIn;
        network.MinOut = pkg.MinOut;
        network.MaxOut = pkg.MaxOut;

        return network;
    }

    private const uint BinaryMagic = 0x4B333031; // "103K"
    private const byte BinaryFormatVersion = 2;

    /// <summary>
    /// Guarda el modelo en formato binario compacto (<c>.103k</c>) para inferencia,
    /// omitiendo JSON y estado del optimizador (con cuantización <c>int8</c> opcional).
    /// </summary>
    public static void SaveBinary(
        NeuromorphicFeedforwardNetwork network,
        string filePath,
        bool quantizeInt8 = false,
        float[]? minIn = null,
        float[]? maxIn = null,
        float[]? minOut = null,
        float[]? maxOut = null)
        => SaveBinaryInternal(network, filePath, includeOptimizerState: false, quantizeInt8, minIn, maxIn, minOut, maxOut);

    /// <summary>
    /// Guarda un checkpoint binario compacto (<c>.103k</c>) incluyendo el estado de Adam para reanudar entrenamiento.
    /// </summary>
    public static void SaveBinaryCheckpoint(
        NeuromorphicFeedforwardNetwork network,
        string filePath,
        float[]? minIn = null,
        float[]? maxIn = null,
        float[]? minOut = null,
        float[]? maxOut = null)
        => SaveBinaryInternal(network, filePath, includeOptimizerState: true, quantizeInt8: false, minIn, maxIn, minOut, maxOut);

    private static string ResolveBinaryPath(string filePath)
        => filePath.EndsWith(".103k", StringComparison.OrdinalIgnoreCase) ? filePath : filePath + ".103k";

    private static void SaveBinaryInternal(
        NeuromorphicFeedforwardNetwork network,
        string filePath,
        bool includeOptimizerState,
        bool quantizeInt8,
        float[]? minIn,
        float[]? maxIn,
        float[]? minOut,
        float[]? maxOut)
    {
        ArgumentNullException.ThrowIfNull(network);
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);

        string path = ResolveBinaryPath(filePath);
        string dir = Path.GetDirectoryName(Path.GetFullPath(path)) ?? ".";
        Directory.CreateDirectory(dir);
        string tmpPath = Path.Combine(dir, $".{Path.GetFileName(path)}.{Guid.NewGuid():N}.tmp");

        try
        {
            network.ExecuteWithReadLock(() =>
            {
                using var fs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None);
                using var bw = new BinaryWriter(fs);

                bw.Write(BinaryMagic);
                bw.Write(BinaryFormatVersion);
                byte flags = (byte)((includeOptimizerState ? 1 : 0) | (quantizeInt8 ? 2 : 0));
                bw.Write(flags);
                bw.Write(includeOptimizerState ? network.AdamStep : 0);

                var cfg = network.Config;
                bw.Write(cfg.BaseThreshold);
                bw.Write(cfg.MembraneDecay);
                bw.Write(cfg.LateralInhibitionFactor);
                bw.Write(cfg.ThresholdAdaptationRate);
                bw.Write(cfg.ThresholdDecay);
                bw.Write(cfg.MaxDeliberationSteps);
                bw.Write(cfg.EarlyExitConfidenceThreshold);
                bw.Write(cfg.TimeWindow);
                bw.Write((byte)cfg.ExecutionMode);
                bw.Write((byte)cfg.EncodingMode);
                bw.Write(cfg.GlobalEncodingScale);
                bw.Write(cfg.EnableStdpDepression);

                WriteNullableFloatArray(bw, minIn ?? network.MinIn);
                WriteNullableFloatArray(bw, maxIn ?? network.MaxIn);
                WriteNullableFloatArray(bw, minOut ?? network.MinOut);
                WriteNullableFloatArray(bw, maxOut ?? network.MaxOut);

                bw.Write(network.Layers.Count);
                for (int l = 0; l < network.Layers.Count; l++)
                {
                    var layer = network.Layers[l];
                    var map = network.Maps[l];

                    bw.Write(layer.InputDim);
                    bw.Write(layer.OutputDim);
                    bw.Write(layer.IsFullyConnected);

                    if (layer.IsFullyConnected)
                    {
                        WriteWeightSlice(bw, layer.RawWeights, quantizeInt8);
                    }
                    else
                    {
                        // Binary v2: compact CSR (RowOffsets + ushort/int32 ColIndices + RawWeights already in CSR order)
                        int activeCount = layer.ActiveConnectionCount;
                        bool useUshortCols = layer.InputDim <= ushort.MaxValue;
                        bw.Write(activeCount);
                        bw.Write(useUshortCols);

                        int[] rowOffsets = layer.RowOffsets!;
                        for (int j = 0; j <= layer.OutputDim; j++)
                            bw.Write(rowOffsets[j]);

                        int[] colIndices = layer.ColIndices!;
                        if (useUshortCols)
                        {
                            for (int c = 0; c < activeCount; c++)
                                bw.Write((ushort)colIndices[c]);
                        }
                        else
                        {
                            for (int c = 0; c < activeCount; c++)
                                bw.Write(colIndices[c]);
                        }

                        WriteWeightSlice(bw, layer.RawWeights, quantizeInt8);
                    }

                    for (int j = 0; j < layer.OutputDim; j++)
                        bw.Write(layer.Biases[j]);

                    if (includeOptimizerState)
                    {
                        for (int i = 0; i < layer.AdamM.Length; i++) bw.Write(layer.AdamM[i]);
                        for (int i = 0; i < layer.AdamV.Length; i++) bw.Write(layer.AdamV[i]);
                        for (int j = 0; j < layer.OutputDim; j++) bw.Write(layer.BiasM[j]);
                        for (int j = 0; j < layer.OutputDim; j++) bw.Write(layer.BiasV[j]);
                    }
                }
            });

            File.Move(tmpPath, path, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch { }
            throw;
        }
    }

    private static void WriteNullableFloatArray(BinaryWriter bw, float[]? arr)
    {
        if (arr == null)
        {
            bw.Write(false);
            return;
        }
        bw.Write(true);
        bw.Write(arr.Length);
        for (int i = 0; i < arr.Length; i++)
            bw.Write(arr[i]);
    }

    private static void EnsureRemainingBytes(Stream stream, long requiredBytes, string context)
    {
        if (requiredBytes < 0 || requiredBytes > stream.Length - stream.Position)
            throw new InvalidDataException($"Datos binarios insuficientes o longitud corrupta al leer {context}.");
    }

    private static float[]? ReadNullableFloatArrayChecked(BinaryReader br, Stream stream, string name)
    {
        if (!br.ReadBoolean()) return null;
        int len = br.ReadInt32();
        if (len <= 0)
            throw new InvalidDataException($"{name}: longitud inválida ({len}).");
        EnsureRemainingBytes(stream, (long)len * sizeof(float), name);
        var arr = new float[len];
        for (int i = 0; i < len; i++)
        {
            float v = br.ReadSingle();
            if (!float.IsFinite(v))
                throw new InvalidDataException($"{name}[{i}] contiene un valor no finito.");
            arr[i] = v;
        }
        return arr;
    }

    private static void WriteWeightSlice(BinaryWriter bw, float[] weights, bool quantizeInt8)
    {
        if (quantizeInt8)
        {
            float maxAbs = 0f;
            for (int i = 0; i < weights.Length; i++)
            {
                float a = MathF.Abs(weights[i]);
                if (a > maxAbs) maxAbs = a;
            }
            float scale = maxAbs > 0f ? maxAbs / 127f : 1f;
            bw.Write(scale);
            float invScale = 1f / scale;
            for (int i = 0; i < weights.Length; i++)
                bw.Write((sbyte)Math.Clamp(MathF.Round(weights[i] * invScale), -127f, 127f));
        }
        else
        {
            for (int i = 0; i < weights.Length; i++)
                bw.Write(weights[i]);
        }
    }

    private static void ReadWeightSlice(BinaryReader br, float[] dest, int count, bool quantizeInt8)
    {
        if (quantizeInt8)
        {
            float scale = br.ReadSingle();
            if (!float.IsFinite(scale) || scale <= 0f)
                throw new InvalidDataException("Escala de cuantización binaria inválida.");
            for (int i = 0; i < count; i++)
                dest[i] = br.ReadSByte() * scale;
        }
        else
        {
            for (int i = 0; i < count; i++)
            {
                float w = br.ReadSingle();
                if (!float.IsFinite(w))
                    throw new InvalidDataException($"Peso binario no finito en índice {i}.");
                dest[i] = w;
            }
        }
    }

    /// <summary>
    /// Carga un modelo desde formato binario compacto (<c>.103k</c>).
    /// </summary>
    public static NeuromorphicFeedforwardNetwork LoadBinary(string filePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        string path = File.Exists(filePath) ? filePath : ResolveBinaryPath(filePath);
        if (!File.Exists(path))
            throw new FileNotFoundException("No se encontró el archivo binario del modelo.", path);

        try
        {
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            using var br = new BinaryReader(fs);

            uint magic = br.ReadUInt32();
            if (magic != BinaryMagic)
                throw new InvalidDataException("Encabezado binario inválido (no es un modelo 103K).");

            byte version = br.ReadByte();
            if (version != 1 && version != BinaryFormatVersion)
                throw new InvalidDataException($"Versión binaria no soportada: {version}.");

            byte flags = br.ReadByte();
            bool includeOptimizerState = (flags & 1) != 0;
            bool quantizeInt8 = (flags & 2) != 0;
            int adamStep = br.ReadInt32();

            var cfg = new CognitiveConfig
            {
                BaseThreshold = br.ReadSingle(),
                MembraneDecay = br.ReadSingle(),
                LateralInhibitionFactor = br.ReadSingle(),
                ThresholdAdaptationRate = br.ReadSingle(),
                ThresholdDecay = br.ReadSingle(),
                MaxDeliberationSteps = br.ReadInt32(),
                EarlyExitConfidenceThreshold = br.ReadSingle(),
                TimeWindow = br.ReadSingle(),
                ExecutionMode = (NeuromorphicExecutionMode)br.ReadByte(),
                EncodingMode = (TimeToFirstSpikeMode)br.ReadByte(),
                GlobalEncodingScale = br.ReadSingle(),
                EnableStdpDepression = br.ReadBoolean()
            };

            float[]? minIn = ReadNullableFloatArrayChecked(br, fs, nameof(minIn));
            float[]? maxIn = ReadNullableFloatArrayChecked(br, fs, nameof(maxIn));
            float[]? minOut = ReadNullableFloatArrayChecked(br, fs, nameof(minOut));
            float[]? maxOut = ReadNullableFloatArrayChecked(br, fs, nameof(maxOut));

            int layerCount = br.ReadInt32();
            if (layerCount <= 0)
                throw new InvalidDataException("El modelo binario no contiene capas válidas.");
            EnsureRemainingBytes(fs, (long)layerCount * 9, "encabezados de capas");

            var maps = new List<NeuromorphicLayerMap>(layerCount);
            var layerPayloads = new List<(bool IsFull, List<(int Src, int Dst)>? SparseConns, float[] Weights, float[] Biases, float[]? AdamM, float[]? AdamV, float[]? BiasM, float[]? BiasV)>(layerCount);

            for (int l = 0; l < layerCount; l++)
            {
                int inDim = br.ReadInt32();
                int outDim = br.ReadInt32();
                if (inDim <= 0 || outDim <= 0)
                    throw new InvalidDataException($"Capa {l}: dimensiones inválidas ({inDim}x{outDim}).");

                bool isFull = br.ReadBoolean();
                List<(int Src, int Dst)>? sparseConns = null;
                float[] weights;

                if (isFull)
                {
                    long totalLong = (long)inDim * outDim;
                    if (totalLong > int.MaxValue)
                        throw new InvalidDataException($"Capa {l}: tamaño de matriz densa excede el límite soportado.");
                    int total = (int)totalLong;
                    long weightBytes = quantizeInt8 ? sizeof(float) + totalLong : totalLong * sizeof(float);
                    EnsureRemainingBytes(fs, weightBytes, $"pesos densos de capa {l}");
                    weights = new float[total];
                    ReadWeightSlice(br, weights, total, quantizeInt8);
                    maps.Add(new NeuromorphicLayerMap(inDim, outDim));
                }
                else
                {
                    int activeCount = br.ReadInt32();
                    long maxPossible = (long)inDim * outDim;
                    if (activeCount <= 0 || activeCount > maxPossible)
                        throw new InvalidDataException($"Capa {l}: activeCount inválido ({activeCount} para {inDim}x{outDim}).");
                    if (version == 1)
                    {
                        EnsureRemainingBytes(fs, (long)activeCount * 2 * sizeof(int), $"conexiones v1 de capa {l}");
                        sparseConns = new List<(int Src, int Dst)>(activeCount);
                        for (int c = 0; c < activeCount; c++)
                        {
                            int src = br.ReadInt32();
                            int dst = br.ReadInt32();
                            if (src < 0 || src >= inDim || dst < 0 || dst >= outDim)
                                throw new InvalidDataException($"Capa {l}: conexión fuera de rango ({src}->{dst}).");
                            sparseConns.Add((src, dst));
                        }
                    }
                    else
                    {
                        bool useUshortCols = br.ReadBoolean();
                        EnsureRemainingBytes(fs, (long)(outDim + 1) * sizeof(int), $"RowOffsets CSR de capa {l}");
                        var rowOffsets = new int[outDim + 1];
                        for (int j = 0; j <= outDim; j++)
                            rowOffsets[j] = br.ReadInt32();
                        if (rowOffsets[0] != 0 || rowOffsets[outDim] != activeCount)
                            throw new InvalidDataException($"Capa {l}: encabezados CSR inválidos.");

                        int colBytesPerItem = useUshortCols ? sizeof(ushort) : sizeof(int);
                        EnsureRemainingBytes(fs, (long)activeCount * colBytesPerItem, $"ColIndices CSR de capa {l}");
                        sparseConns = new List<(int Src, int Dst)>(activeCount);

                        for (int j = 0; j < outDim; j++)
                        {
                            int start = rowOffsets[j];
                            int end = rowOffsets[j + 1];
                            if (end < start || end > activeCount)
                                throw new InvalidDataException($"Capa {l}: desplazamiento CSR inválido en fila {j}.");
                            int prevSrc = -1;
                            for (int c = start; c < end; c++)
                            {
                                int src = useUshortCols ? br.ReadUInt16() : br.ReadInt32();
                                if (src < 0 || src >= inDim)
                                    throw new InvalidDataException($"Capa {l}: índice CSR fuera de rango ({src}).");
                                if (src <= prevSrc)
                                    throw new InvalidDataException($"Capa {l}: índice CSR duplicado o desordenado ({src} en fila {j}).");
                                prevSrc = src;
                                sparseConns.Add((src, j));
                            }
                        }
                    }
                    long weightBytes = quantizeInt8 ? sizeof(float) + (long)activeCount : (long)activeCount * sizeof(float);
                    EnsureRemainingBytes(fs, weightBytes, $"pesos dispersos de capa {l}");
                    weights = new float[activeCount];
                    ReadWeightSlice(br, weights, activeCount, quantizeInt8);
                    maps.Add(new NeuromorphicLayerMap(inDim, outDim, sparseConns));
                }

                EnsureRemainingBytes(fs, (long)outDim * sizeof(float), $"biases de capa {l}");
                var biases = new float[outDim];
                for (int j = 0; j < outDim; j++)
                {
                    float b = br.ReadSingle();
                    if (!float.IsFinite(b))
                        throw new InvalidDataException($"Capa {l}: bias no finito en índice {j}.");
                    biases[j] = b;
                }

                float[]? adamM = null, adamV = null, biasM = null, biasV = null;
                if (includeOptimizerState)
                {
                    int optLen = isFull ? inDim * outDim : sparseConns!.Count;
                    EnsureRemainingBytes(fs, ((long)optLen * 2 + (long)outDim * 2) * sizeof(float), $"estado Adam de capa {l}");
                    adamM = new float[optLen];
                    adamV = new float[optLen];
                    if (isFull || version >= 2)
                    {
                        for (int i = 0; i < optLen; i++) adamM[i] = br.ReadSingle();
                        for (int i = 0; i < optLen; i++) adamV[i] = br.ReadSingle();
                    }
                    else
                    {
                        for (int i = 0; i < optLen; i++)
                        {
                            adamM[i] = br.ReadSingle();
                            adamV[i] = br.ReadSingle();
                        }
                    }
                    biasM = new float[outDim];
                    biasV = new float[outDim];
                    for (int j = 0; j < outDim; j++) biasM[j] = br.ReadSingle();
                    for (int j = 0; j < outDim; j++) biasV[j] = br.ReadSingle();
                }

                layerPayloads.Add((isFull, sparseConns, weights, biases, adamM, adamV, biasM, biasV));
            }

            if (fs.Position != fs.Length)
                throw new InvalidDataException("El archivo binario contiene bytes sobrantes inesperados.");

            var network = new NeuromorphicFeedforwardNetwork(maps, cfg);
            for (int l = 0; l < layerCount; l++)
            {
                var layer = network.Layers[l];
                var p = layerPayloads[l];
                Array.Copy(p.Biases, layer.Biases, layer.Biases.Length);

                if (p.IsFull)
                {
                    Array.Copy(p.Weights, layer.RawWeights, layer.RawWeights.Length);
                    if (includeOptimizerState)
                    {
                        Array.Copy(p.AdamM!, layer.AdamM, layer.AdamM.Length);
                        Array.Copy(p.AdamV!, layer.AdamV, layer.AdamV.Length);
                    }
                }
                else
                {
                    var conns = p.SparseConns!;
                    for (int c = 0; c < conns.Count; c++)
                    {
                        int sIdx = layer.FindSparseIndex(conns[c].Src, conns[c].Dst);
                        if (sIdx >= 0)
                        {
                            layer.RawWeights[sIdx] = p.Weights[c];
                            if (includeOptimizerState)
                            {
                                layer.AdamM[sIdx] = p.AdamM![c];
                                layer.AdamV[sIdx] = p.AdamV![c];
                            }
                        }
                    }
                }

                if (includeOptimizerState)
                {
                    Array.Copy(p.BiasM!, layer.BiasM, layer.BiasM.Length);
                    Array.Copy(p.BiasV!, layer.BiasV, layer.BiasV.Length);
                }

                layer.SyncTransposedWeights();
            }

            int expectedIn = network.Layers[0].InputDim;
            int expectedOut = network.Layers[^1].OutputDim;
            if ((minIn == null) != (maxIn == null) ||
                (minIn != null && (minIn.Length != expectedIn || maxIn!.Length != expectedIn)))
                throw new InvalidDataException($"Las escalas MinIn/MaxIn deben ser nulas o tener longitud {expectedIn}.");
            if ((minOut == null) != (maxOut == null) ||
                (minOut != null && (minOut.Length != expectedOut || maxOut!.Length != expectedOut)))
                throw new InvalidDataException($"Las escalas MinOut/MaxOut deben ser nulas o tener longitud {expectedOut}.");

            if (minIn != null)
            {
                ValidateFiniteArray(minIn, nameof(minIn));
                ValidateFiniteArray(maxIn!, nameof(maxIn));
            }
            if (minOut != null)
            {
                ValidateFiniteArray(minOut, nameof(minOut));
                ValidateFiniteArray(maxOut!, nameof(maxOut));
            }

            network.AdamStep = includeOptimizerState ? adamStep : 0;
            network.MinIn = minIn;
            network.MaxIn = maxIn;
            network.MinOut = minOut;
            network.MaxOut = maxOut;

            return network;
        }
        catch (EndOfStreamException ex)
        {
            throw new InvalidDataException("El archivo binario del modelo está truncado o corrupto.", ex);
        }
    }
}
