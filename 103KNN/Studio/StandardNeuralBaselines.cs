using System;
using System.Collections.Generic;
using System.Linq;
using NowLib;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace _103KNN.Studio;

/// <summary>
/// MLP estándar de TorchSharp usando capas nativas nn.Linear (sin máscaras de topología).
/// Sirve como referente directo de una red feedforward estándar de PyTorch.
/// </summary>
public sealed class StandardMlpNetwork : nn.Module<Tensor, Tensor>
{
    private readonly Sequential _seq;

    public StandardMlpNetwork(IReadOnlyList<int> layerSizes, IActivation activation) : base(nameof(StandardMlpNetwork))
    {
        var modules = new List<(string, nn.Module<Tensor, Tensor>)>();
        for (int i = 0; i < layerSizes.Count - 1; i++)
        {
            modules.Add(($"linear_{i}", nn.Linear(layerSizes[i], layerSizes[i + 1])));
            if (i < layerSizes.Count - 2)
            {
                modules.Add(($"act_{i}", new ActivationModuleWrapper(activation)));
            }
        }
        _seq = nn.Sequential(modules);
        register_module("seq", _seq);
    }

    public override Tensor forward(Tensor input) => _seq.forward(input);

    public float TrainStep(Tensor input, Tensor target, optim.Optimizer optimizer)
    {
        train();
        optimizer.zero_grad();
        using var pred = forward(input);
        using var loss = nn.functional.mse_loss(pred, target);
        loss.backward();
        optimizer.step();
        return loss.item<float>();
    }
}

/// <summary>
/// Arquitectura ResNet-Tabular (Gorishniy et al., NeurIPS 2021):
/// Proyección de entrada + bloques residuales con conexiones skip + cabeza de salida lineal.
/// </summary>
public sealed class ResNetTabularNetwork : nn.Module<Tensor, Tensor>
{
    private readonly Linear _inputProj;
    private readonly List<(Linear L1, Linear L2)> _blocks = new();
    private readonly Linear _head;

    public ResNetTabularNetwork(int inputDim, int hiddenWidth, int outputDim, int numBlocks = 2)
        : base(nameof(ResNetTabularNetwork))
    {
        int width = Math.Max(8, hiddenWidth);
        _inputProj = nn.Linear(inputDim, width);
        register_module("in_proj", _inputProj);

        for (int b = 0; b < numBlocks; b++)
        {
            var l1 = nn.Linear(width, width);
            var l2 = nn.Linear(width, width);
            _blocks.Add((l1, l2));
            register_module($"block_{b}_l1", l1);
            register_module($"block_{b}_l2", l2);
        }

        _head = nn.Linear(width, outputDim);
        register_module("head", _head);
    }

    public override Tensor forward(Tensor input)
    {
        using var h0 = _inputProj.forward(input);
        Tensor h = nn.functional.relu(h0);

        foreach (var (l1, l2) in _blocks)
        {
            using var z1 = l1.forward(h);
            using var a1 = nn.functional.relu(z1);
            using var z2 = l2.forward(a1);
            var next = h.add(z2);
            h.Dispose();
            h = nn.functional.relu(next);
            next.Dispose();
        }

        var outTensor = _head.forward(h);
        h.Dispose();
        return outTensor;
    }

    public float TrainStep(Tensor input, Tensor target, optim.Optimizer optimizer)
    {
        train();
        optimizer.zero_grad();
        using var pred = forward(input);
        using var loss = nn.functional.mse_loss(pred, target);
        loss.backward();
        optimizer.step();
        return loss.item<float>();
    }
}

/// <summary>
/// Red recurrente LSTM estándar de TorchSharp para series temporales (ventana de 5 pasos) o secuencias.
/// </summary>
public sealed class LstmTabularNetwork : nn.Module<Tensor, Tensor>
{
    private readonly LSTM _lstm;
    private readonly Linear _head;

    public LstmTabularNetwork(int inputDim, int hiddenDim, int outputDim) : base(nameof(LstmTabularNetwork))
    {
        int h = Math.Max(8, hiddenDim);
        _lstm = nn.LSTM(inputDim, h, numLayers: 1, batchFirst: true);
        _head = nn.Linear(h, outputDim);
        register_module("lstm", _lstm);
        register_module("head", _head);
    }

    public override Tensor forward(Tensor input)
    {
        var (output, _, _) = _lstm.forward(input);
        using (output)
        {
            long seqLen = output.shape[1];
            using var lastStep = output.select(1, seqLen - 1);
            return _head.forward(lastStep);
        }
    }

    public float TrainStep(Tensor input, Tensor target, optim.Optimizer optimizer)
    {
        train();
        optimizer.zero_grad();
        using var pred = forward(input);
        using var loss = nn.functional.mse_loss(pred, target);
        loss.backward();
        optimizer.step();
        return loss.item<float>();
    }
}

internal sealed class ActivationModuleWrapper : nn.Module<Tensor, Tensor>
{
    private readonly IActivation _activation;
    public ActivationModuleWrapper(IActivation activation) : base(nameof(ActivationModuleWrapper))
        => _activation = activation;
    public override Tensor forward(Tensor input) => _activation.Activate(input);
}

/// <summary>
/// MLP nativo en C# puro con Vector&lt;float&gt; SIMD (denso) o CSR (disperso) y Adam, sin sobrecoste FFI de TorchSharp.
/// </summary>
public sealed class PureCSharpSimdMlpNetwork
{
    private readonly int[] _sizes;
    private readonly bool[] _isFull;
    private readonly float[][] _weights;
    private readonly float[][] _biases;
    private readonly float[][] _adamM;
    private readonly float[][] _adamV;
    private readonly float[][] _biasM;
    private readonly float[][] _biasV;
    private readonly int[]?[] _csrRowOffsets;
    private readonly int[]?[] _csrColIndices;
    private readonly float[][] _acts;
    private readonly float[][] _nets;
    private readonly float[][] _deltas;
    private readonly float[][] _gradW;
    private readonly float[][] _gradB;
    private int _adamStep;

    public long ParameterCount { get; }

    public PureCSharpSimdMlpNetwork(IReadOnlyList<ConnectionMap> maps, int seed)
    {
        int layers = maps.Count;
        _sizes = new int[layers + 1];
        _sizes[0] = maps[0].SourceSize;
        for (int l = 0; l < layers; l++) _sizes[l + 1] = maps[l].TargetSize;

        _isFull = new bool[layers];
        _weights = new float[layers][];
        _biases = new float[layers][];
        _adamM = new float[layers][];
        _adamV = new float[layers][];
        _biasM = new float[layers][];
        _biasV = new float[layers][];
        _csrRowOffsets = new int[layers][];
        _csrColIndices = new int[layers][];
        _acts = new float[layers + 1][];
        _nets = new float[layers][];
        _deltas = new float[layers][];
        _gradW = new float[layers][];
        _gradB = new float[layers][];

        _acts[0] = new float[_sizes[0]];
        var rng = new Random(seed);
        long totalParams = 0;

        for (int l = 0; l < layers; l++)
        {
            int inD = _sizes[l], outD = _sizes[l + 1];
            _acts[l + 1] = new float[outD];
            _nets[l] = new float[outD];
            _deltas[l] = new float[outD];
            _biases[l] = new float[outD];
            _biasM[l] = new float[outD];
            _biasV[l] = new float[outD];
            _gradB[l] = new float[outD];

            var map = maps[l];
            bool full = map.Connections.Count == 0 || map.Connections.Count >= inD * outD;
            _isFull[l] = full;
            float scale = MathF.Sqrt(2.0f / Math.Max(inD, 1));

            if (full)
            {
                int nW = inD * outD;
                _weights[l] = new float[nW];
                for (int i = 0; i < nW; i++)
                    _weights[l][i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
                _adamM[l] = new float[nW];
                _adamV[l] = new float[nW];
                _gradW[l] = new float[nW];
                totalParams += nW + outD;
            }
            else
            {
                var byRow = new List<int>[outD];
                for (int j = 0; j < outD; j++) byRow[j] = new List<int>();
                foreach (var conn in map.Connections) byRow[conn.Target].Add(conn.Source);
                for (int j = 0; j < outD; j++) byRow[j].Sort();

                var rOff = new int[outD + 1];
                var cols = new List<int>(map.Connections.Count);
                for (int j = 0; j < outD; j++)
                {
                    rOff[j] = cols.Count;
                    cols.AddRange(byRow[j]);
                }
                rOff[outD] = cols.Count;
                _csrRowOffsets[l] = rOff;
                _csrColIndices[l] = cols.ToArray();

                int nW = cols.Count;
                _weights[l] = new float[nW];
                for (int i = 0; i < nW; i++)
                    _weights[l][i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
                _adamM[l] = new float[nW];
                _adamV[l] = new float[nW];
                _gradW[l] = new float[nW];
                totalParams += nW + outD;
            }
        }
        ParameterCount = totalParams;
    }

    public void PredictInto(ReadOnlySpan<float> input, Span<float> destination)
    {
        input.CopyTo(_acts[0]);
        int layers = _weights.Length;
        int vecLen = System.Numerics.Vector<float>.Count;

        for (int l = 0; l < layers; l++)
        {
            int inD = _sizes[l], outD = _sizes[l + 1];
            float[] prev = _acts[l];
            float[] curr = _acts[l + 1];
            float[] net = _nets[l];
            float[] w = _weights[l];
            float[] b = _biases[l];
            bool isOut = (l == layers - 1);

            if (_isFull[l])
            {
                for (int j = 0; j < outD; j++)
                {
                    int row = j * inD;
                    float sum = b[j];
                    int i = 0;
                    if (System.Numerics.Vector.IsHardwareAccelerated && inD >= vecLen)
                    {
                        var vSum = System.Numerics.Vector<float>.Zero;
                        for (; i <= inD - vecLen; i += vecLen)
                            vSum += new System.Numerics.Vector<float>(w, row + i) * new System.Numerics.Vector<float>(prev, i);
                        sum += System.Numerics.Vector.Sum(vSum);
                    }
                    for (; i < inD; i++) sum += w[row + i] * prev[i];
                    net[j] = sum;
                    curr[j] = isOut ? (1.2f / (1.0f + MathF.Exp(-Math.Clamp(sum, -20f, 20f))) - 0.1f) : (sum > 0f ? sum : 0.1f * sum);
                }
            }
            else
            {
                int[] rOff = _csrRowOffsets[l]!;
                int[] cIdx = _csrColIndices[l]!;
                for (int j = 0; j < outD; j++)
                {
                    float sum = b[j];
                    int end = rOff[j + 1];
                    for (int r = rOff[j]; r < end; r++) sum += w[r] * prev[cIdx[r]];
                    net[j] = sum;
                    curr[j] = isOut ? (1.2f / (1.0f + MathF.Exp(-Math.Clamp(sum, -20f, 20f))) - 0.1f) : (sum > 0f ? sum : 0.1f * sum);
                }
            }
        }
        _acts[^1].AsSpan().CopyTo(destination);
    }

    public float TrainBatch(float[][] inputs, float[][] targets, float lr)
    {
        int batchSize = inputs.Length;
        int layers = _weights.Length;
        int outDim = _sizes[^1];
        for (int l = 0; l < layers; l++) { Array.Clear(_gradW[l]); Array.Clear(_gradB[l]); }

        double totalMse = 0;
        Span<float> outBuf = stackalloc float[outDim];
        for (int s = 0; s < batchSize; s++)
        {
            PredictInto(inputs[s], outBuf);
            float[] outAct = _acts[layers];
            float[] tgt = targets[s];

            for (int j = 0; j < outDim; j++)
            {
                float err = outAct[j] - tgt[j];
                totalMse += err * err;
                float sig = (outAct[j] + 0.1f) / 1.2f;
                _deltas[layers - 1][j] = (2.0f * err / outDim) * (1.2f * sig * (1.0f - sig));
            }

            for (int l = layers - 1; l >= 0; l--)
            {
                int inD = _sizes[l], outD = _sizes[l + 1];
                float[] delta = _deltas[l];
                float[] prev = _acts[l];
                float[] gw = _gradW[l];
                float[] gb = _gradB[l];
                float[] w = _weights[l];
                float[]? prevDelta = l > 0 ? _deltas[l - 1] : null;
                if (prevDelta != null) Array.Clear(prevDelta);

                if (_isFull[l])
                {
                    for (int j = 0; j < outD; j++)
                    {
                        float dJ = delta[j];
                        gb[j] += dJ;
                        int row = j * inD;
                        for (int i = 0; i < inD; i++)
                        {
                            gw[row + i] += dJ * prev[i];
                            if (prevDelta != null) prevDelta[i] += dJ * w[row + i];
                        }
                    }
                }
                else
                {
                    int[] rOff = _csrRowOffsets[l]!;
                    int[] cIdx = _csrColIndices[l]!;
                    for (int j = 0; j < outD; j++)
                    {
                        float dJ = delta[j];
                        gb[j] += dJ;
                        int end = rOff[j + 1];
                        for (int r = rOff[j]; r < end; r++)
                        {
                            int i = cIdx[r];
                            gw[r] += dJ * prev[i];
                            if (prevDelta != null) prevDelta[i] += dJ * w[r];
                        }
                    }
                }

                if (prevDelta != null)
                {
                    float[] pNet = _nets[l - 1];
                    for (int i = 0; i < inD; i++) prevDelta[i] *= pNet[i] > 0f ? 1.0f : 0.1f;
                }
            }
        }

        _adamStep++;
        float invB = 1.0f / batchSize;
        float bc1 = 1.0f - MathF.Pow(0.9f, _adamStep);
        float bc2 = 1.0f - MathF.Pow(0.999f, _adamStep);
        for (int l = 0; l < layers; l++)
        {
            float[] w = _weights[l], gw = _gradW[l], m = _adamM[l], v = _adamV[l];
            for (int i = 0; i < w.Length; i++)
            {
                float g = Math.Clamp(gw[i] * invB, -1f, 1f);
                m[i] = 0.9f * m[i] + 0.1f * g;
                v[i] = 0.999f * v[i] + 0.001f * g * g;
                w[i] -= lr * (m[i] / bc1) / (MathF.Sqrt(v[i] / bc2) + 1e-8f);
            }
            float[] b = _biases[l], gb = _gradB[l], bm = _biasM[l], bv = _biasV[l];
            for (int j = 0; j < b.Length; j++)
            {
                float g = Math.Clamp(gb[j] * invB, -1f, 1f);
                bm[j] = 0.9f * bm[j] + 0.1f * g;
                bv[j] = 0.999f * bv[j] + 0.001f * g * g;
                b[j] -= lr * (bm[j] / bc1) / (MathF.Sqrt(bv[j] / bc2) + 1e-8f);
            }
        }
        return (float)(totalMse / (batchSize * outDim));
    }
}
