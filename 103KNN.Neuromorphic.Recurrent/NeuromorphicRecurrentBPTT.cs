using System;
using System.Collections.Generic;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Training;

namespace _103KNN.Neuromorphic.Recurrent;

/// <summary>
/// Simple BPTT trainer for NeuromorphicRecurrentNetwork.
/// Uses finite differences for gradient approximation (simpler, no reflection needed).
/// </summary>
public sealed class NeuromorphicRecurrentBPTT : IDisposable
{
    private readonly NeuromorphicRecurrentNetwork _network;
    private readonly float _learningRate;
    private readonly int _truncationLength;
    private readonly float _stdpRate;

    public NeuromorphicRecurrentBPTT(
        NeuromorphicRecurrentNetwork network,
        float learningRate = 0.005f,
        int truncationLength = 20,
        float stdpRate = 0f)
    {
        _network = network ?? throw new ArgumentNullException(nameof(network));
        if (!float.IsFinite(learningRate) || learningRate <= 0f)
            throw new ArgumentOutOfRangeException(nameof(learningRate));
        if (!float.IsFinite(stdpRate) || stdpRate < 0f)
            throw new ArgumentOutOfRangeException(nameof(stdpRate));
        _learningRate = learningRate;
        _truncationLength = Math.Max(1, truncationLength);
        _stdpRate = stdpRate;
    }

    /// <summary>
    /// Trains on a sequence using truncated Backpropagation Through Time (BPTT)
    /// across output, recurrent, and input-to-hidden weights.
    /// </summary>
    public float TrainSequence(float[][] inputs, float[][] targets)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(targets);
        if (inputs.Length != targets.Length)
            throw new ArgumentException("Inputs and targets must have same sequence length");
        if (inputs.Length == 0)
            throw new ArgumentException("Sequence must contain at least one time step.", nameof(inputs));

        int seqLen = inputs.Length;
        int inDim = _network.InputSize;
        int hidDim = _network.HiddenSize;
        int outDim = _network.OutputSize;
        float decay = _network.Config.MembraneDecay;

        var backbone = _network.Backbone;
        var (W_in, b_in, _, _, _) = backbone.GetLayerParams(0);
        var (W_out, b_out, _, _, _) = backbone.GetLayerParams(1);
        var recConns = _network.RecurrentConnections;

        _network.ResetState();

        var ffActs = new float[seqLen][];
        var hPrev = new float[seqLen][];
        var hCurr = new float[seqLen][];
        var outputs = new float[seqLen][];

        float totalLoss = 0f;

        // Forward pass recording trajectories
        for (int t = 0; t < seqLen; t++)
        {
            hPrev[t] = (float[])_network.HiddenState.Clone();
            ffActs[t] = _network.GetHiddenActivations(inputs[t]);
            outputs[t] = _network.Step(inputs[t]);
            hCurr[t] = (float[])_network.HiddenState.Clone();

            for (int k = 0; k < outDim; k++)
            {
                float err = outputs[t][k] - targets[t][k];
                totalLoss += err * err;
            }
        }

        // Gradient accumulators
        var gradWOut = new float[W_out.Length];
        var gradBOut = new float[b_out.Length];
        var gradWIn = new float[W_in.Length];
        var gradBIn = new float[b_in.Length];
        var gradWRec = new float[recConns.Count];

        var dhNext = new float[hidDim];
        var dhCurr = new float[hidDim];
        var dPre = new float[hidDim];

        // Truncated BPTT backward pass
        int stepsSinceReset = 0;
        for (int t = seqLen - 1; t >= 0; t--)
        {
            Array.Copy(dhNext, dhCurr, hidDim);

            // Output layer gradients
            for (int j = 0; j < outDim; j++)
            {
                float err = outputs[t][j] - targets[t][j];
                float z = b_out[j];
                for (int i = 0; i < hidDim; i++)
                    z += W_out[j * hidDim + i] * hCurr[t][i];

                float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(z, -20f, 20f)));
                float dAct = 1.2f * sig * (1.0f - sig);
                float dzOut = 2.0f * err * dAct;

                gradBOut[j] += dzOut;
                for (int i = 0; i < hidDim; i++)
                {
                    int idx = j * hidDim + i;
                    gradWOut[idx] += dzOut * hCurr[t][i];
                    dhCurr[i] += dzOut * W_out[idx];
                }
            }

            // Through h_t = tanh(decay * pre_t)
            for (int i = 0; i < hidDim; i++)
            {
                float h = hCurr[t][i];
                dPre[i] = Math.Clamp(dhCurr[i] * (1.0f - h * h) * decay, -5f, 5f);
            }

            // Recurrent weights & dh_prev
            Array.Clear(dhNext);
            stepsSinceReset++;
            bool propagateFurther = stepsSinceReset < _truncationLength;

            for (int c = 0; c < recConns.Count; c++)
            {
                var conn = recConns[c];
                float gRec = dPre[conn.Target] * hPrev[t][conn.Source];
                if (_stdpRate > 0f)
                    gRec *= 1.0f + _stdpRate * hPrev[t][conn.Source] * hCurr[t][conn.Target];
                gradWRec[c] += gRec;
                if (propagateFurther)
                    dhNext[conn.Source] += conn.Weight * dPre[conn.Target];
            }

            if (!propagateFurther)
                stepsSinceReset = 0;

            // Surrogate gradient into W_in / b_in (aligned with hidden LeakyReLU-like activation)
            for (int i = 0; i < hidDim; i++)
            {
                float dActHidden = ffActs[t][i] > 0f ? 1.0f : 0.1f;
                float dZIn = dPre[i] * dActHidden;
                gradBIn[i] += dZIn;
                for (int x = 0; x < inDim; x++)
                    gradWIn[i * inDim + x] += dZIn * inputs[t][x];
            }
        }

        // Apply Adam update with persistent state on the network
        var adam = _network.AdamState ??= new RecurrentAdamState(W_out.Length, b_out.Length, recConns.Count, W_in.Length, b_in.Length);
        adam.Step++;
        const float beta1 = 0.9f;
        const float beta2 = 0.999f;
        const float eps = 1e-8f;
        float bc1 = 1.0f - MathF.Pow(beta1, adam.Step);
        float bc2 = 1.0f - MathF.Pow(beta2, adam.Step);
        float lrCorrected = _learningRate * MathF.Sqrt(bc2) / bc1;
        float invSeq = 1.0f / seqLen;

        ApplyAdam(W_out, gradWOut, adam.MWOut, adam.VWOut, invSeq, lrCorrected, beta1, beta2, eps);
        ApplyAdam(b_out, gradBOut, adam.MBOut, adam.VBOut, invSeq, lrCorrected, beta1, beta2, eps);
        ApplyAdam(W_in, gradWIn, adam.MWIn, adam.VWIn, invSeq, lrCorrected, beta1, beta2, eps);
        ApplyAdam(b_in, gradBIn, adam.MBIn, adam.VBIn, invSeq, lrCorrected, beta1, beta2, eps);

        for (int i = 0; i < recConns.Count; i++)
        {
            float g = Math.Clamp(gradWRec[i] * invSeq, -5f, 5f);
            adam.MWRec[i] = beta1 * adam.MWRec[i] + (1f - beta1) * g;
            adam.VWRec[i] = beta2 * adam.VWRec[i] + (1f - beta2) * g * g;
            recConns[i].Weight -= lrCorrected * adam.MWRec[i] / (MathF.Sqrt(adam.VWRec[i]) + eps);
        }

        return totalLoss / (seqLen * outDim);
    }

    private static void ApplyAdam(float[] p, float[] grad, float[] m, float[] v, float invSeq, float lrCorrected, float beta1, float beta2, float eps)
    {
        for (int i = 0; i < p.Length; i++)
        {
            float g = Math.Clamp(grad[i] * invSeq, -5f, 5f);
            m[i] = beta1 * m[i] + (1f - beta1) * g;
            v[i] = beta2 * v[i] + (1f - beta2) * g * g;
            p[i] -= lrCorrected * m[i] / (MathF.Sqrt(v[i]) + eps);
        }
    }

    public void Dispose() { }
}

internal sealed class RecurrentAdamState
{
    public int Step;
    public readonly float[] MWOut, VWOut, MBOut, VBOut;
    public readonly float[] MWRec, VWRec;
    public readonly float[] MWIn, VWIn, MBIn, VBIn;

    public RecurrentAdamState(int wOutLen, int bOutLen, int wRecLen, int wInLen, int bInLen)
    {
        MWOut = new float[wOutLen]; VWOut = new float[wOutLen];
        MBOut = new float[bOutLen]; VBOut = new float[bOutLen];
        MWRec = new float[wRecLen]; VWRec = new float[wRecLen];
        MWIn = new float[wInLen];   VWIn = new float[wInLen];
        MBIn = new float[bInLen];   VBIn = new float[bInLen];
    }
}