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

    public NeuromorphicRecurrentBPTT(
        NeuromorphicRecurrentNetwork network,
        float learningRate = 0.005f,
        int truncationLength = 20)
    {
        _network = network ?? throw new ArgumentNullException(nameof(network));
        _learningRate = learningRate;
        _truncationLength = Math.Max(1, truncationLength);
    }

    /// <summary>
    /// Trains on a sequence using truncated Backpropagation Through Time (BPTT)
    /// across output, recurrent, and input-to-hidden weights.
    /// </summary>
    public float TrainSequence(float[][] inputs, float[][] targets)
    {
        if (inputs.Length != targets.Length)
            throw new ArgumentException("Inputs and targets must have same sequence length");
        if (inputs.Length == 0) return 0f;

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
                gradWRec[c] += dPre[conn.Target] * hPrev[t][conn.Source];
                if (propagateFurther)
                    dhNext[conn.Source] += conn.Weight * dPre[conn.Target];
            }

            if (!propagateFurther)
                stepsSinceReset = 0;

            // Surrogate gradient into W_in / b_in
            for (int i = 0; i < hidDim; i++)
            {
                float s = Math.Clamp((ffActs[t][i] + 0.1f) / 1.2f, 0.01f, 0.99f);
                float dZIn = dPre[i] * (1.2f * s * (1.0f - s));
                gradBIn[i] += dZIn;
                for (int x = 0; x < inDim; x++)
                    gradWIn[i * inDim + x] += dZIn * inputs[t][x];
            }
        }

        // Apply clipped gradient step normalized by sequence length
        float stepScale = _learningRate / seqLen;
        for (int i = 0; i < W_out.Length; i++)
            W_out[i] -= stepScale * Math.Clamp(gradWOut[i], -5f, 5f);
        for (int i = 0; i < b_out.Length; i++)
            b_out[i] -= stepScale * Math.Clamp(gradBOut[i], -5f, 5f);
        for (int i = 0; i < recConns.Count; i++)
            recConns[i].Weight -= stepScale * Math.Clamp(gradWRec[i], -5f, 5f);
        for (int i = 0; i < W_in.Length; i++)
            W_in[i] -= stepScale * Math.Clamp(gradWIn[i], -5f, 5f);
        for (int i = 0; i < b_in.Length; i++)
            b_in[i] -= stepScale * Math.Clamp(gradBIn[i], -5f, 5f);

        return totalLoss / (seqLen * outDim);
    }

    public void Dispose() { }
}