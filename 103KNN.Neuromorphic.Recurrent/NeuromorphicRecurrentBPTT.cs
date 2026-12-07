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
    /// Trains on a sequence using finite-difference gradient approximation.
    /// Simpler than full BPTT but works without reflection.
    /// </summary>
    public float TrainSequence(float[][] inputs, float[][] targets)
    {
        if (inputs.Length != targets.Length)
            throw new ArgumentException("Inputs and targets must have same sequence length");

        int seqLen = inputs.Length;
        _network.ResetState();

        float totalLoss = 0f;

        // Forward pass - compute outputs and loss
        var outputs = new float[seqLen][];
        for (int t = 0; t < seqLen; t++)
        {
            outputs[t] = _network.Step(inputs[t]);
            
            for (int k = 0; k < targets[t].Length; k++)
            {
                float err = outputs[t][k] - targets[t][k];
                totalLoss += err * err;
            }
        }

        // Train output layer with gradient descent (re-run to get hidden states)
        TrainOutputLayer(inputs, targets, outputs);

        // Train recurrent connections with finite differences
        TrainRecurrentFiniteDiff(inputs, targets);

        return totalLoss / (inputs.Length * targets[0].Length);
    }

    private void TrainOutputLayer(float[][] inputs, float[][] targets, float[][] outputs)
    {
        var backbone = _network.Backbone;

        // Get output layer weights
        var (W_out, b_out, _, _, _) = backbone.GetLayerParams(1);

        // Re-run to collect hidden states
        _network.ResetState();
        var hiddenStates = new float[inputs.Length][];

for (int t = 0; t < inputs.Length; t++)
        {
            // Use the new public method
            var hiddenAct = _network.GetHiddenActivations(inputs[t]);
            if (hiddenAct == null)
                throw new InvalidOperationException($"GetHiddenActivations returned null for input at t={t}");
            
            var hiddenState = _network.HiddenState;
            
            var recConns = _network.RecurrentConnections;
            float[] hiddenNet = (float[])hiddenAct.Clone();
            foreach (var c in recConns)
                hiddenNet[c.Target] += c.Weight * hiddenState[c.Source];

            for (int i = 0; i < hiddenNet.Length; i++)
                hiddenNet[i] *= _network.Config.MembraneDecay;

            for (int i = 0; i < hiddenNet.Length; i++)
                hiddenNet[i] = SurrogateActivation(hiddenNet[i]);

            hiddenStates[t] = hiddenNet;

            // Update network's internal state
            Array.Copy(hiddenNet, hiddenState, hiddenState.Length);
        }

        // Gradient descent on output weights
        float lr = _learningRate;
        for (int iter = 0; iter < 3; iter++)
        {
            for (int t = 0; t < inputs.Length; t++)
            {
                for (int j = 0; j < _network.OutputSize; j++)
                {
                    float err = outputs[t][j] - targets[t][j];
                    float z = 0f;
                    for (int i = 0; i < _network.HiddenSize; i++)
                        z += W_out[j * _network.HiddenSize + i] * hiddenStates[t][i];
                    z += b_out[j];
                    
                    float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(z, -20f, 20f)));
                    float dAct = 1.2f * sig * (1.0f - sig);
                    float grad = 2.0f * err * dAct;

                    b_out[j] -= lr * grad;
                    for (int i = 0; i < _network.HiddenSize; i++)
                        W_out[j * _network.HiddenSize + i] -= lr * grad * hiddenStates[t][i];
                }
            }
        }
    }

    private void TrainRecurrentFiniteDiff(float[][] inputs, float[][] targets)
    {
        var recConns = _network.RecurrentConnections;
        float baseLoss = ComputeLoss(inputs, targets);
        float eps = 1e-4f;

        for (int i = 0; i < recConns.Count; i++)
        {
            // Perturb weight
            recConns[i].Weight += eps;
            float lossPlus = ComputeLoss(inputs, targets);
            
            recConns[i].Weight -= 2 * eps;
            float lossMinus = ComputeLoss(inputs, targets);
            
            recConns[i].Weight += eps; // Restore

            float grad = (lossPlus - lossMinus) / (2 * eps);
            recConns[i].Weight -= _learningRate * grad;
        }
    }

    private float ComputeLoss(float[][] inputs, float[][] targets)
    {
        _network.ResetState();
        float loss = 0f;
        
        for (int t = 0; t < inputs.Length; t++)
        {
            var output = _network.Step(inputs[t]);
            for (int k = 0; k < targets[t].Length; k++)
            {
                float err = output[k] - targets[t][k];
                loss += err * err;
            }
        }
        return loss;
    }

    private float SurrogateActivation(float z)
    {
        float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(z, -20f, 20f)));
        return 1.2f * sig - 0.1f;
    }

    public void Dispose() { }
}