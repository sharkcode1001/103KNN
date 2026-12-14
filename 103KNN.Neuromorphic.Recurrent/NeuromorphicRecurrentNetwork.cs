using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Threading;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Training;

namespace _103KNN.Neuromorphic.Recurrent;

/// <summary>
/// Recurrent Spiking Neural Network with temporal memory for sequential processing.
/// Uses a feedforward backbone with recurrent connections on the hidden layer.
/// </summary>
public sealed class NeuromorphicRecurrentNetwork : IDisposable
{
    private readonly NeuromorphicFeedforwardNetwork _backbone;
    private readonly List<RecurrentConnection> _recurrentConnections;
    private readonly float[] _hiddenState;
    private readonly float[] _hiddenStateTime;
    private readonly CognitiveConfig _config;
    private readonly int _inputSize;
    private readonly int _hiddenSize;
    private readonly int _outputSize;
    private bool _disposed;

public int InputSize => _inputSize;
    public int OutputSize => _outputSize;
    public int HiddenSize => _hiddenSize;
    public IReadOnlyList<NeuromorphicLayerMap> Maps => _backbone.Maps;
    public CognitiveConfig Config => _config;
    public float[]? MinIn { get; set; }
    public float[]? MaxIn { get; set; }
    public float[]? MinOut { get; set; }
    public float[]? MaxOut { get; set; }

    internal List<RecurrentConnection> RecurrentConnections => _recurrentConnections;
    public int RecurrentConnectionCount => _recurrentConnections.Count;
    internal NeuromorphicFeedforwardNetwork Backbone => _backbone;
    internal float[] HiddenState => _hiddenState;
    internal RecurrentAdamState? AdamState { get; set; }

    public NeuromorphicRecurrentNetwork(
        int inputSize,
        int hiddenSize,
        int outputSize,
        CognitiveConfig? config = null,
        int seed = 103,
        RecurrenceType recurrenceType = RecurrenceType.Sparse,
        float recurrentSparsity = 0.1f)
    {
        if (inputSize <= 0) throw new ArgumentOutOfRangeException(nameof(inputSize));
        if (hiddenSize <= 0) throw new ArgumentOutOfRangeException(nameof(hiddenSize));
        if (outputSize <= 0) throw new ArgumentOutOfRangeException(nameof(outputSize));

        _inputSize = inputSize;
        _hiddenSize = hiddenSize;
        _outputSize = outputSize;

        _config = config ?? new CognitiveConfig();

        // Build backbone: input -> hidden -> output
        var maps = new List<NeuromorphicLayerMap>
        {
            new NeuromorphicLayerMap(inputSize, hiddenSize),
            new NeuromorphicLayerMap(hiddenSize, outputSize)
        };
        _backbone = new NeuromorphicFeedforwardNetwork(maps, _config, seed);

        // Build recurrent connections on hidden layer
        _hiddenState = new float[hiddenSize];
        _hiddenStateTime = new float[hiddenSize];
        _recurrentConnections = new List<RecurrentConnection>();

        var rng = new Random(seed + 1);
        var allConnections = new List<(int, int)>();
        if (recurrenceType == RecurrenceType.Full)
        {
            for (int i = 0; i < hiddenSize; i++)
                for (int j = 0; j < hiddenSize; j++)
                    allConnections.Add((i, j));
        }
        else if (recurrenceType == RecurrenceType.OutputFeedback)
        {
            for (int i = 0; i < hiddenSize; i++)
                allConnections.Add((i, i));
        }
        else
        {
            for (int i = 0; i < hiddenSize; i++)
                for (int j = 0; j < hiddenSize; j++)
                    if (i != j)
                        allConnections.Add((i, j));
        }

        int targetCount = recurrenceType == RecurrenceType.Sparse
            ? Math.Max(1, (int)(hiddenSize * hiddenSize * Math.Clamp(recurrentSparsity, 0.01f, 1f)))
            : allConnections.Count;

        if (recurrenceType == RecurrenceType.Sparse)
        {
            for (int i = allConnections.Count - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (allConnections[i], allConnections[j]) = (allConnections[j], allConnections[i]);
            }
        }

        float scale = MathF.Sqrt(1.0f / hiddenSize);
        for (int i = 0; i < Math.Min(targetCount, allConnections.Count); i++)
        {
            var (src, dst) = allConnections[i];
            float weight = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            _recurrentConnections.Add(new RecurrentConnection(src, dst, weight));
        }
    }

    /// <summary>
    /// Processes a single time step, updating hidden state and returning output.
    /// </summary>
    public float[] Step(ReadOnlySpan<float> input)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(NeuromorphicRecurrentNetwork));
        if (input.Length != _inputSize)
            throw new ArgumentException($"Input size must be {_inputSize}");

        // Get hidden layer activations from backbone (layer 0 = first hidden)
        var hiddenActivations = _backbone.GetLayerActivations(input, 0);

        // Apply recurrent connections to hidden state
        UpdateHiddenState(hiddenActivations);

        // Compute output from updated hidden state
        return ComputeOutput();
    }

    private void UpdateHiddenState(float[] hiddenActivations)
    {
        // Double-buffered recurrence: h_t = tanh(decay * (ff_t + W_rec * h_{t-1}))
        var nextState = new float[_hiddenSize];
        Array.Copy(hiddenActivations, nextState, _hiddenSize);

        foreach (var conn in _recurrentConnections)
        {
            nextState[conn.Target] += conn.Weight * _hiddenState[conn.Source];
        }

        float decay = _config.MembraneDecay;
        for (int i = 0; i < _hiddenSize; i++)
        {
            _hiddenState[i] = MathF.Tanh(nextState[i] * decay);
        }
    }

    private float[] ComputeOutput()
    {
        // Get output layer parameters (layer 1 = hidden -> output)
        var (weights, biases, connectedTargets, inDim, outDim) = _backbone.GetLayerParams(1);

        var net = new float[outDim];
        
        // Hidden state as input to output layer
        for (int pre = 0; pre < _hiddenSize; pre++)
        {
            float val = _hiddenState[pre];
            if (val == 0f) continue;

            int[] targets = connectedTargets[pre];
            for (int tIdx = 0; tIdx < targets.Length; tIdx++)
            {
                int j = targets[tIdx];
                float current = weights[j * inDim + pre] * val;
                net[j] += current;
            }
        }

        // Output layer activation (sigmoid with scaling like in ForwardFast)
        var output = new float[_outputSize];
        for (int j = 0; j < outDim; j++)
        {
            float z = net[j] + biases[j];
            float sig = 1.0f / (1.0f + MathF.Exp(-Math.Clamp(z, -20f, 20f)));
            output[j] = 1.2f * sig - 0.1f;
        }

        return output;
    }

    /// <summary>
    /// Processes a sequence of inputs, returning outputs for each step.
    /// </summary>
    public float[][] ProcessSequence(float[][] inputs)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(NeuromorphicRecurrentNetwork));
        
        var outputs = new float[inputs.Length][];
        ResetState();
        
        for (int t = 0; t < inputs.Length; t++)
        {
            outputs[t] = Step(inputs[t]);
        }
        return outputs;
    }

    /// <summary>
    /// Trains on a sequence using truncated BPTT with surrogate gradients and Adam.
    /// </summary>
    public float TrainSequence(float[][] inputs, float[][] targets, float learningRate = 0.005f, float stdpRate = 0f, int truncationLength = 20)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(NeuromorphicRecurrentNetwork));
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(targets);
        if (inputs.Length != targets.Length)
            throw new ArgumentException("Inputs and targets must have same sequence length");
        if (inputs.Length == 0)
            throw new ArgumentException("Sequence must contain at least one time step.", nameof(inputs));

        using var bptt = new NeuromorphicRecurrentBPTT(this, learningRate, truncationLength, stdpRate);
        return bptt.TrainSequence(inputs, targets);
    }

    /// <summary>
    /// Resets the hidden state to zeros.
    /// </summary>
    public void ResetState()
    {
        Array.Clear(_hiddenState);
        Array.Clear(_hiddenStateTime);
    }

    public float[] Predict(ReadOnlySpan<float> input) => Step(input);
    public float[] PredictRaw(ReadOnlySpan<float> rawInput)
        => MinMaxScalingHelper.PredictWithScaling(
            rawInput, _inputSize, _outputSize, MinIn, MaxIn, MinOut, MaxOut, scaled => Predict(scaled));

    /// <summary>
    /// Gets the hidden layer activations (layer 0 of backbone = first hidden layer).
    /// Used by BPTT trainer for gradient computation.
    /// </summary>
    public float[] GetHiddenActivations(float[] input)
    {
        return _backbone.GetLayerActivations(input, 0);
    }

    public void Save(string basePath)
    {
        NeuromorphicRecurrentPersistence.Save(this, basePath);
    }

    public static NeuromorphicRecurrentNetwork Load(string basePath)
    {
        return NeuromorphicRecurrentPersistence.Load(basePath);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _backbone.Dispose();
    }
}

/// <summary>
/// Recurrent connection with source, target, and weight.
/// </summary>
public sealed class RecurrentConnection
{
    public int Source { get; }
    public int Target { get; }
    public float Weight { get; set; }

    public RecurrentConnection(int source, int target, float weight)
    {
        Source = source;
        Target = target;
        Weight = weight;
    }
}

/// <summary>
/// Type of recurrence topology.
/// </summary>
public enum RecurrenceType
{
    Full,
    Sparse,
    OutputFeedback
}