using System;
using System.Collections.Generic;
using System.Numerics;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Training;

namespace _103KNN.Neuromorphic.Reservoir;

/// <summary>
/// Liquid State Machine / Echo State Network with spiking neurons.
/// Fixed random sparse reservoir with trainable readout layer only.
/// Zero-backprop training for ultra-fast edge deployment.
/// </summary>
public sealed class NeuromorphicReservoirNetwork : IDisposable
{
    private readonly ReservoirLayer _reservoir;
    private readonly ReadoutLayer _readout;
    private readonly CognitiveConfig _config;
    private readonly float[] _reservoirState;
    private readonly float[] _inputWeights;
    private readonly int _inputSize;
    private readonly int _reservoirSize;
    private readonly int _outputSize;
    private bool _disposed;

    public int InputSize => _inputSize;
    public int ReservoirSize => _reservoirSize;
    public int OutputSize => _outputSize;
    public float SpectralRadius { get; }
    public float Sparsity { get; }
    public float InputScaling { get; }
    public float LeakingRate => _reservoir.LeakingRate;
    public int Seed { get; }
    internal float[] InputWeights => _inputWeights;
    internal ReservoirLayer Reservoir => _reservoir;
    public CognitiveConfig Config => _config;
    public float[]? MinIn { get; set; }
    public float[]? MaxIn { get; set; }
    public float[]? MinOut { get; set; }
    public float[]? MaxOut { get; set; }

    /// <summary>
    /// Obtiene los pesos del readout (copia).
    /// </summary>
    public (float[] Weights, float[] Biases) GetReadoutWeights()
    {
        return (_readout._weights != null ? (float[])_readout._weights.Clone() : Array.Empty<float>(),
                _readout._biases != null ? (float[])_readout._biases.Clone() : Array.Empty<float>());
    }

    /// <summary>
    /// Establece los pesos del readout.
    /// </summary>
    public void SetReadoutWeights(float[] weights, float[] biases)
    {
        if (_readout._weights != null && weights.Length == _readout._weights.Length)
            Array.Copy(weights, _readout._weights, weights.Length);
        if (_readout._biases != null && biases.Length == _readout._biases.Length)
            Array.Copy(biases, _readout._biases, biases.Length);
    }

    public NeuromorphicReservoirNetwork(
        int inputSize,
        int reservoirSize,
        int outputSize,
        CognitiveConfig? config = null,
        int seed = 103,
        float spectralRadius = 0.9f,
        float sparsity = 0.1f,
        float inputScaling = 1.0f,
        float leakingRate = 0.3f)
    {
        if (inputSize <= 0) throw new ArgumentOutOfRangeException(nameof(inputSize));
        if (reservoirSize <= 0) throw new ArgumentOutOfRangeException(nameof(reservoirSize));
        if (outputSize <= 0) throw new ArgumentOutOfRangeException(nameof(outputSize));
        if (spectralRadius <= 0f || spectralRadius >= 1f)
            throw new ArgumentOutOfRangeException(nameof(spectralRadius), "Must be in (0, 1)");
        if (sparsity <= 0f || sparsity > 1f)
            throw new ArgumentOutOfRangeException(nameof(sparsity), "Must be in (0, 1]");

        _inputSize = inputSize;
        _reservoirSize = reservoirSize;
        _outputSize = outputSize;
        SpectralRadius = spectralRadius;
        Sparsity = sparsity;
        InputScaling = inputScaling;
        Seed = seed;
        _config = config ?? new CognitiveConfig
        {
            BaseThreshold = 0.25f,
            MembraneDecay = 0.90f,
            TimeWindow = 1.0f
        };

        var rng = new Random(seed);
        
        // Build sparse reservoir (fixed random weights)
        _reservoir = new ReservoirLayer(reservoirSize, spectralRadius, sparsity, leakingRate, rng);
        
        // Input weights (fixed random)
        _inputWeights = new float[reservoirSize * inputSize];
        int inputConnCount = (int)(reservoirSize * inputSize * sparsity);
        var allInputConns = new List<(int, int)>();
        for (int r = 0; r < reservoirSize; r++)
            for (int i = 0; i < inputSize; i++)
                allInputConns.Add((r, i));
        
        for (int k = allInputConns.Count - 1; k > 0; k--)
        {
            int j = rng.Next(k + 1);
            (allInputConns[k], allInputConns[j]) = (allInputConns[j], allInputConns[k]);
        }
        
        float inputStd = inputScaling * MathF.Sqrt(2.0f / inputSize);
        for (int k = 0; k < Math.Min(inputConnCount, allInputConns.Count); k++)
        {
            var (r, i) = allInputConns[k];
            _inputWeights[r * inputSize + i] = (float)((rng.NextDouble() * 2.0 - 1.0) * inputStd);
        }

        // Trainable readout layer
        _readout = new ReadoutLayer(reservoirSize, outputSize, rng);
        _reservoirState = new float[reservoirSize];
    }

    /// <summary>
    /// Processes a single time step, updating reservoir state.
    /// </summary>
    public float[] Step(ReadOnlySpan<float> input)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(NeuromorphicReservoirNetwork));
        if (input.Length != _inputSize)
            throw new ArgumentException($"Input size must be {_inputSize}");

        // Compute input contribution
        var inputContribution = new float[_reservoirSize];
        for (int r = 0; r < _reservoirSize; r++)
        {
            float sum = 0f;
            for (int i = 0; i < _inputSize; i++)
            {
                float w = _inputWeights[r * _inputSize + i];
                if (w != 0f) sum += w * input[i];
            }
            inputContribution[r] = sum;
        }

        // Update reservoir state (leaky integrator with tanh activation)
        float alpha = _reservoir.LeakingRate;
        for (int r = 0; r < _reservoirSize; r++)
        {
            float recurrentSum = 0f;
            foreach (var conn in _reservoir.Connections[r])
            {
                recurrentSum += conn.Weight * _reservoirState[conn.Target];
            }
            
            float newState = (1f - alpha) * _reservoirState[r] + 
                           alpha * MathF.Tanh(recurrentSum + inputContribution[r]);
            _reservoirState[r] = newState;
        }

        // Readout
        return _readout.Predict(_reservoirState);
    }

    /// <summary>
    /// Processes a sequence, returning outputs for each step.
    /// </summary>
    public float[][] ProcessSequence(float[][] inputs)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(NeuromorphicReservoirNetwork));
        
        var outputs = new float[inputs.Length][];
        ResetState();
        
        for (int t = 0; t < inputs.Length; t++)
        {
            outputs[t] = Step(inputs[t]);
        }
        return outputs;
    }

    /// <summary>
    /// Trains the readout layer using Ridge Regression (closed-form).
    /// Zero backprop - only linear algebra on collected states.
    /// </summary>
    public float TrainReadout(float[][] inputs, float[][] targets, float ridgeLambda = 1e-6f)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(NeuromorphicReservoirNetwork));
        if (inputs.Length != targets.Length)
            throw new ArgumentException("Inputs and targets must have same length");

        int n = inputs.Length;
        ResetState();

        // Collect reservoir states
        var states = new float[n][];
        for (int t = 0; t < n; t++)
        {
            Step(inputs[t]); // Updates _reservoirState
            states[t] = (float[])_reservoirState.Clone();
        }

        // Solve Ridge Regression: W_out = (X^T X + λI)^-1 X^T Y
        // Using normal equations for small reservoirs, or iterative solver for large
        _readout.TrainRidge(states, targets, ridgeLambda);

        // Compute training MSE
        float mse = 0f;
        for (int t = 0; t < n; t++)
        {
            var pred = _readout.Predict(states[t]);
            for (int k = 0; k < _outputSize; k++)
            {
                float err = pred[k] - targets[t][k];
                mse += err * err;
            }
        }
        return mse / (n * _outputSize);
    }

    /// <summary>
    /// Online update of readout weights using RLS (Recursive Least Squares).
    /// </summary>
    public void UpdateReadoutOnline(ReadOnlySpan<float> input, ReadOnlySpan<float> target, float forgettingFactor = 0.99f)
    {
        Step(input);
        _readout.UpdateRLS(_reservoirState, target, forgettingFactor);
    }

    public void ResetState()
    {
        Array.Clear(_reservoirState);
    }

    public float[] Predict(ReadOnlySpan<float> input) => Step(input);
    public float[] PredictRaw(ReadOnlySpan<float> rawInput)
        => MinMaxScalingHelper.PredictWithScaling(
            rawInput, _inputSize, _outputSize, MinIn, MaxIn, MinOut, MaxOut, scaled => Step(scaled));

    public void Save(string basePath)
    {
        NeuromorphicReservoirPersistence.Save(this, basePath);
    }

    public static NeuromorphicReservoirNetwork Load(string basePath)
    {
        return NeuromorphicReservoirPersistence.Load(basePath);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
    }

    // --- Internal Reservoir Layer ---
    internal sealed class ReservoirLayer
    {
        public int Size { get; }
        public float LeakingRate { get; }
        public List<ReservoirConnection>[] Connections { get; }

        public ReservoirLayer(int size, float spectralRadius, float sparsity, float leakingRate, Random rng)
        {
            Size = size;
            LeakingRate = leakingRate;
            Connections = new List<ReservoirConnection>[size];
            for (int i = 0; i < size; i++) Connections[i] = new List<ReservoirConnection>();

            int targetConns = (int)(size * size * sparsity);
            var allConns = new List<(int, int)>();
            for (int i = 0; i < size; i++)
                for (int j = 0; j < size; j++)
                    if (i != j) allConns.Add((i, j)); // No self-connections

            // Shuffle
            for (int k = allConns.Count - 1; k > 0; k--)
            {
                int j = rng.Next(k + 1);
                (allConns[k], allConns[j]) = (allConns[j], allConns[k]);
            }

            // Initialize weights
            var weights = new float[Math.Min(targetConns, allConns.Count)];
            float stdDev = 1.0f / MathF.Sqrt(size * sparsity);
            for (int k = 0; k < weights.Length; k++)
                weights[k] = (float)((rng.NextDouble() * 2.0 - 1.0) * stdDev);

            // Scale to target spectral radius
            float currentRadius = EstimateSpectralRadius(weights, allConns, size);
            float scale = spectralRadius / Math.Max(currentRadius, 1e-6f);

            for (int k = 0; k < weights.Length; k++)
            {
                var (src, dst) = allConns[k];
                Connections[src].Add(new ReservoirConnection(dst, weights[k] * scale));
            }
        }

        private float EstimateSpectralRadius(float[] weights, List<(int,int)> conns, int size)
        {
            // Power iteration approximation
            var v = new float[size];
            for (int i = 0; i < size; i++) v[i] = 1.0f / MathF.Sqrt(size);
            
            for (int iter = 0; iter < 20; iter++)
            {
                var vNew = new float[size];
                for (int k = 0; k < weights.Length; k++)
                {
                    var (src, dst) = conns[k];
                    vNew[dst] += weights[k] * v[src];
                }
                float norm = 0f;
                for (int i = 0; i < size; i++) norm += vNew[i] * vNew[i];
                norm = MathF.Sqrt(norm);
                for (int i = 0; i < size; i++) v[i] = vNew[i] / Math.Max(norm, 1e-6f);
            }
            
            // Rayleigh quotient
            var Av = new float[size];
            for (int k = 0; k < weights.Length; k++)
            {
                var (src, dst) = conns[k];
                Av[dst] += weights[k] * v[src];
            }
            float num = 0f, den = 0f;
            for (int i = 0; i < size; i++) { num += v[i] * Av[i]; den += v[i] * v[i]; }
            return MathF.Abs(num / Math.Max(den, 1e-6f));
        }
    }

    internal sealed class ReservoirConnection
    {
        public int Target { get; }
        public float Weight { get; }
        public ReservoirConnection(int target, float weight) { Target = target; Weight = weight; }
    }

    // --- Trainable Readout Layer ---
    private sealed class ReadoutLayer
    {
        private readonly int _inputSize;
        private readonly int _outputSize;
        internal float[] _weights;   // [outputSize, inputSize]
        internal float[] _biases;    // [outputSize]
        private float[][] _pInv;    // For RLS: inverse correlation matrix

        public ReadoutLayer(int inputSize, int outputSize, Random rng)
        {
            _inputSize = inputSize;
            _outputSize = outputSize;
            _weights = new float[outputSize * inputSize];
            _biases = new float[outputSize];
            _pInv = new float[inputSize + 1][];
            for (int i = 0; i <= inputSize; i++)
            {
                _pInv[i] = new float[inputSize + 1];
                _pInv[i][i] = 1.0f; // Initialize P = I (augmented with bias)
            }
        }

        public float[] Predict(ReadOnlySpan<float> state)
        {
            var output = new float[_outputSize];
            for (int o = 0; o < _outputSize; o++)
            {
                float sum = _biases[o];
                for (int i = 0; i < _inputSize; i++)
                    sum += _weights[o * _inputSize + i] * state[i];
                output[o] = sum;
            }
            return output;
        }

        public void TrainRidge(float[][] states, float[][] targets, float lambda)
        {
            int n = states.Length;
            int d = _inputSize;
            int aug = d + 1; // +1 for intercept (bias)
            int m = _outputSize;

            if (n == 0)
            {
                _weights.AsSpan().Fill(0f);
                _biases.AsSpan().Fill(0f);
                return;
            }

            // Build normal equations in double precision: X^T X + diag(lambda, ..., lambda, 1e-12)
            var XTX = new double[aug][];
            for (int i = 0; i < aug; i++)
            {
                XTX[i] = new double[aug];
                XTX[i][i] = (i < d) ? Math.Max((double)lambda, 1e-12) : 1e-12;
            }

            var XTY = new double[m][];
            for (int o = 0; o < m; o++) XTY[o] = new double[aug];

            for (int t = 0; t < n; t++)
            {
                var x = states[t];
                var y = targets[t];

                for (int i = 0; i < d; i++)
                {
                    double xi = x[i];
                    for (int j = 0; j < d; j++)
                        XTX[i][j] += xi * x[j];
                    XTX[i][d] += xi;

                    for (int o = 0; o < m; o++)
                        XTY[o][i] += (double)y[o] * xi;
                }

                XTX[d][d] += 1.0;
                for (int o = 0; o < m; o++)
                    XTY[o][d] += y[o];
            }

            for (int i = 0; i < d; i++)
                XTX[d][i] = XTX[i][d];

            double[][] L = FactorCholeskyWithJitter(XTX, aug);

            for (int o = 0; o < m; o++)
            {
                var w = SolveCholeskyFactored(L, XTY[o], aug);
                for (int i = 0; i < d; i++)
                    _weights[o * d + i] = (float)w[i];
                _biases[o] = (float)w[d];
            }
        }

        private static double[][] FactorCholeskyWithJitter(double[][] A, int n)
        {
            double jitter = 0.0;
            for (int attempt = 0; attempt < 8; attempt++)
            {
                var L = new double[n][];
                bool ok = true;
                for (int i = 0; i < n && ok; i++)
                {
                    L[i] = new double[n];
                    for (int j = 0; j <= i; j++)
                    {
                        double sum = A[i][j] + (i == j ? jitter : 0.0);
                        for (int k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
                        if (i == j)
                        {
                            if (!(sum > 1e-14))
                            {
                                ok = false;
                                break;
                            }
                            L[i][j] = Math.Sqrt(sum);
                        }
                        else
                        {
                            L[i][j] = sum / L[j][j];
                        }
                    }
                }
                if (ok) return L;
                jitter = (jitter == 0.0) ? 1e-10 : jitter * 100.0;
            }
            throw new InvalidOperationException("No se pudo factorizar la matriz normal de Ridge Regression.");
        }

        private static double[] SolveCholeskyFactored(double[][] L, double[] b, int n)
        {
            var y = new double[n];
            for (int i = 0; i < n; i++)
            {
                double sum = b[i];
                for (int k = 0; k < i; k++) sum -= L[i][k] * y[k];
                y[i] = sum / L[i][i];
            }

            var x = new double[n];
            for (int i = n - 1; i >= 0; i--)
            {
                double sum = y[i];
                for (int k = i + 1; k < n; k++) sum -= L[k][i] * x[k];
                x[i] = sum / L[i][i];
            }
            return x;
        }

        public void UpdateRLS(ReadOnlySpan<float> x, ReadOnlySpan<float> y, float lambda)
        {
            int d = _inputSize;
            int aug = d + 1;
            int m = _outputSize;

            // Augmented input x_aug = [x, 1.0f] so RLS updates both weights and bias
            var Px = new float[aug];
            for (int i = 0; i < aug; i++)
            {
                float sum = _pInv[i][d]; // x_aug[d] = 1.0f
                for (int j = 0; j < d; j++) sum += _pInv[i][j] * x[j];
                Px[i] = sum;
            }

            float xTPx = Px[d];
            for (int i = 0; i < d; i++) xTPx += x[i] * Px[i];
            float denom = lambda + xTPx;

            for (int i = 0; i < aug; i++)
                for (int j = 0; j < aug; j++)
                    _pInv[i][j] = (_pInv[i][j] - Px[i] * Px[j] / denom) / lambda;

            // Update weights and bias: [W, b] += (y - (W x + b)) * Px^T / (λ + x^T P x)
            for (int o = 0; o < m; o++)
            {
                float pred = _biases[o];
                for (int i = 0; i < d; i++) pred += _weights[o * d + i] * x[i];
                float err = y[o] - pred;

                for (int i = 0; i < d; i++)
                    _weights[o * d + i] += err * Px[i] / denom;
                _biases[o] += err * Px[d] / denom;
            }
        }
    }
}