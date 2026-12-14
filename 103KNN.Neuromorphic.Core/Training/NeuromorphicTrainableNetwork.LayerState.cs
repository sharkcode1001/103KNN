using System;
using System.Collections.Generic;
using System.Threading;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Neurons;

namespace _103KNN.Neuromorphic.Training;

public partial class NeuromorphicFeedforwardNetwork
{
    public sealed class SpikingLayerState
    {
        private readonly CognitiveConfig _config;
        private CognitiveLifNeuron[]? _neurons;
        private readonly float[] _weights; // Dense [OutputDim * InputDim] when full, or CSR [ActiveConnectionCount] when sparse

        public int InputDim { get; }
        public int OutputDim { get; }
        public bool IsFullyConnected { get; }
        public int ActiveConnectionCount { get; }
        public int[][] ConnectedTargets { get; }

        /// <summary>
        /// Dense weight matrix [OutputDim * InputDim]. For sparse layers, materialized on demand.
        /// </summary>
        public float[] Weights => IsFullyConnected ? _weights : MaterializeDenseWeights();

        /// <summary>
        /// Dense connectivity mask [OutputDim * InputDim]. For sparse layers, materialized on demand.
        /// </summary>
        public bool[] Mask => MaterializeMask();

        internal float[] RawWeights => _weights;
        internal float[]? WeightsT { get; }

        // Row-major CSR (by output neuron j = 0..OutputDim-1) for sparse layers
        internal int[]? RowOffsets { get; }
        internal int[]? ColIndices { get; }

        // Forward CSR (by input neuron pre = 0..InputDim-1) for sparse layers
        internal int[]? ForwardOffsets { get; }
        internal int[]? ForwardTargets { get; }
        internal float[]? ForwardWeights { get; }
        internal int[]? ForwardToRowMap { get; }

        public float[] Biases { get; }
        public float[] AdamM { get; }
        public float[] AdamV { get; }
        public float[] BiasM { get; }
        public float[] BiasV { get; }
        public CognitiveLifNeuron[] Neurons => GetOrCreateNeurons();

        private CognitiveLifNeuron[] GetOrCreateNeurons()
        {
            var existing = Volatile.Read(ref _neurons);
            if (existing != null)
                return existing;

            var created = new CognitiveLifNeuron[OutputDim];
            for (int j = 0; j < OutputDim; j++)
                created[j] = new CognitiveLifNeuron(j, _config);

            return Interlocked.CompareExchange(ref _neurons, created, null) ?? created;
        }

        public SpikingLayerState(NeuromorphicLayerMap map, CognitiveConfig config, Random rng)
        {
            ArgumentNullException.ThrowIfNull(map);
            ArgumentNullException.ThrowIfNull(config);
            if (map.SourceSize <= 0)
                throw new ArgumentOutOfRangeException(nameof(map), map.SourceSize, "SourceSize de la capa debe ser mayor que 0.");
            if (map.TargetSize <= 0)
                throw new ArgumentOutOfRangeException(nameof(map), map.TargetSize, "TargetSize de la capa debe ser mayor que 0.");

            _config = config;
            InputDim = map.SourceSize;
            OutputDim = map.TargetSize;
            int total = OutputDim * InputDim;

            Biases = new float[OutputDim];
            BiasM = new float[OutputDim];
            BiasV = new float[OutputDim];

            var perTarget = new List<int>[OutputDim];
            for (int j = 0; j < OutputDim; j++) perTarget[j] = new List<int>();
            var perSource = new List<int>[InputDim];
            for (int i = 0; i < InputDim; i++) perSource[i] = new List<int>();

            var seen = new HashSet<long>(map.Connections.Count);
            int activeCount = 0;
            foreach (var (src, dst) in map.Connections)
            {
                if (src < 0 || src >= InputDim)
                    throw new ArgumentOutOfRangeException(nameof(map), src, $"Conexión inválida: origen {src} fuera de [0, {InputDim}).");
                if (dst < 0 || dst >= OutputDim)
                    throw new ArgumentOutOfRangeException(nameof(map), dst, $"Conexión inválida: destino {dst} fuera de [0, {OutputDim}).");

                long key = ((long)dst << 32) | (uint)src;
                if (seen.Add(key))
                {
                    perTarget[dst].Add(src);
                    perSource[src].Add(dst);
                    activeCount++;
                }
            }

            ActiveConnectionCount = activeCount;
            IsFullyConnected = activeCount == total;
            ConnectedTargets = new int[InputDim][];
            for (int i = 0; i < InputDim; i++)
                ConnectedTargets[i] = perSource[i].ToArray();

            _weights = new float[activeCount];
            AdamM = new float[activeCount];
            AdamV = new float[activeCount];

            float stdDev = MathF.Sqrt(2.0f / Math.Max(1, InputDim));

            if (IsFullyConnected)
            {
                WeightsT = new float[total];
                for (int j = 0; j < OutputDim; j++)
                {
                    int rowOffset = j * InputDim;
                    for (int i = 0; i < InputDim; i++)
                        _weights[rowOffset + i] = (float)((rng.NextDouble() * 2.0 - 1.0) * stdDev);
                }
                SyncTransposedWeights();
            }
            else
            {
                // Build compact row-major CSR (sorted by src per row for deterministic lookup)
                RowOffsets = new int[OutputDim + 1];
                ColIndices = new int[activeCount];
                int cursor = 0;
                for (int j = 0; j < OutputDim; j++)
                {
                    RowOffsets[j] = cursor;
                    perTarget[j].Sort();
                    foreach (int src in perTarget[j])
                    {
                        ColIndices[cursor] = src;
                        _weights[cursor] = (float)((rng.NextDouble() * 2.0 - 1.0) * stdDev);
                        cursor++;
                    }
                }
                RowOffsets[OutputDim] = cursor;

                // Build compact forward CSR (by input neuron pre) + mapping to row-major CSR
                ForwardOffsets = new int[InputDim + 1];
                ForwardTargets = new int[activeCount];
                ForwardWeights = new float[activeCount];
                ForwardToRowMap = new int[activeCount];

                int fCursor = 0;
                for (int pre = 0; pre < InputDim; pre++)
                {
                    ForwardOffsets[pre] = fCursor;
                    int[] targets = ConnectedTargets[pre];
                    for (int tIdx = 0; tIdx < targets.Length; tIdx++)
                    {
                        int dst = targets[tIdx];
                        ForwardTargets[fCursor] = dst;
                        int rowIdx = FindSparseIndex(pre, dst);
                        ForwardToRowMap[fCursor] = rowIdx;
                        ForwardWeights[fCursor] = _weights[rowIdx];
                        fCursor++;
                    }
                }
                ForwardOffsets[InputDim] = fCursor;
            }
        }

        internal int FindSparseIndex(int src, int dst)
        {
            int start = RowOffsets![dst];
            int end = RowOffsets[dst + 1];
            return Array.BinarySearch(ColIndices!, start, end - start, src);
        }

        internal float GetWeight(int src, int dst)
        {
            if (IsFullyConnected)
                return _weights[dst * InputDim + src];
            int idx = FindSparseIndex(src, dst);
            return idx >= 0 ? _weights[idx] : 0f;
        }

        internal void SetWeight(int src, int dst, float value)
        {
            if (IsFullyConnected)
            {
                _weights[dst * InputDim + src] = value;
                return;
            }
            int idx = FindSparseIndex(src, dst);
            if (idx >= 0)
                _weights[idx] = value;
        }

        internal void SyncTransposedWeights()
        {
            if (WeightsT != null)
            {
                for (int j = 0; j < OutputDim; j++)
                {
                    int rowOffset = j * InputDim;
                    for (int i = 0; i < InputDim; i++)
                        WeightsT[i * OutputDim + j] = _weights[rowOffset + i];
                }
            }
            else if (ForwardWeights != null && ForwardToRowMap != null)
            {
                for (int k = 0; k < ForwardWeights.Length; k++)
                    ForwardWeights[k] = _weights[ForwardToRowMap[k]];
            }
        }

        private float[] MaterializeDenseWeights()
        {
            var dense = new float[OutputDim * InputDim];
            for (int j = 0; j < OutputDim; j++)
            {
                int rowOffset = j * InputDim;
                int start = RowOffsets![j];
                int end = RowOffsets[j + 1];
                for (int r = start; r < end; r++)
                    dense[rowOffset + ColIndices![r]] = _weights[r];
            }
            return dense;
        }

        private bool[] MaterializeMask()
        {
            var mask = new bool[OutputDim * InputDim];
            if (IsFullyConnected)
            {
                Array.Fill(mask, true);
                return mask;
            }
            for (int j = 0; j < OutputDim; j++)
            {
                int rowOffset = j * InputDim;
                int start = RowOffsets![j];
                int end = RowOffsets[j + 1];
                for (int r = start; r < end; r++)
                    mask[rowOffset + ColIndices![r]] = true;
            }
            return mask;
        }
    }
}
