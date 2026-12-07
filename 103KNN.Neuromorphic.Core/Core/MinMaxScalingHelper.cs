using System;
using System.Buffers;

namespace _103KNN.Neuromorphic.Core;

internal static class MinMaxScalingHelper
{
    internal static float[] PredictWithScaling(
        ReadOnlySpan<float> rawInput,
        int expectedIn,
        int expectedOut,
        float[]? minIn,
        float[]? maxIn,
        float[]? minOut,
        float[]? maxOut,
        Func<float[], float[]> predictNormalized)
    {
        if (rawInput.Length != expectedIn)
            throw new ArgumentException($"Dimensión de entrada inválida: se esperaban {expectedIn} valores y se recibieron {rawInput.Length}.", nameof(rawInput));

        if ((minIn == null) != (maxIn == null))
            throw new InvalidOperationException("MinIn y MaxIn deben estar ambos definidos o ambos nulos.");
        if (minIn != null && (minIn.Length != expectedIn || maxIn!.Length != expectedIn))
            throw new InvalidOperationException($"Las escalas MinIn/MaxIn deben tener longitud {expectedIn}.");

        if ((minOut == null) != (maxOut == null))
            throw new InvalidOperationException("MinOut y MaxOut deben estar ambos definidos o ambos nulos.");
        if (minOut != null && (minOut.Length != expectedOut || maxOut!.Length != expectedOut))
            throw new InvalidOperationException($"Las escalas MinOut/MaxOut deben tener longitud {expectedOut}.");

        float[] scaled = new float[expectedIn];
        if (minIn != null && maxIn != null)
        {
            for (int i = 0; i < expectedIn; i++)
            {
                float range = maxIn[i] - minIn[i];
                scaled[i] = range == 0f ? 0f : (rawInput[i] - minIn[i]) / range;
            }
        }
        else
        {
            rawInput.CopyTo(scaled);
        }

        float[] pred = predictNormalized(scaled);

        if (minOut != null && maxOut != null)
        {
            for (int k = 0; k < expectedOut && k < pred.Length; k++)
            {
                float range = maxOut[k] - minOut[k];
                pred[k] = (pred[k] * range) + minOut[k];
            }
        }

        return pred;
    }
}
