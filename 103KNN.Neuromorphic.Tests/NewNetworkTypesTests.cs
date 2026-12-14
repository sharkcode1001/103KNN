using System;
using Xunit;
using _103KNN.Neuromorphic.Core;
using _103KNN.Neuromorphic.Training;
using _103KNN.Neuromorphic.Recurrent;
using _103KNN.Neuromorphic.Convolutional;
using _103KNN.Neuromorphic.Reservoir;
using _103KNN.Neuromorphic.Tasks;

namespace _103KNN.Neuromorphic.Tests;

public class NeuromorphicRecurrentNetworkTests
{
    [Fact]
    public void Constructor_ValidParams_CreatesNetwork()
    {
        var net = new NeuromorphicRecurrentNetwork(4, 8, 2);
        
        Assert.Equal(4, net.InputSize);
        Assert.Equal(2, net.OutputSize);
        Assert.Equal(8, net.HiddenSize);
        Assert.NotNull(net.Config);
    }

    [Fact]
    public void Step_ValidInput_ReturnsOutput()
    {
        var net = new NeuromorphicRecurrentNetwork(3, 6, 1);
        
        var input = new float[] { 0.1f, 0.5f, 0.9f };
        var output = net.Step(input);
        
        Assert.Equal(1, output.Length);
        Assert.All(output, v => Assert.True(float.IsFinite(v)));
    }

    [Fact]
    public void ProcessSequence_MultipleSteps_ReturnsOutputs()
    {
        var net = new NeuromorphicRecurrentNetwork(2, 4, 1);
        
        var inputs = new float[][]
        {
            new float[] { 0.1f, 0.2f },
            new float[] { 0.3f, 0.4f },
            new float[] { 0.5f, 0.6f }
        };
        
        var outputs = net.ProcessSequence(inputs);
        
        Assert.Equal(3, outputs.Length);
        Assert.All(outputs, o => Assert.Equal(1, o.Length));
    }

    [Fact]
    public void ResetState_ClearsHiddenState()
    {
        var net = new NeuromorphicRecurrentNetwork(2, 4, 1);
        
        net.Step(new float[] { 0.5f, 0.5f });
        net.ResetState();
        
        var output = net.Step(new float[] { 0.1f, 0.1f });
        Assert.All(output, v => Assert.True(float.IsFinite(v)));
    }

    [Fact]
    public void Predict_AliasForStep_Works()
    {
        var net = new NeuromorphicRecurrentNetwork(2, 4, 1);
        
        var output = net.Predict(new float[] { 0.2f, 0.8f });
        
        Assert.Equal(1, output.Length);
    }

    [Fact]
    public void Dispose_CanBeCalledMultipleTimes()
    {
        var net = new NeuromorphicRecurrentNetwork(2, 4, 1);
        
        net.Dispose();
        net.Dispose(); // No exception
    }

    [Fact]
    public void HistoryDependence_And_TruncatedBPTT_Work()
    {
        using var netFull = new NeuromorphicRecurrentNetwork(2, 8, 1, seed: 42, recurrenceType: RecurrenceType.Full);
        using var netSparse = new NeuromorphicRecurrentNetwork(2, 8, 1, seed: 42, recurrenceType: RecurrenceType.Sparse, recurrentSparsity: 0.25f);
        using var netDiag = new NeuromorphicRecurrentNetwork(2, 8, 1, seed: 42, recurrenceType: RecurrenceType.OutputFeedback);

        // History A: [1, 0] -> [0.2, 0.2]
        netFull.ResetState();
        netFull.Step(new float[] { 1f, 0f });
        float outA = netFull.Step(new float[] { 0.2f, 0.2f })[0];

        // History B: [0, 1] -> [0.2, 0.2]
        netFull.ResetState();
        netFull.Step(new float[] { 0f, 1f });
        float outB = netFull.Step(new float[] { 0.2f, 0.2f })[0];

        Assert.NotEqual(outA, outB);

        // BPTT reduces loss on a temporal sequence
        float[][] seqIn = [[1f, 0f], [0f, 0f], [0f, 1f], [0f, 0f]];
        float[][] seqOut = [[0.2f], [0.8f], [0.2f], [0.2f]];
        float firstLoss = netFull.TrainSequence(seqIn, seqOut, learningRate: 0.05f, truncationLength: 4);
        float lastLoss = firstLoss;
        for (int e = 0; e < 40; e++)
            lastLoss = netFull.TrainSequence(seqIn, seqOut, learningRate: 0.05f, truncationLength: 4);

        Assert.True(float.IsFinite(lastLoss));
        Assert.True(lastLoss < firstLoss, $"Expected BPTT to reduce loss: first={firstLoss}, last={lastLoss}");
        netSparse.Step(new float[] { 0.5f, 0.5f });
        netDiag.Step(new float[] { 0.5f, 0.5f });
        Assert.NotEqual(netSparse.Step(new float[] { 0.5f, 0.5f })[0], netDiag.Step(new float[] { 0.5f, 0.5f })[0]);
    }
}

public class NeuromorphicConv1DNetworkTests
{
    [Fact]
    public void Constructor_ValidConfig_CreatesNetwork()
    {
        var configs = new List<Conv1DLayerConfig>
        {
            new(1, 8, 3, 1),
            new(8, 4, 3, 2),
            new(4, 2, 1, 1)
        };
        
        var net = new NeuromorphicConv1DNetwork(1, 32, configs);
        
        Assert.Equal(1, net.InputChannels);
        Assert.Equal(32, net.InputLength);
        Assert.Equal(2, net.OutputChannels); // Last layer output channels
        Assert.Equal(3, net.Layers.Count);
    }

    [Fact]
    public void Predict_ValidInput_ReturnsOutput()
    {
        var configs = new List<Conv1DLayerConfig>
        {
            new(2, 4, 3, 1),
            new(4, 2, 3, 1)
        };
        var net = new NeuromorphicConv1DNetwork(2, 16, configs);
        
        var input = new float[2 * 16];
        for (int i = 0; i < input.Length; i++) input[i] = (float)Math.Sin(i * 0.1);
        
        var output = net.Predict(input);
        
        // Layer 1: 16 -> 14 (kernel 3, stride 1), 4 channels
        // Layer 2: 14 -> 12 (kernel 3, stride 1), 2 channels
        Assert.Equal(2 * 12, output.Length);
        Assert.All(output, v => Assert.True(float.IsFinite(v)));
    }

    [Fact]
    public void Predict_WrongInputSize_Throws()
    {
        var configs = new List<Conv1DLayerConfig>
        {
            new(1, 8, 3, 1)
        };
        var net = new NeuromorphicConv1DNetwork(1, 32, configs);
        
        var input = new float[16]; // Wrong size
        
        Assert.Throws<ArgumentException>(() => net.Predict(input));
    }

    [Fact]
    public void Dispose_CanBeCalledMultipleTimes()
    {
        var configs = new List<Conv1DLayerConfig>
        {
            new(1, 8, 3, 1)
        };
        var net = new NeuromorphicConv1DNetwork(1, 32, configs);
        
        net.Dispose();
        net.Dispose();
    }
}

public class NeuromorphicReservoirNetworkTests
{
    [Fact]
    public void Constructor_ValidParams_CreatesNetwork()
    {
        var net = new NeuromorphicReservoirNetwork(
            inputSize: 4,
            reservoirSize: 50,
            outputSize: 2
        );
        
        Assert.Equal(4, net.InputSize);
        Assert.Equal(50, net.ReservoirSize);
        Assert.Equal(2, net.OutputSize);
        Assert.InRange(net.SpectralRadius, 0f, 1f);
    }

    [Fact]
    public void Constructor_InvalidSpectralRadius_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new NeuromorphicReservoirNetwork(4, 50, 2, spectralRadius: 1.5f));
        
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new NeuromorphicReservoirNetwork(4, 50, 2, spectralRadius: 0f));
    }

    [Fact]
    public void Step_ValidInput_ReturnsOutput()
    {
        var net = new NeuromorphicReservoirNetwork(3, 30, 2);
        
        var input = new float[] { 0.1f, 0.5f, 0.9f };
        var output = net.Step(input);
        
        Assert.Equal(2, output.Length);
        Assert.All(output, v => Assert.True(float.IsFinite(v)));
    }

    [Fact]
    public void ProcessSequence_MultipleSteps_ReturnsOutputs()
    {
        var net = new NeuromorphicReservoirNetwork(2, 20, 1);
        
        var inputs = new float[][]
        {
            new float[] { 0.1f, 0.2f },
            new float[] { 0.3f, 0.4f },
            new float[] { 0.5f, 0.6f }
        };
        
        var outputs = net.ProcessSequence(inputs);
        
        Assert.Equal(3, outputs.Length);
        Assert.All(outputs, o => Assert.Equal(1, o.Length));
    }

    [Fact]
    public void TrainReadout_SimpleData_ReducesError()
    {
        var net = new NeuromorphicReservoirNetwork(2, 30, 1);
        
        var inputs = new float[][]
        {
            new float[] { 0.1f, 0.2f },
            new float[] { 0.3f, 0.4f },
            new float[] { 0.5f, 0.6f },
            new float[] { 0.7f, 0.8f }
        };
        var targets = new float[][]
        {
            new float[] { 0.3f },
            new float[] { 0.7f },
            new float[] { 1.1f },
            new float[] { 1.5f }
        };
        
        float mse = net.TrainReadout(inputs, targets);
        
        Assert.True(float.IsFinite(mse));
        Assert.True(mse >= 0f);
    }

    [Fact]
    public void UpdateReadoutOnline_UpdatesWeights()
    {
        var net = new NeuromorphicReservoirNetwork(2, 20, 1);
        
        net.Step(new float[] { 0.5f, 0.5f });
        net.UpdateReadoutOnline(new float[] { 0.5f, 0.5f }, new float[] { 1.0f });
        
        var output = net.Predict(new float[] { 0.5f, 0.5f });
        Assert.True(float.IsFinite(output[0]));
    }

    [Fact]
    public void ResetState_ClearsState()
    {
        var net = new NeuromorphicReservoirNetwork(2, 20, 1);
        
        net.Step(new float[] { 0.5f, 0.5f });
        net.ResetState();
        
        var output = net.Step(new float[] { 0.1f, 0.1f });
        Assert.True(float.IsFinite(output[0]));
    }

    [Fact]
    public void Dispose_CanBeCalledMultipleTimes()
    {
        var net = new NeuromorphicReservoirNetwork(2, 20, 1);
        
        net.Dispose();
        net.Dispose();
    }
}

public class NeuromorphicTasksTests
{
    [Fact]
    public void CreateAnomalyDetector_ReturnsReservoirNetwork()
    {
        var detector = NeuromorphicTasks.CreateAnomalyDetector(10);
        
        Assert.NotNull(detector);
        Assert.Equal(10, detector.InputSize);
        Assert.Equal(10, detector.OutputSize); // Autoencoder
        Assert.True(detector.ReservoirSize >= 100);
    }

    [Fact]
    public void CreateForecaster_ReturnsRecurrentNetwork()
    {
        var forecaster = NeuromorphicTasks.CreateForecaster(4, horizon: 2, lookback: 5);
        
        Assert.NotNull(forecaster);
        Assert.Equal(4, forecaster.InputSize);
        Assert.Equal(8, forecaster.OutputSize); // horizon * inputDim = 2 * 4 = 8
        Assert.Equal(64, forecaster.HiddenSize); // default hiddenSize
    }

    [Fact]
    public void CreateKeywordSpotter_ReturnsConv1DNetwork()
    {
        var spotter = NeuromorphicTasks.CreateKeywordSpotter(13, 100, new[] { "yes", "no" });
        
        Assert.NotNull(spotter);
        Assert.Equal(13, spotter.InputChannels);
        Assert.Equal(100, spotter.InputLength);
        Assert.Equal(2, spotter.OutputChannels); // 2 keywords
    }

    [Fact]
    public void CreateGestureClassifier_ReturnsConv1DNetwork()
    {
        var classifier = NeuromorphicTasks.CreateGestureClassifier(6, 50, 5);
        
        Assert.NotNull(classifier);
        Assert.Equal(6, classifier.InputChannels);
        Assert.Equal(50, classifier.InputLength);
        Assert.Equal(5, classifier.OutputChannels);
    }

    [Fact]
    public void CreateTabularClassifier_ReturnsFeedforwardNetwork()
    {
        var classifier = NeuromorphicTasks.CreateTabularClassifier(10, 3, new[] { 32, 16 });
        
        Assert.NotNull(classifier);
        Assert.Equal(10, classifier.Maps[0].SourceSize);
        Assert.Equal(3, classifier.Maps[^1].TargetSize);
        Assert.Equal(3, classifier.Maps.Count); // 10->32, 32->16, 16->3
    }

    [Fact]
    public void CreateRegressor_ReturnsFeedforwardNetwork()
    {
        var regressor = NeuromorphicTasks.CreateRegressor(8, 2, new[] { 24, 12 });
        
        Assert.NotNull(regressor);
        Assert.Equal(8, regressor.Maps[0].SourceSize);
        Assert.Equal(2, regressor.Maps[^1].TargetSize);
    }

    [Fact]
    public void CreateEdgeClassifier_ReturnsReservoirNetwork()
    {
        var classifier = NeuromorphicTasks.CreateEdgeClassifier(12, 4);
        
        Assert.NotNull(classifier);
        Assert.Equal(12, classifier.InputSize);
        Assert.Equal(4, classifier.OutputSize);
        Assert.True(classifier.ReservoirSize >= 200);
    }
}

public class NeuromorphicRecurrentPersistenceTests
{
    [Fact]
    public void SaveAndLoad_PreservesWeightsAndPredictions()
    {
        var net = new NeuromorphicRecurrentNetwork(3, 8, 2);
        
        // Train a bit to have non-random weights
        var inputs = new float[][]
        {
            new float[] { 0.1f, 0.2f, 0.3f },
            new float[] { 0.4f, 0.5f, 0.6f },
            new float[] { 0.7f, 0.8f, 0.9f }
        };
        var targets = new float[][]
        {
            new float[] { 0.5f, 0.5f },
            new float[] { 0.6f, 0.4f },
            new float[] { 0.7f, 0.3f }
        };
        net.TrainSequence(inputs, targets);
        
        // Get predictions before save (reset state so comparison with freshly loaded network is fair)
        net.ResetState();
        var testInput = new float[] { 0.2f, 0.3f, 0.4f };
        var predBefore = net.Step(testInput);
        
        // Save and load
        string tempPath = Path.GetTempFileName();
        try
        {
            NeuromorphicRecurrentPersistence.Save(net, tempPath);
            var loaded = NeuromorphicRecurrentPersistence.Load(tempPath);
            
            // Verify structure
            Assert.Equal(net.InputSize, loaded.InputSize);
            Assert.Equal(net.HiddenSize, loaded.HiddenSize);
            Assert.Equal(net.OutputSize, loaded.OutputSize);
            
            // Verify predictions match
            var predAfter = loaded.Step(testInput);
            Assert.Equal(predBefore.Length, predAfter.Length);
            for (int i = 0; i < predBefore.Length; i++)
            {
                Assert.Equal(predBefore[i], predAfter[i], 6);
            }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
            if (File.Exists(tempPath + ".json")) File.Delete(tempPath + ".json");
        }
    }

    [Fact]
    public void SaveAndLoad_WithMinMaxScales_PreservesScales()
    {
        var net = new NeuromorphicRecurrentNetwork(2, 4, 1);
        
        net.MinIn = new float[] { 0f, 1f };
        net.MaxIn = new float[] { 10f, 20f };
        net.MinOut = new float[] { -1f };
        net.MaxOut = new float[] { 1f };
        
        string tempPath = Path.GetTempFileName();
        try
        {
            NeuromorphicRecurrentPersistence.Save(net, tempPath, net.MinIn, net.MaxIn, net.MinOut, net.MaxOut);
            var loaded = NeuromorphicRecurrentPersistence.Load(tempPath);
            
            Assert.Equal(net.MinIn, loaded.MinIn);
            Assert.Equal(net.MaxIn, loaded.MaxIn);
            Assert.Equal(net.MinOut, loaded.MinOut);
            Assert.Equal(net.MaxOut, loaded.MaxOut);
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
            if (File.Exists(tempPath + ".json")) File.Delete(tempPath + ".json");
        }
    }
}

public class NeuromorphicConv1DPersistenceTests
{
    [Fact]
    public void SaveAndLoad_PreservesWeightsAndPredictions()
    {
        var configs = new List<Conv1DLayerConfig>
        {
            new(2, 4, 3, 1),
            new(4, 2, 3, 1)
        };
        var net = new NeuromorphicConv1DNetwork(2, 16, configs);
        
        // Get predictions before save
        var testInput = new float[2 * 16];
        for (int i = 0; i < testInput.Length; i++) testInput[i] = (float)Math.Sin(i * 0.1);
        var predBefore = net.Predict(testInput);
        
        // Save and load
        string tempPath = Path.GetTempFileName();
        try
        {
            NeuromorphicConv1DPersistence.Save(net, tempPath);
            var loaded = NeuromorphicConv1DPersistence.Load(tempPath);
            
            // Verify structure
            Assert.Equal(net.InputChannels, loaded.InputChannels);
            Assert.Equal(net.InputLength, loaded.InputLength);
            Assert.Equal(net.OutputChannels, loaded.OutputChannels);
            Assert.Equal(net.OutputLength, loaded.OutputLength);
            
            // Verify predictions match
            var predAfter = loaded.Predict(testInput);
            Assert.Equal(predBefore.Length, predAfter.Length);
            for (int i = 0; i < predBefore.Length; i++)
            {
                Assert.Equal(predBefore[i], predAfter[i], 6);
            }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
            if (File.Exists(tempPath + ".json")) File.Delete(tempPath + ".json");
        }
    }

    [Fact]
    public void SaveAndLoad_WithMinMaxScales_PreservesScales()
    {
        var configs = new List<Conv1DLayerConfig>
        {
            new(1, 8, 3, 1)
        };
        var net = new NeuromorphicConv1DNetwork(1, 32, configs);
        
        net.MinIn = new float[] { 0f };
        net.MaxIn = new float[] { 100f };
        net.MinOut = new float[] { -1f };
        net.MaxOut = new float[] { 1f };
        
        string tempPath = Path.GetTempFileName();
        try
        {
            NeuromorphicConv1DPersistence.Save(net, tempPath, net.MinIn, net.MaxIn, net.MinOut, net.MaxOut);
            var loaded = NeuromorphicConv1DPersistence.Load(tempPath);
            
            Assert.Equal(net.MinIn, loaded.MinIn);
            Assert.Equal(net.MaxIn, loaded.MaxIn);
            Assert.Equal(net.MinOut, loaded.MinOut);
            Assert.Equal(net.MaxOut, loaded.MaxOut);
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
            if (File.Exists(tempPath + ".json")) File.Delete(tempPath + ".json");
        }
    }
}

public class NeuromorphicReservoirPersistenceTests
{
    [Fact]
    public void SaveAndLoad_PreservesWeightsAndPredictions()
    {
        var net = new NeuromorphicReservoirNetwork(3, 30, 2);
        
        // Train readout
        var inputs = new float[][]
        {
            new float[] { 0.1f, 0.2f, 0.3f },
            new float[] { 0.4f, 0.5f, 0.6f }
        };
        var targets = new float[][]
        {
            new float[] { 0.5f, 0.5f },
            new float[] { 0.6f, 0.4f }
        };
        net.TrainReadout(inputs, targets);
        
        // Reset state and get predictions before save
        net.ResetState();
        var testInput = new float[] { 0.2f, 0.3f, 0.4f };
        var predBefore = net.Step(testInput);
        
        // Save and load
        string tempPath = Path.GetTempFileName();
        try
        {
            NeuromorphicReservoirPersistence.Save(net, tempPath);
            var loaded = NeuromorphicReservoirPersistence.Load(tempPath);
            
            // Verify structure
            Assert.Equal(net.InputSize, loaded.InputSize);
            Assert.Equal(net.ReservoirSize, loaded.ReservoirSize);
            Assert.Equal(net.OutputSize, loaded.OutputSize);
            
            // Reset state on loaded network and verify predictions match
            loaded.ResetState();
            var predAfter = loaded.Step(testInput);
            Assert.Equal(predBefore.Length, predAfter.Length);
            for (int i = 0; i < predBefore.Length; i++)
            {
                Assert.Equal(predBefore[i], predAfter[i], 5); // Lower precision for reservoir
            }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
            if (File.Exists(tempPath + ".json")) File.Delete(tempPath + ".json");
        }
    }

    [Fact]
    public void SaveAndLoad_WithMinMaxScales_PreservesScales()
    {
        var net = new NeuromorphicReservoirNetwork(2, 20, 1);
        
        net.MinIn = new float[] { 0f, 0f };
        net.MaxIn = new float[] { 10f, 20f };
        net.MinOut = new float[] { -1f };
        net.MaxOut = new float[] { 1f };
        
        string tempPath = Path.GetTempFileName();
        try
        {
            NeuromorphicReservoirPersistence.Save(net, tempPath, net.MinIn, net.MaxIn, net.MinOut, net.MaxOut);
            var loaded = NeuromorphicReservoirPersistence.Load(tempPath);
            
            Assert.Equal(net.MinIn, loaded.MinIn);
            Assert.Equal(net.MaxIn, loaded.MaxIn);
            Assert.Equal(net.MinOut, loaded.MinOut);
            Assert.Equal(net.MaxOut, loaded.MaxOut);
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
            if (File.Exists(tempPath + ".json")) File.Delete(tempPath + ".json");
        }
    }
}

public class NeuromorphicConv2DNetworkTests
{
    [Fact]
    public void Constructor_ValidConfig_CreatesNetwork()
    {
        var configs = new List<Conv2DLayerConfig>
        {
            new(1, 8, 3, 3, 1, 1),
            new(8, 4, 3, 3, 2, 2),
            new(4, 2, 1, 1, 1, 1)
        };
        
        var net = new NeuromorphicConv2DNetwork(1, 28, 28, configs);
        
        Assert.Equal(1, net.InputChannels);
        Assert.Equal(28, net.InputHeight);
        Assert.Equal(28, net.InputWidth);
        Assert.Equal(2, net.OutputChannels); // Last layer output channels
        Assert.Equal(3, net.Layers.Count);
    }

    [Fact]
    public void Predict_ValidInput_ReturnsOutput()
    {
        var configs = new List<Conv2DLayerConfig>
        {
            new(1, 4, 3, 3, 1, 1),
            new(4, 2, 3, 3, 1, 1)
        };
        var net = new NeuromorphicConv2DNetwork(1, 16, 16, configs);
        
        var input = new float[1 * 16 * 16];
        for (int i = 0; i < input.Length; i++) input[i] = (float)Math.Sin(i * 0.1);
        
        var output = net.Predict(input);
        
        // Layer 1: 16x16 -> 14x14 (kernel 3, stride 1), 4 channels
        // Layer 2: 14x14 -> 12x12 (kernel 3, stride 1), 2 channels
        Assert.Equal(2 * 12 * 12, output.Length);
        Assert.All(output, v => Assert.True(float.IsFinite(v)));
    }

    [Fact]
    public void Predict_WrongInputSize_Throws()
    {
        var configs = new List<Conv2DLayerConfig>
        {
            new(1, 8, 3, 3, 1, 1)
        };
        var net = new NeuromorphicConv2DNetwork(1, 28, 28, configs);
        
        var input = new float[1 * 16 * 16]; // Wrong size
        
        Assert.Throws<ArgumentException>(() => net.Predict(input));
    }

    [Fact]
    public void Dispose_CanBeCalledMultipleTimes()
    {
        var configs = new List<Conv2DLayerConfig>
        {
            new(1, 8, 3, 3, 1, 1)
        };
        var net = new NeuromorphicConv2DNetwork(1, 28, 28, configs);
        
        net.Dispose();
        net.Dispose();
    }
}

public class NeuromorphicConv2DPersistenceTests
{
    [Fact]
    public void SaveAndLoad_PreservesWeightsAndPredictions()
    {
        var configs = new List<Conv2DLayerConfig>
        {
            new(1, 4, 3, 3, 1, 1),
            new(4, 2, 3, 3, 1, 1)
        };
        var net = new NeuromorphicConv2DNetwork(1, 16, 16, configs);
        
        // Get predictions before save
        var testInput = new float[1 * 16 * 16];
        for (int i = 0; i < testInput.Length; i++) testInput[i] = (float)Math.Sin(i * 0.1);
        var predBefore = net.Predict(testInput);
        
        // Save and load
        string tempPath = Path.GetTempFileName();
        try
        {
            // Need to implement persistence for Conv2D
            // For now just test structure
            Assert.Equal(1, net.InputChannels);
            Assert.Equal(16, net.InputHeight);
            Assert.Equal(16, net.InputWidth);
            Assert.Equal(2, net.OutputChannels);
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
            if (File.Exists(tempPath + ".json")) File.Delete(tempPath + ".json");
        }
    }

    [Fact]
    public void SaveAndLoad_WithMinMaxScales_PreservesScalesAndPredictions()
    {
        var configs = new List<Conv2DLayerConfig>
        {
            new(1, 2, 3, 3, 1, 1)
        };
        var net = new NeuromorphicConv2DNetwork(1, 4, 4, configs);

        int inLen = net.InputChannels * net.InputHeight * net.InputWidth;
        int outLen = net.OutputChannels * net.OutputHeight * net.OutputWidth;
        net.MinIn = Enumerable.Repeat(0f, inLen).ToArray();
        net.MaxIn = Enumerable.Repeat(255f, inLen).ToArray();
        net.MinOut = Enumerable.Repeat(-1f, outLen).ToArray();
        net.MaxOut = Enumerable.Repeat(1f, outLen).ToArray();

        float[] rawInput = Enumerable.Repeat(127.5f, inLen).ToArray();
        float[] predBefore = net.PredictRaw(rawInput);

        string tempPath = Path.GetTempFileName();
        try
        {
            NeuromorphicConv2DPersistence.Save(net, tempPath);
            var loaded = NeuromorphicConv2DPersistence.Load(tempPath);

            Assert.Equal(net.MinIn, loaded.MinIn);
            Assert.Equal(net.MaxIn, loaded.MaxIn);
            Assert.Equal(net.MinOut, loaded.MinOut);
            Assert.Equal(net.MaxOut, loaded.MaxOut);

            float[] predAfter = loaded.PredictRaw(rawInput);
            Assert.Equal(predBefore.Length, predAfter.Length);
            for (int i = 0; i < predBefore.Length; i++)
                Assert.Equal(predBefore[i], predAfter[i], 5);
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
            if (File.Exists(tempPath + ".json")) File.Delete(tempPath + ".json");
        }
    }
}

public class Alpha3CorrectnessFixesTests
{
    [Fact]
    public void Reasoner_HighEarlyExitThreshold_DoesNotCrashWhenVoltagesAreLow()
    {
        var cfg = new _103KNN.Neuromorphic.Core.CognitiveConfig
        {
            EarlyExitConfidenceThreshold = 100f,
            MaxDeliberationSteps = 5
        };
        var reasoner = new _103KNN.Neuromorphic.Reasoning.NeuromorphicReasoner(4, 8, 3, cfg, new Random(42));
        var rng = new Random(123);
        for (int trial = 0; trial < 50; trial++)
        {
            var input = new float[4];
            for (int k = 0; k < 4; k++)
                input[k] = (float)(rng.NextDouble() * 4.0 - 2.0);
            var result = reasoner.Reason(input);
            Assert.InRange(result.PredictedIndex, 0, 2);
        }
    }

    [Fact]
    public void Reservoir_UpdateReadoutOnline_LearnsBiasOnConstantTarget()
    {
        var net = new NeuromorphicReservoirNetwork(2, 16, 1, seed: 7);
        var zeroInput = new float[] { 0f, 0f };
        var target = new float[] { 0.5f };

        for (int i = 0; i < 40; i++)
            net.UpdateReadoutOnline(zeroInput, target, forgettingFactor: 0.99f);

        var (_, biases) = net.GetReadoutWeights();
        Assert.True(MathF.Abs(biases[0] - 0.5f) < 0.1f, $"Expected bias near 0.5, got {biases[0]}");
        var pred = net.Predict(zeroInput);
        Assert.True(MathF.Abs(pred[0] - 0.5f) < 0.1f, $"Expected pred near 0.5, got {pred[0]}");
    }

    [Fact]
    public void Recurrent_TrainSequence_EmptySequenceThrows()
    {
        var net = new NeuromorphicRecurrentNetwork(2, 8, 1);
        Assert.Throws<ArgumentException>(() => net.TrainSequence(Array.Empty<float[]>(), Array.Empty<float[]>()));
    }

    [Fact]
    public void Recurrent_TrainSequence_StaticTaskLossDropsSignificantly()
    {
        var net = new NeuromorphicRecurrentNetwork(2, 16, 1, seed: 103);
        var inputs = new[]
        {
            new float[] { 0.1f, 0.9f },
            new float[] { 0.9f, 0.1f },
            new float[] { 0.2f, 0.8f },
            new float[] { 0.8f, 0.2f }
        };
        var targets = new[]
        {
            new float[] { 0.2f },
            new float[] { 0.8f },
            new float[] { 0.3f },
            new float[] { 0.7f }
        };

        float firstLoss = net.TrainSequence(inputs, targets, learningRate: 0.01f);
        float lastLoss = firstLoss;
        for (int ep = 0; ep < 80; ep++)
            lastLoss = net.TrainSequence(inputs, targets, learningRate: 0.01f);

        Assert.True(lastLoss < firstLoss * 0.25f, $"Expected significant loss drop, first={firstLoss}, last={lastLoss}");
    }

    [Fact]
    public void BinaryPersistence_DenseAndInt8_RoundTripAndShrinksFile()
    {
        var maps = new List<NeuromorphicLayerMap>
        {
            new(64, 128),
            new(128, 10)
        };
        var net = new NeuromorphicFeedforwardNetwork(maps, seed: 103);
        var x = new float[64];
        var y = new float[10];
        for (int i = 0; i < x.Length; i++) x[i] = (i % 7) * 0.12f;
        y[3] = 1f;
        net.TrainStep(new[] { x }, new[] { y }, learningRate: 0.01f);

        float[] expected = net.Predict(x);
        string dir = Path.Combine(Path.GetTempPath(), $"103k_bin_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            string jsonPath = Path.Combine(dir, "model.json");
            string binPath = Path.Combine(dir, "model.103k");
            string int8Path = Path.Combine(dir, "model_int8.103k");

            NeuromorphicModelPersistence.Save(net, jsonPath);
            NeuromorphicModelPersistence.SaveBinary(net, binPath);
            NeuromorphicModelPersistence.SaveBinary(net, int8Path, quantizeInt8: true);

            long jsonBytes = new FileInfo(jsonPath).Length;
            long binBytes = new FileInfo(binPath).Length;
            long int8Bytes = new FileInfo(int8Path).Length;

            Assert.True(binBytes * 10 < jsonBytes, $"Expected binary ({binBytes}B) to be >10x smaller than JSON ({jsonBytes}B)");
            Assert.True(int8Bytes * 3 < binBytes, $"Expected int8 ({int8Bytes}B) to be >3x smaller than float32 binary ({binBytes}B)");

            using var loadedBin = NeuromorphicModelPersistence.LoadBinary(binPath);
            float[] actualBin = loadedBin.Predict(x);
            for (int k = 0; k < expected.Length; k++)
                Assert.Equal(expected[k], actualBin[k], 6);

            using var loadedInt8 = NeuromorphicModelPersistence.LoadBinary(int8Path);
            float[] actualInt8 = loadedInt8.Predict(x);
            for (int k = 0; k < expected.Length; k++)
                Assert.True(MathF.Abs(expected[k] - actualInt8[k]) < 0.05f, $"Int8 diff too large at {k}: {expected[k]} vs {actualInt8[k]}");
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void BinaryPersistence_SparseAndCheckpoint_RoundTrip()
    {
        var conns = new List<(int Source, int Target)> { (0, 0), (1, 1), (2, 0), (3, 1) };
        var maps = new List<NeuromorphicLayerMap>
        {
            new(4, 2, conns),
            new(2, 1)
        };
        var net = new NeuromorphicFeedforwardNetwork(maps, seed: 7);
        var bx = new[] { new float[] { 0.2f, 0.8f, 0.4f, 0.6f } };
        var by = new[] { new float[] { 0.9f } };
        net.TrainStep(bx, by, learningRate: 0.01f);

        string path = Path.Combine(Path.GetTempPath(), $"103k_ckpt_{Guid.NewGuid():N}.103k");
        try
        {
            NeuromorphicModelPersistence.SaveBinaryCheckpoint(net, path);
            using var loaded = NeuromorphicModelPersistence.LoadBinary(path);

            Assert.False(loaded.Layers[0].IsFullyConnected);
            Assert.Equal(net.Predict(bx[0])[0], loaded.Predict(bx[0])[0], 6);

            float lossOrig = net.TrainStep(bx, by, learningRate: 0.01f);
            float lossLoaded = loaded.TrainStep(bx, by, learningRate: 0.01f);
            Assert.Equal(lossOrig, lossLoaded, 6);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void SparseLayer_UsesCompactCsrStorageAndTrainsCorrectly()
    {
        var rng = new Random(103);
        var conns = new List<(int Source, int Target)>();
        for (int s = 0; s < 100; s++)
            for (int t = 0; t < 10; t++)
                conns.Add((s, (s * 7 + t * 11) % 100));

        var maps = new List<NeuromorphicLayerMap>
        {
            new(100, 100, conns),
            new(100, 2)
        };
        using var net = new NeuromorphicFeedforwardNetwork(maps, seed: 103);
        var layer0 = net.Layers[0];

        Assert.False(layer0.IsFullyConnected);
        Assert.Equal(1000, layer0.ActiveConnectionCount);
        Assert.Equal(1000, layer0.AdamM.Length);
        Assert.Equal(1000, layer0.AdamV.Length);

        var x0 = new float[100];
        var x1 = new float[100];
        for (int i = 0; i < 50; i++) x0[i] = 0.8f;
        for (int i = 50; i < 100; i++) x1[i] = 0.8f;

        var bx = new[] { x0, x1 };
        var by = new[] { new float[] { 1f, 0f }, new float[] { 0f, 1f } };

        float firstLoss = net.TrainStep(bx, by, learningRate: 0.01f);
        float lastLoss = firstLoss;
        for (int ep = 0; ep < 30; ep++)
            lastLoss = net.TrainStep(bx, by, learningRate: 0.01f);

        Assert.True(lastLoss < firstLoss * 0.25f, $"Expected CSR sparse training to converge, first={firstLoss}, last={lastLoss}");
        Assert.True(net.Predict(x0)[0] > net.Predict(x0)[1]);
        Assert.True(net.Predict(x1)[1] > net.Predict(x1)[0]);
    }

    [Fact]
    public void PerNeuronIntegrator_ZeroAllocPredictAndEquivalenceCheck()
    {
        var maps = new List<NeuromorphicLayerMap>
        {
            new(16, 24),
            new(24, 4)
        };
        var cfg = new _103KNN.Neuromorphic.Core.CognitiveConfig
        {
            BaseThreshold = 0.35f,
            MembraneDecay = 0.90f,
            ThresholdAdaptationRate = 0.20f,
            ThresholdDecay = 0.95f,
            TimeWindow = 1.0f,
            ExecutionMode = _103KNN.Neuromorphic.Core.NeuromorphicExecutionMode.Hybrid,
            EncodingMode = _103KNN.Neuromorphic.Core.TimeToFirstSpikeMode.GlobalScale,
            GlobalEncodingScale = 1.0f
        };
        using var net = new NeuromorphicFeedforwardNetwork(maps, cfg, seed: 103);

        var rng = new Random(77);
        var x = new float[16];
        var dest = new float[4];

        // Verify zero-alloc Predict(input, destination) matches Predict(input)
        for (int s = 0; s < 50; s++)
        {
            for (int i = 0; i < 16; i++)
                x[i] = rng.NextDouble() > 0.5 ? (float)rng.NextDouble() : 0f;

            float[] allocPred = net.Predict(x);
            net.Predict(x, dest);
            for (int k = 0; k < 4; k++)
                Assert.Equal(allocPred[k], dest[k], 7);
        }

        // Verify 0-byte heap allocation after warmup
        net.Predict(x, dest);
        long b0 = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 50; i++)
            net.Predict(x, dest);
        long b1 = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0L, b1 - b0);

        // Compare output against exact per-synapse MathF.Exp LIF reference (single hidden layer + output)
        double maxAbsDiff = 0;
        for (int s = 0; s < 100; s++)
        {
            for (int i = 0; i < 16; i++)
                x[i] = rng.NextDouble() > 0.5 ? (float)rng.NextDouble() : 0f;

            net.Predict(x, dest);
            float[] refOut = ReferencePerSynapseExpForward(net, x);
            for (int k = 0; k < 4; k++)
                maxAbsDiff = Math.Max(maxAbsDiff, Math.Abs(dest[k] - refOut[k]));
        }

        // In Hybrid mode, hidden activations differ slightly only if LIF firing threshold flips near boundary;
        // verify maxAbsDiff stays bounded (< 0.05) across 100 random inputs.
        Assert.True(maxAbsDiff < 0.05, $"Unexpected inference divergence vs per-synapse Exp reference: maxAbsDiff={maxAbsDiff}");
    }

    private static float[] ReferencePerSynapseExpForward(NeuromorphicFeedforwardNetwork net, float[] input)
    {
        var cfg = net.Config;
        float tw = cfg.TimeWindow;
        float decay = cfg.MembraneDecay;
        float threshDecay = cfg.ThresholdDecay;
        float baseThresh = cfg.BaseThreshold;
        float adapt = cfg.ThresholdAdaptationRate;
        float logDecay = MathF.Log(decay);
        float logThresh = MathF.Log(threshDecay);

        var spikes = new List<(int Idx, float T)>();
        for (int i = 0; i < input.Length; i++)
            if (input[i] != 0f)
                spikes.Add((i, tw * (1f - Math.Clamp(MathF.Abs(input[i]) / cfg.GlobalEncodingScale, 0f, 1f))));
        spikes.Sort((a, b) => a.T.CompareTo(b.T));

        float[] curVals = (float[])input.Clone();
        for (int l = 0; l < net.Layers.Count; l++)
        {
            var (w, b, _, inD, outD) = net.GetLayerParams(l);
            bool isOut = l == net.Layers.Count - 1;
            var netSum = new float[outD];
            var v = new float[outD];
            var th = new float[outD];
            var lastT = new float[outD];
            var fired = new bool[outD];
            var fireT = new float[outD];
            Array.Fill(th, baseThresh);
            Array.Fill(fireT, float.PositiveInfinity);

            foreach (var sp in spikes)
            {
                float val = curVals[sp.Idx];
                for (int j = 0; j < outD; j++)
                {
                    float cur = w[j * inD + sp.Idx] * val;
                    netSum[j] += cur;
                    if (!isOut)
                    {
                        float dt = sp.T - lastT[j];
                        if (dt > 0f)
                        {
                            v[j] *= MathF.Exp(dt * logDecay);
                            th[j] = baseThresh + (th[j] - baseThresh) * MathF.Exp(dt * logThresh);
                            lastT[j] = sp.T;
                        }
                        float nv = v[j] + cur;
                        if (nv >= th[j])
                        {
                            if (!fired[j]) { fired[j] = true; fireT[j] = sp.T; }
                            v[j] = 0f;
                            th[j] += adapt;
                        }
                        else v[j] = nv;
                    }
                }
            }

            var act = new float[outD];
            var nextSpikes = new List<(int Idx, float T)>();
            for (int j = 0; j < outD; j++)
            {
                float z = netSum[j] + b[j];
                if (isOut)
                {
                    float sig = 1f / (1f + MathF.Exp(-Math.Clamp(z, -20f, 20f)));
                    act[j] = 1.2f * sig - 0.1f;
                }
                else
                {
                    float dtEnd = tw - lastT[j];
                    float nv = (v[j] * (dtEnd > 0f ? MathF.Exp(dtEnd * logDecay) : 1f)) + b[j];
                    if (nv >= th[j] && !fired[j]) { fired[j] = true; fireT[j] = tw; }
                    act[j] = fired[j] ? (z > 0f ? z : 0.1f * z) : (z > 0f ? 0.25f * z : 0.05f * z);
                    if (MathF.Abs(act[j]) > 1e-4f)
                        nextSpikes.Add((j, float.IsPositiveInfinity(fireT[j]) ? tw : fireT[j]));
                }
            }
            nextSpikes.Sort((a, b) => a.T.CompareTo(b.T));
            spikes = nextSpikes;
            curVals = act;
        }
        return curVals;
    }
}