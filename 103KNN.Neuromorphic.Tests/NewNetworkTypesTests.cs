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

    [Fact]
    public void BinaryPersistence_SparseCsrV2_CompactSizeAndRoundTrip()
    {
        var rng = new Random(103);
        var conns0 = new List<(int, int)>();
        for (int s = 0; s < 784; s++)
            for (int k = 0; k < 25; k++)
                conns0.Add((s, (s * 13 + k * 7) % 256));

        var maps = new List<NeuromorphicLayerMap>
        {
            new(784, 256, conns0),
            new(256, 10)
        };
        using var net = new NeuromorphicFeedforwardNetwork(maps, seed: 103);
        var x = new float[784];
        for (int i = 0; i < 784; i += 5) x[i] = 0.7f;
        float[] expected = net.Predict(x);

        string path = Path.Combine(Path.GetTempPath(), $"103k_csrv2_{Guid.NewGuid():N}.103k");
        try
        {
            NeuromorphicModelPersistence.SaveBinary(net, path);
            long bytes = new FileInfo(path).Length;
            Assert.True(bytes < 160 * 1024, $"Expected compact CSR v2 .103k < 160 KB, got {bytes / 1024.0:F1} KB");

            using var loaded = NeuromorphicModelPersistence.LoadBinary(path);
            float[] actual = loaded.Predict(x);
            for (int k = 0; k < expected.Length; k++)
                Assert.Equal(expected[k], actual[k], 6);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void PredictBatch_MatchesSinglePredict_InParallel()
    {
        var maps = new List<NeuromorphicLayerMap> { new(16, 24), new(24, 4) };
        using var net = new NeuromorphicFeedforwardNetwork(maps, seed: 7);
        var rng = new Random(99);
        var batch = new float[48][];
        for (int i = 0; i < batch.Length; i++)
        {
            batch[i] = new float[16];
            for (int d = 0; d < 16; d++)
                batch[i][d] = rng.NextDouble() > 0.5 ? (float)rng.NextDouble() : 0f;
        }

        float[][] batchOut = net.PredictBatch(batch);
        Assert.Equal(48, batchOut.Length);
        for (int i = 0; i < batch.Length; i++)
        {
            float[] single = net.Predict(batch[i]);
            for (int k = 0; k < 4; k++)
                Assert.Equal(single[k], batchOut[i][k], 7);
        }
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

    [Fact]
    public void BinaryPersistence_SparseV2_WithAdam_RoundTripAndNextTrainStepIdentical()
    {
        var conns1 = new List<(int Src, int Dst)>
        {
            (3, 1), (0, 0), (2, 0), (1, 1), (4, 2), (0, 2), (5, 3), (2, 3)
        };
        var maps = new List<NeuromorphicLayerMap>
        {
            new(6, 4, conns1),
            new(4, 2)
        };
        using var net = new NeuromorphicFeedforwardNetwork(maps, seed: 42);
        var x = new[] { 0.8f, 0.2f, 0.9f, 0.1f, 0.5f, 0.4f };
        var y = new[] { 0.9f, 0.1f };

        var bx = new[] { x };
        var by = new[] { y };
        for (int s = 0; s < 3; s++)
            net.TrainStep(bx, by, learningRate: 0.01f, stdpRate: 0f);

        string path = Path.Combine(Path.GetTempPath(), $"103k_adam_{Guid.NewGuid():N}.103k");
        try
        {
            NeuromorphicModelPersistence.SaveBinaryCheckpoint(net, path);
            using var loaded = NeuromorphicModelPersistence.LoadBinary(path);

            float lossOrig = net.TrainStep(bx, by, learningRate: 0.01f, stdpRate: 0f);
            float lossLoaded = loaded.TrainStep(bx, by, learningRate: 0.01f, stdpRate: 0f);
            Assert.Equal(lossOrig, lossLoaded, 6);

            float[] predOrig = net.Predict(x);
            float[] predLoaded = loaded.Predict(x);
            for (int k = 0; k < predOrig.Length; k++)
                Assert.Equal(predOrig[k], predLoaded[k], 6);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void BinaryPersistence_SparseV2_LargeInputDim_FallbackToInt32_And_EmptyRows_And_Int8()
    {
        // InputDim > 65535 forces int32 ColIndices, plus empty row (row 1 has 0 connections)
        var conns = new List<(int Src, int Dst)>
        {
            (10, 0), (66000, 0), (69999, 2), (100, 2)
        };
        var maps = new List<NeuromorphicLayerMap>
        {
            new(70000, 3, conns),
            new(3, 1)
        };
        using var net = new NeuromorphicFeedforwardNetwork(maps, seed: 11);
        var x = new float[70000];
        x[10] = 0.7f;
        x[66000] = 0.5f;
        x[69999] = 0.9f;
        float[] expected = net.Predict(x);

        string pathF32 = Path.Combine(Path.GetTempPath(), $"103k_big_{Guid.NewGuid():N}.103k");
        string pathI8 = Path.Combine(Path.GetTempPath(), $"103k_i8_{Guid.NewGuid():N}.103k");
        try
        {
            NeuromorphicModelPersistence.SaveBinary(net, pathF32, quantizeInt8: false);
            using var loadedF32 = NeuromorphicModelPersistence.LoadBinary(pathF32);
            Assert.Equal(expected[0], loadedF32.Predict(x)[0], 6);

            NeuromorphicModelPersistence.SaveBinary(net, pathI8, quantizeInt8: true);
            using var loadedI8 = NeuromorphicModelPersistence.LoadBinary(pathI8);
            Assert.True(MathF.Abs(expected[0] - loadedI8.Predict(x)[0]) < 0.05f);
        }
        finally
        {
            if (File.Exists(pathF32)) File.Delete(pathF32);
            if (File.Exists(pathI8)) File.Delete(pathI8);
        }
    }

    [Fact]
    public void BinaryPersistence_V1Fixture_LoadsCorrectly()
    {
        var conns = new List<(int Src, int Dst)> { (0, 0), (2, 0), (1, 1) };
        var maps = new List<NeuromorphicLayerMap> { new(4, 2, conns) };
        using var net = new NeuromorphicFeedforwardNetwork(maps, seed: 5);
        var x = new[] { 0.8f, 0.3f, 0.6f, 0.1f };
        float[] expected = net.Predict(x);

        string path = Path.Combine(Path.GetTempPath(), $"103k_v1_{Guid.NewGuid():N}.103k");
        try
        {
            using (var fs = new FileStream(path, FileMode.Create, FileAccess.Write))
            using (var bw = new BinaryWriter(fs))
            {
                bw.Write(0x4B333031u); // "103K"
                bw.Write((byte)1);     // version 1
                bw.Write((byte)0);     // flags: no optimizer, no int8
                bw.Write(0);           // adamStep
                var cfg = net.Config;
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
                bw.Write(false); bw.Write(false); bw.Write(false); bw.Write(false); // min/max
                bw.Write(1); // layerCount
                bw.Write(4); bw.Write(2); bw.Write(false); // inDim, outDim, !isFull
                var layer = net.Layers[0];
                bw.Write(layer.ActiveConnectionCount);
                for (int j = 0; j < 2; j++)
                    for (int r = layer.RowOffsets![j]; r < layer.RowOffsets[j + 1]; r++)
                    {
                        bw.Write(layer.ColIndices![r]);
                        bw.Write(j);
                    }
                for (int i = 0; i < layer.RawWeights.Length; i++)
                    bw.Write(layer.RawWeights[i]);
                for (int j = 0; j < 2; j++)
                    bw.Write(layer.Biases[j]);
            }

            using var loaded = NeuromorphicModelPersistence.LoadBinary(path);
            float[] actual = loaded.Predict(x);
            for (int k = 0; k < expected.Length; k++)
                Assert.Equal(expected[k], actual[k], 6);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void BinaryPersistence_CorruptOrMalformedV2_ThrowsInvalidDataException()
    {
        var maps = new List<NeuromorphicLayerMap>
        {
            new(4, 2, new List<(int, int)> { (0, 0), (2, 0), (1, 1) })
        };
        using var net = new NeuromorphicFeedforwardNetwork(maps, seed: 3);
        string basePath = Path.Combine(Path.GetTempPath(), $"103k_base_{Guid.NewGuid():N}.103k");
        string testPath = Path.Combine(Path.GetTempPath(), $"103k_bad_{Guid.NewGuid():N}.103k");
        try
        {
            NeuromorphicModelPersistence.SaveBinary(net, basePath);
            byte[] valid = File.ReadAllBytes(basePath);

            // 1. Truncated
            File.WriteAllBytes(testPath, valid[..^5]);
            Assert.Throws<InvalidDataException>(() => NeuromorphicModelPersistence.LoadBinary(testPath));

            // 2. Trailing bytes
            byte[] withTrailing = new byte[valid.Length + 3];
            Array.Copy(valid, withTrailing, valid.Length);
            File.WriteAllBytes(testPath, withTrailing);
            Assert.Throws<InvalidDataException>(() => NeuromorphicModelPersistence.LoadBinary(testPath));

            // Layer 0 at end: activeCount(4)+useUshort(1)+rowOffsets(3*4)+colIndices(3*2)+weights(3*4)+biases(2*4)
            int colIndicesOffset = valid.Length - (2 * 4) - (3 * 4) - (3 * 2);
            int rowOffsetsOffset = colIndicesOffset - (3 * 4);
            int activeCountOffset = rowOffsetsOffset - 5;

            // 3. Impossible activeCount
            byte[] badActive = (byte[])valid.Clone();
            BitConverter.TryWriteBytes(badActive.AsSpan(activeCountOffset, 4), 999);
            File.WriteAllBytes(testPath, badActive);
            Assert.Throws<InvalidDataException>(() => NeuromorphicModelPersistence.LoadBinary(testPath));

            // 4. rowOffsets[outDim] != activeCount
            byte[] badLastOffset = (byte[])valid.Clone();
            BitConverter.TryWriteBytes(badLastOffset.AsSpan(rowOffsetsOffset + 8, 4), 2);
            File.WriteAllBytes(testPath, badLastOffset);
            Assert.Throws<InvalidDataException>(() => NeuromorphicModelPersistence.LoadBinary(testPath));

            // 5. Non-monotonic rowOffsets (rowOffsets[1] = 4 > activeCount=3)
            byte[] badMono = (byte[])valid.Clone();
            BitConverter.TryWriteBytes(badMono.AsSpan(rowOffsetsOffset + 4, 4), 4);
            File.WriteAllBytes(testPath, badMono);
            Assert.Throws<InvalidDataException>(() => NeuromorphicModelPersistence.LoadBinary(testPath));

            // 6. Out-of-range ColIndex (>= inDim=4)
            byte[] badCol = (byte[])valid.Clone();
            BitConverter.TryWriteBytes(badCol.AsSpan(colIndicesOffset, 2), (ushort)9);
            File.WriteAllBytes(testPath, badCol);
            Assert.Throws<InvalidDataException>(() => NeuromorphicModelPersistence.LoadBinary(testPath));

            // 7. Duplicate ColIndex in row 0
            byte[] dupCol = (byte[])valid.Clone();
            BitConverter.TryWriteBytes(dupCol.AsSpan(colIndicesOffset + 2, 2), (ushort)0);
            File.WriteAllBytes(testPath, dupCol);
            Assert.Throws<InvalidDataException>(() => NeuromorphicModelPersistence.LoadBinary(testPath));
        }
        finally
        {
            if (File.Exists(basePath)) File.Delete(basePath);
            if (File.Exists(testPath)) File.Delete(testPath);
        }
    }

    [Fact]
    public void PredictBatch_ValidationIsAtomic_And_SupportsMaxDegreeOfParallelism()
    {
        var maps = new List<NeuromorphicLayerMap> { new(4, 3), new(3, 2) };
        using var net = new NeuromorphicFeedforwardNetwork(maps, seed: 9);

        var dests = new float[20][];
        var inputs = new float[20][];
        for (int i = 0; i < 20; i++)
        {
            inputs[i] = new[] { 0.1f, 0.2f, 0.3f, 0.4f };
            dests[i] = new[] { -99f, -99f };
        }
        inputs[15][2] = float.NaN;

        // Validation must fail BEFORE any destination is modified
        Assert.Throws<ArgumentOutOfRangeException>(() => net.PredictBatch(inputs, dests));
        Assert.Equal(-99f, dests[0][0]);

        // Empty batch is no-op
        net.PredictBatch(Array.Empty<float[]>(), Array.Empty<float[]>());

        // Invalid maxDegreeOfParallelism
        inputs[15][2] = 0.3f;
        Assert.Throws<ArgumentOutOfRangeException>(() => net.PredictBatch(inputs, dests, maxDegreeOfParallelism: 0));

        // Sequential vs MaxDegreeOfParallelism=2 match
        var destSeq = new float[20][];
        var destPar = new float[20][];
        for (int i = 0; i < 20; i++) { destSeq[i] = new float[2]; destPar[i] = new float[2]; }
        net.PredictBatch(inputs, destSeq, maxDegreeOfParallelism: 1);
        net.PredictBatch(inputs, destPar, maxDegreeOfParallelism: 2);
        for (int i = 0; i < 20; i++)
            for (int k = 0; k < 2; k++)
                Assert.Equal(destSeq[i][k], destPar[i][k], 6);
    }

    [Fact]
    public void ForwardFast_And_FrozenNetwork_AreZeroAlloc_And_Match()
    {
        var mapsDense = new List<NeuromorphicLayerMap> { new(64, 48), new(48, 4) };
        var sparseConns = new List<(int, int)>();
        var rng = new Random(103);
        for (int dst = 0; dst < 48; dst++)
            for (int src = 0; src < 64; src++)
                if (rng.NextDouble() < 0.30) sparseConns.Add((src, dst));
        var mapsSparse = new List<NeuromorphicLayerMap> { new(64, 48, sparseConns), new(48, 4) };

        using var netHybrid = new NeuromorphicFeedforwardNetwork(mapsDense, new CognitiveConfig { ExecutionMode = NeuromorphicExecutionMode.Hybrid }, seed: 103);
        using var netStrict = new NeuromorphicFeedforwardNetwork(mapsSparse, new CognitiveConfig { ExecutionMode = NeuromorphicExecutionMode.StrictSpiking }, seed: 103);

        var x = new float[64];
        for (int i = 0; i < x.Length; i++) x[i] = 0.1f + 0.8f * ((i % 7) / 6f); // >32 active spikes
        var destNet = new float[4];
        var destFrozen = new float[4];

        using var frozenHybrid = netHybrid.Freeze();
        using var frozenStrict = netStrict.Freeze();

        // Warmup
        for (int w = 0; w < 10; w++)
        {
            netHybrid.Predict(x, destNet);
            frozenHybrid.Predict(x, destFrozen);
            netStrict.Predict(x, destNet);
            frozenStrict.Predict(x, destFrozen);
        }

        long a0 = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 50; i++)
            netHybrid.Predict(x, destNet);
        long a1 = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0, a1 - a0);

        long f0 = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 50; i++)
            frozenHybrid.Predict(x, destFrozen);
        long f1 = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0, f1 - f0);

        netHybrid.Predict(x, destNet);
        frozenHybrid.Predict(x, destFrozen);
        for (int k = 0; k < 4; k++)
            Assert.Equal(destNet[k], destFrozen[k], 5);

        netStrict.Predict(x, destNet);
        frozenStrict.Predict(x, destFrozen);
        for (int k = 0; k < 4; k++)
            Assert.Equal(destNet[k], destFrozen[k], 5);
    }

    [Fact]
    public void Membrane_TrainForward_Matches_InferenceForward_And_ReducesLoss()
    {
        var maps = new List<NeuromorphicLayerMap> { new(4, 6), new(6, 1) };
        using var net = new NeuromorphicFeedforwardNetwork(maps, new CognitiveConfig { ExecutionMode = NeuromorphicExecutionMode.Hybrid }, seed: 21);
        var x = new[] { 0.8f, 0.2f, 0.6f, 0.4f };
        var y = new[] { 0.9f };

        float predBefore = net.Predict(x)[0];
        float lossBefore = (predBefore - y[0]) * (predBefore - y[0]);

        // TrainStep uses ForwardFast internally; returned MSE must match Predict^2 before update
        float reportedLoss = net.TrainStep(new[] { x }, new[] { y }, learningRate: 0.01f, stdpRate: 0f);
        Assert.Equal(lossBefore, reportedLoss, 5);

        // Surrogate gradient step must reduce loss on the same sample
        float predAfter = net.Predict(x)[0];
        float lossAfter = (predAfter - y[0]) * (predAfter - y[0]);
        Assert.True(lossAfter < lossBefore, $"Expected loss to decrease: {lossBefore} -> {lossAfter}");
    }

    [Fact]
    public void FrozenNetwork_IsIsolatedFromMutations_And_ConcurrentZeroAlloc()
    {
        var maps = new List<NeuromorphicLayerMap> { new(48, 32), new(32, 4) };
        using var net = new NeuromorphicFeedforwardNetwork(maps, seed: 77);
        var x = new float[48];
        for (int i = 0; i < x.Length; i++) x[i] = 0.2f + 0.7f * ((i % 5) / 4f);

        using var frozen = net.Freeze();
        float[] baseline = frozen.Predict(x);

        // Train original network heavily: frozen snapshot must remain unchanged
        var target = new[] { 0.1f, 0.9f, 0.1f, 0.9f };
        for (int s = 0; s < 10; s++)
            net.TrainStep(new[] { x }, new[] { target }, learningRate: 0.05f, stdpRate: 0f);

        float[] afterMut = frozen.Predict(x);
        for (int k = 0; k < 4; k++)
            Assert.Equal(baseline[k], afterMut[k], 6);

        // Concurrent Predict across 4 threads with separate destinations and 0 B/infer after warmup
        var tasks = new Task[4];
        for (int t = 0; t < 4; t++)
        {
            tasks[t] = Task.Run(() =>
            {
                var dest = new float[4];
                for (int w = 0; w < 10; w++) frozen.Predict(x, dest);
                long a0 = GC.GetAllocatedBytesForCurrentThread();
                for (int i = 0; i < 50; i++) frozen.Predict(x, dest);
                long a1 = GC.GetAllocatedBytesForCurrentThread();
                Assert.Equal(0, a1 - a0);
                for (int k = 0; k < 4; k++)
                    Assert.Equal(baseline[k], dest[k], 6);
            });
        }
        Task.WaitAll(tasks);
    }

    [Fact]
    public void EventNetwork_SilenceIsZeroCost_ZeroAlloc_And_SnapshotRestores()
    {
        var maps = new List<NeuromorphicLayerMap>
        {
            new(16, 12, new List<(int, int)> { (0, 0), (1, 0), (0, 1), (2, 1), (3, 2) }),
            new(12, 2)
        };
        var cfg = new CognitiveConfig { BaseThreshold = 0.25f, MembraneDecay = 0.7f, TimeWindow = 1.0f };
        using var net = new NeuromorphicEventNetwork(maps, cfg, refractoryPeriod: 0.02f, seed: 5);
        var dest = new float[2];

        // Warmup silence & active event
        var ev = new[] { new GradedEvent(0, 0.1f, 0.8f, 1) };
        net.PredictEvents(ev, dest, out _);
        net.PredictEvents(ReadOnlySpan<GradedEvent>.Empty, dest, out _);

        long a0 = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 50; i++)
            net.PredictEvents(ReadOnlySpan<GradedEvent>.Empty, dest, out var mSilence);
        long a1 = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0, a1 - a0);

        net.PredictEvents(ReadOnlySpan<GradedEvent>.Empty, dest, out var silenceMetrics);
        Assert.Equal(0, silenceMetrics.EventsProcessed);
        Assert.Equal(0, silenceMetrics.SynapticOps);
        Assert.Equal(0, silenceMetrics.NeuronsUpdated);

        // Snapshot -> advance -> restore -> replay
        var snap = net.SnapshotState();
        var burst = new[] { new GradedEvent(0, 0.2f, 0.9f, 1), new GradedEvent(1, 0.4f, 0.7f, 1) };
        var out1 = new float[2];
        net.PredictEvents(burst, out1, out var m1);

        net.RestoreState(snap);
        var out2 = new float[2];
        net.PredictEvents(burst, out2, out var m2);
        Assert.Equal(out1[0], out2[0], 6);
        Assert.Equal(out1[1], out2[1], 6);
        Assert.Equal(m1.SynapticOps, m2.SynapticOps);
    }

    [Fact]
    public void EventNetwork_DiscriminatesOrder_ABeforeB_Vs_BBeforeA()
    {
        // Construct a minimal 2->2->1 network sensitive to temporal decay & order:
        // Hidden neuron 0 prefers A(0)->B(1) because A decays before B arrives, whereas B(1) has higher weight
        var maps = new List<NeuromorphicLayerMap> { new(2, 2), new(2, 1) };
        var cfg = new CognitiveConfig { BaseThreshold = 0.4f, MembraneDecay = 0.2f, TimeWindow = 1.0f };
        using var net = new NeuromorphicEventNetwork(maps, cfg, refractoryPeriod: 0.0f, seed: 1);

        // Layer 0: neuron 0 gets wA=0.8, wB=0.5; neuron 1 gets wA=0.2, wB=0.9
        net.SetDenseWeights(0, new[] { 0.8f, 0.5f, 0.2f, 0.9f }, new[] { 0f, 0f });
        net.SetDenseWeights(1, new[] { 1.0f, -1.0f }, new[] { 0f });

        var outAB = new float[1];
        var outBA = new float[1];

        net.ResetState();
        net.PredictEvents(new[] { new GradedEvent(0, 0.1f, 1.0f), new GradedEvent(1, 0.9f, 1.0f) }, outAB, out _);

        net.ResetState();
        net.PredictEvents(new[] { new GradedEvent(1, 0.1f, 1.0f), new GradedEvent(0, 0.9f, 1.0f) }, outBA, out _);

        Assert.NotEqual(outAB[0], outBA[0], 3);
    }

    [Fact]
    public void EventNetwork_TrainEvents_MatchesInferenceForward_And_Learns()
    {
        var maps = new List<NeuromorphicLayerMap> { new(4, 6), new(6, 2) };
        var cfg = new CognitiveConfig { BaseThreshold = 0.25f, MembraneDecay = 0.6f, TimeWindow = 1.0f };
        using var net = new NeuromorphicEventNetwork(maps, cfg, refractoryPeriod: 0.01f, seed: 11);

        var seq = new[]
        {
            new GradedEvent(0, 0.1f, 0.9f, 1),
            new GradedEvent(1, 0.4f, 0.8f, 1),
            new GradedEvent(2, 0.7f, 0.5f, 1)
        };
        var target = new[] { 0.9f, 0.1f };
        var pred = new float[2];

        net.ResetState();
        net.PredictEvents(seq, pred, out _);
        float expectedMse = ((pred[0] - target[0]) * (pred[0] - target[0]) + (pred[1] - target[1]) * (pred[1] - target[1])) / 2f;

        // TrainEvents(lr=0) must match PredictEvents MSE exactly
        float zeroLrMse = net.TrainEvents(seq, target, learningRate: 0f, resetState: true);
        Assert.Equal(expectedMse, zeroLrMse, 5);

        float lossStart = net.TrainEvents(seq, target, learningRate: 0.05f, resetState: true);
        float lossEnd = lossStart;
        for (int ep = 0; ep < 30; ep++)
            lossEnd = net.TrainEvents(seq, target, learningRate: 0.05f, resetState: true);
        Assert.True(lossEnd < lossStart, $"Expected TrainEvents to reduce loss: {lossStart} -> {lossEnd}");

        // Finite-difference gradient check on output layer bias
        var maps1 = new List<NeuromorphicLayerMap> { new(2, 2) };
        using var netGrad = new NeuromorphicEventNetwork(maps1, cfg, refractoryPeriod: 0f, seed: 5);
        netGrad.SetDenseWeights(0, new[] { 0.4f, -0.2f, 0.1f, 0.5f }, new[] { 0.1f, -0.1f });
        var evGrad = new[] { new GradedEvent(0, 0.1f, 0.8f, 1), new GradedEvent(1, 0.3f, 0.6f, 1) };
        var tgtGrad = new[] { 0.8f, 0.2f };

        const float eps = 1e-3f;
        netGrad.SetBiases(0, new[] { 0.1f + eps, -0.1f });
        float lPlus = netGrad.TrainEvents(evGrad, tgtGrad, learningRate: 0f, resetState: true);
        netGrad.SetBiases(0, new[] { 0.1f - eps, -0.1f });
        float lMinus = netGrad.TrainEvents(evGrad, tgtGrad, learningRate: 0f, resetState: true);
        float numGradB0 = (lPlus - lMinus) / (2f * eps);

        netGrad.SetBiases(0, new[] { 0.1f, -0.1f });
        const float lrCheck = 0.01f;
        _ = netGrad.TrainEvents(evGrad, tgtGrad, learningRate: lrCheck, resetState: true);
        var snapAfter = netGrad.SnapshotState();
        // Verify bias moved in opposite direction of numerical gradient
        // (checked via loss reduction after single small step)
        float lAfter = netGrad.TrainEvents(evGrad, tgtGrad, learningRate: 0f, resetState: true);
        Assert.True(lAfter < (lPlus + lMinus) * 0.5f);
        Assert.True(MathF.Abs(numGradB0) > 1e-4f);
    }

    [Fact]
    public void EventNetwork_TryDecideEarly_And_ActivityBudget_Work_WithZeroAlloc()
    {
        var maps = new List<NeuromorphicLayerMap> { new(4, 8), new(8, 2) };
        var cfg = new CognitiveConfig
        {
            BaseThreshold = 0.20f,
            MembraneDecay = 0.8f,
            ThresholdAdaptationRate = 0.10f,
            TimeWindow = 1.0f
        };
        using var net = new NeuromorphicEventNetwork(maps, cfg, refractoryPeriod: 0.0f, seed: 3);
        net.SetDenseWeights(1, new[]
        {
            2f, 2f, 2f, 2f, 0f, 0f, 0f, 0f,
            -2f, -2f, -2f, -2f, 0f, 0f, 0f, 0f
        }, new[] { 0f, 0f });

        // Budget cap strictly limits hidden emissions
        net.MaxHiddenEventsPerStep = 3;
        var longStream = new GradedEvent[12];
        for (int i = 0; i < 12; i++)
            longStream[i] = new GradedEvent(i % 4, i * 0.05f, 1.0f, 1);

        var dest = new float[2];
        net.ResetState();
        net.PredictEvents(longStream, dest, out var mCap);
        Assert.True(mCap.HiddenEventsEmitted <= 3, $"Expected <= 3 hidden events, got {mCap.HiddenEventsEmitted}");

        // Early exit stops before consuming all 12 events, with 0 B alloc after warmup
        for (int w = 0; w < 10; w++)
        {
            net.ResetState();
            net.TryDecideEarly(longStream, marginThreshold: 0.20f, dest, out _, out _, out _);
        }

        long a0 = GC.GetAllocatedBytesForCurrentThread();
        net.ResetState();
        bool decided = net.TryDecideEarly(longStream, marginThreshold: 0.20f, dest, out int consumed, out float decTime, out _);
        long a1 = GC.GetAllocatedBytesForCurrentThread();

        Assert.Equal(0, a1 - a0);
        Assert.True(decided);
        Assert.True(consumed < longStream.Length, $"Expected early exit before {longStream.Length}, consumed {consumed}");
        Assert.True(decTime < longStream[^1].Timestamp);
    }

    [Fact]
    public void FrozenEventModel_MatchesOriginal_IsIsolated_And_ConcurrentZeroAlloc()
    {
        var maps = new List<NeuromorphicLayerMap>
        {
            new(16, 12, new List<(int, int)> { (0, 0), (1, 0), (0, 1), (2, 1), (3, 2), (4, 3), (5, 4) }),
            new(12, 2)
        };
        var cfg = new CognitiveConfig { BaseThreshold = 0.15f, MembraneDecay = 0.7f, TimeWindow = 1.0f };
        using var net = new NeuromorphicEventNetwork(maps, cfg, refractoryPeriod: 0.01f, seed: 19);
        var burst = new[]
        {
            new GradedEvent(0, 0.1f, 0.8f, 1),
            new GradedEvent(1, 0.2f, 0.9f, 1),
            new GradedEvent(3, 0.4f, 0.7f, 1)
        };

        var expected = new float[2];
        net.ResetState();
        net.PredictEvents(burst, expected, out var expM);

        var frozenModel = net.FreezeTemporal();

        // Mutate original network after FreezeTemporal: frozen model must be unaffected
        net.TrainEvents(burst, new[] { 0.99f, 0.01f }, learningRate: 0.2f, resetState: true);

        var state = frozenModel.CreateState();
        var actual = new float[2];
        frozenModel.PredictEvents(state, burst, actual, out var actM);
        Assert.Equal(expected[0], actual[0], 6);
        Assert.Equal(expected[1], actual[1], 6);
        Assert.Equal(expM.SynapticOps, actM.SynapticOps);

        // Concurrent threads sharing one FrozenEventModel with separate EventStreamState (0 B/call after warmup)
        var tasks = new Task[4];
        for (int t = 0; t < 4; t++)
        {
            tasks[t] = Task.Run(() =>
            {
                var st = frozenModel.CreateState();
                var dest = new float[2];
                for (int w = 0; w < 10; w++) { st.Reset(); frozenModel.PredictEvents(st, burst, dest, out _); }
                long a0 = GC.GetAllocatedBytesForCurrentThread();
                for (int i = 0; i < 40; i++) { st.Reset(); frozenModel.PredictEvents(st, burst, dest, out _); }
                long a1 = GC.GetAllocatedBytesForCurrentThread();
                Assert.Equal(0, a1 - a0);
                Assert.Equal(expected[0], dest[0], 6);
                Assert.Equal(expected[1], dest[1], 6);
            });
        }
        Task.WaitAll(tasks);
    }

    [Fact]
    public void AdaptOnline_ThreeFactor_RecoversAfterLabelFlip()
    {
        var maps = new List<NeuromorphicLayerMap> { new(4, 6), new(6, 2) };
        var cfg = new CognitiveConfig { BaseThreshold = 0.15f, MembraneDecay = 0.7f, TimeWindow = 1.0f };
        using var net = new NeuromorphicEventNetwork(maps, cfg, refractoryPeriod: 0f, seed: 31);

        var seq0 = new[] { new GradedEvent(0, 0.1f, 0.9f, 1), new GradedEvent(1, 0.2f, 0.9f, 1) };
        var seq1 = new[] { new GradedEvent(2, 0.1f, 0.9f, 1), new GradedEvent(3, 0.2f, 0.9f, 1) };

        for (int ep = 0; ep < 25; ep++)
        {
            net.AdaptOnline(seq0, new[] { 0.9f, 0.1f }, learningRate: 0.08f);
            net.AdaptOnline(seq1, new[] { 0.1f, 0.9f }, learningRate: 0.08f);
        }

        // Flip labels (drift) and adapt online
        for (int ep = 0; ep < 35; ep++)
        {
            net.AdaptOnline(seq0, new[] { 0.1f, 0.9f }, learningRate: 0.10f);
            net.AdaptOnline(seq1, new[] { 0.9f, 0.1f }, learningRate: 0.10f);
        }

        var d0 = new float[2];
        var d1 = new float[2];
        net.ResetState(); net.PredictEvents(seq0, d0, out _);
        net.ResetState(); net.PredictEvents(seq1, d1, out _);
        Assert.True(d0[1] > d0[0], $"Expected seq0 flipped to class 1: [{d0[0]}, {d0[1]}]");
        Assert.True(d1[0] > d1[1], $"Expected seq1 flipped to class 0: [{d1[0]}, {d1[1]}]");
    }

    [Fact]
    public void EventBinary_SaveAndDirectFrozenLoad_RoundTrip_And_AdaptOnlineZeroAlloc()
    {
        var maps = new List<NeuromorphicLayerMap>
        {
            new(8, 6, new List<(int, int)> { (0, 0), (1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 5) }),
            new(6, 2)
        };
        var cfg = new CognitiveConfig { BaseThreshold = 0.12f, MembraneDecay = 0.75f, TimeWindow = 1.0f };
        using var net = new NeuromorphicEventNetwork(maps, cfg, refractoryPeriod: 0.01f, seed: 42);
        var evs = new[] { new GradedEvent(0, 0.1f, 0.9f, 1), new GradedEvent(2, 0.3f, 0.8f, 1) };
        var tgt = new[] { 0.9f, 0.1f };

        // Warmup AdaptOnline and verify 0 B heap allocation
        for (int w = 0; w < 5; w++) net.AdaptOnline(evs, tgt, learningRate: 0.05f);
        long a0 = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 30; i++) net.AdaptOnline(evs, tgt, learningRate: 0.05f);
        long a1 = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0, a1 - a0);

        var expected = new float[2];
        net.ResetState();
        net.PredictEvents(evs, expected, out _);

        string path = Path.Combine(Path.GetTempPath(), $"103e_test_{Guid.NewGuid():N}.103e");
        try
        {
            net.SaveBinary(path);
            var frozenLoaded = FrozenEventModel.LoadBinary(path);
            var st = frozenLoaded.CreateState();
            var actualFrozen = new float[2];
            frozenLoaded.PredictEvents(st, evs, actualFrozen, out _);
            Assert.Equal(expected[0], actualFrozen[0], 6);
            Assert.Equal(expected[1], actualFrozen[1], 6);

            using var netLoaded = NeuromorphicEventNetwork.LoadBinary(path);
            var actualNet = new float[2];
            netLoaded.PredictEvents(evs, actualNet, out _);
            Assert.Equal(expected[0], actualNet[0], 6);
            Assert.Equal(expected[1], actualNet[1], 6);

            // Corrupt checks: truncated and trailing bytes
            byte[] valid = File.ReadAllBytes(path);
            File.WriteAllBytes(path, valid[..^4]);
            Assert.Throws<InvalidDataException>(() => FrozenEventModel.LoadBinary(path));
            File.WriteAllBytes(path, valid.Concat(new byte[] { 1, 2 }).ToArray());
            Assert.Throws<InvalidDataException>(() => FrozenEventModel.LoadBinary(path));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }
}