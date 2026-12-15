using System;
using System.Collections.Generic;
using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Running;
using _103KNN.Neuromorphic.Training;
using _103KNN.Neuromorphic.Recurrent;
using _103KNN.Neuromorphic.Convolutional;
using _103KNN.Neuromorphic.Reservoir;
using _103KNN.Neuromorphic.Tasks;

/// <summary>
/// Benchmark suite for 103KNN neuromorphic networks
/// Run with: dotnet run -c Release -p benchmarks/BenchmarkRunner/BenchmarkRunner.csproj
/// </summary>

[MemoryDiagnoser]
[SimpleJob]
public class NeuromorphicBenchmarks
{
    private NeuromorphicFeedforwardNetwork _feedforwardNet = null!;
    private NeuromorphicRecurrentNetwork _recurrentNet = null!;
    private NeuromorphicConv1DNetwork _conv1DNet = null!;
    private NeuromorphicConv2DNetwork _conv2DNet = null!;
    private NeuromorphicReservoirNetwork _reservoirNet = null!;
    
    private float[] _input8 = null!;
    private float[] _input16 = null!;
    private float[][] _sequenceInput = null!;
    
    [GlobalSetup]
    public void Setup()
    {
        // Feedforward: 8-32-16-4
        var ffMaps = new List<NeuromorphicLayerMap>
        {
            new(8, 32), new(32, 16), new(16, 4)
        };
        _feedforwardNet = new NeuromorphicFeedforwardNetwork(ffMaps);
        
        // Recurrent: 8 input, 32 hidden, 4 output
        _recurrentNet = new NeuromorphicRecurrentNetwork(8, 32, 4);
        
        // Conv1D: 1 channel, 100 length
        var conv1DConfigs = new List<Conv1DLayerConfig>
        {
            new(1, 16, 7, 2),
            new(16, 32, 5, 2),
            new(32, 4, 3, 1)
        };
        _conv1DNet = new NeuromorphicConv1DNetwork(1, 100, conv1DConfigs);
        
        // Conv2D: 1 channel, 28x28
        var conv2DConfigs = new List<Conv2DLayerConfig>
        {
            new(1, 16, 3, 3, 1, 1),
            new(16, 32, 3, 3, 2, 2),
            new(32, 10, 1, 1, 1, 1)
        };
        _conv2DNet = new NeuromorphicConv2DNetwork(1, 28, 28, conv2DConfigs);
        
        // Reservoir: 10 inputs, 500 reservoir, 4 outputs
        _reservoirNet = new NeuromorphicReservoirNetwork(10, 500, 4);
        var trainInputs = GenerateRandomData(100, 10);
        var trainTargets = GenerateRandomData(100, 4);
        _reservoirNet.TrainReadout(trainInputs, trainTargets);
        
        // Test data
        _input8 = GenerateRandomVector(8);
        _input16 = GenerateRandomVector(100); // 1 channel x 100
        _sequenceInput = GenerateRandomSequence(10, 8);
    }
    
    [Benchmark(Baseline = true)]
    public void Feedforward_Predict()
    {
        _feedforwardNet.Predict(_input8);
    }
    
    [Benchmark]
    public void Recurrent_Step()
    {
        _recurrentNet.Step(_input8);
    }
    
    [Benchmark]
    public void Recurrent_ProcessSequence()
    {
        _recurrentNet.ProcessSequence(_sequenceInput);
    }
    
    [Benchmark]
    public void Conv1D_Predict()
    {
        _conv1DNet.Predict(_input16);
    }
    
    [Benchmark]
    public void Conv2D_Predict()
    {
        _conv2DNet.Predict(new float[28*28]);
    }
    
    [Benchmark]
    public void Reservoir_Step()
    {
        _reservoirNet.Step(new float[10]);
    }
    
    [Benchmark]
    public void Reservoir_ProcessSequence()
    {
        _reservoirNet.ProcessSequence(_sequenceInput);
    }
    
    [Benchmark]
    public void Task_AnomalyDetector()
    {
        var detector = NeuromorphicTasks.CreateAnomalyDetector(12);
        detector.Step(new float[12]);
    }
    
    [Benchmark]
    public void Task_Forecaster()
    {
        var forecaster = NeuromorphicTasks.CreateForecaster(4, horizon: 2);
        forecaster.Step(new float[4]);
    }
    
    [Benchmark]
    public void Task_EdgeClassifier()
    {
        var classifier = NeuromorphicTasks.CreateEdgeClassifier(12, 4);
        classifier.Step(new float[12]);
    }
    
    private float[] GenerateRandomVector(int size)
    {
        var r = new Random(42);
        var v = new float[size];
        for (int i = 0; i < size; i++) v[i] = (float)r.NextDouble();
        return v;
    }
    
    private float[][] GenerateRandomData(int count, int dim)
    {
        var r = new Random(42);
        var data = new float[count][];
        for (int i = 0; i < count; i++)
        {
            data[i] = new float[dim];
            for (int j = 0; j < dim; j++) data[i][j] = (float)r.NextDouble();
        }
        return data;
    }
    
    private float[][] GenerateRandomSequence(int length, int dim)
    {
        var r = new Random(42);
        var seq = new float[length][];
        for (int i = 0; i < length; i++)
        {
            seq[i] = new float[dim];
            for (int j = 0; j < dim; j++) seq[i][j] = (float)r.NextDouble();
        }
        return seq;
    }
}

// Training benchmarks (longer running)
[MemoryDiagnoser]
[SimpleJob(iterationCount: 3)]
public class TrainingBenchmarks
{
    private float[][] _trainInputs = null!;
    private float[][] _trainTargets = null!;
    
    [GlobalSetup]
    public void Setup()
    {
        _trainInputs = GenerateRandomData(200, 8);
        _trainTargets = GenerateRandomData(200, 4);
    }
    
    [Benchmark(Baseline = true)]
    public void Feedforward_TrainEpoch()
    {
        var maps = new List<NeuromorphicLayerMap>
        {
            new(8, 32), new(32, 16), new(16, 4)
        };
        var net = new NeuromorphicFeedforwardNetwork(maps);
        
        for (int epoch = 0; epoch < 10; epoch++)
        {
            net.TrainStep(_trainInputs, _trainTargets, 0.005f, 0.002f);
        }
    }
    
    [Benchmark]
    public void Recurrent_TrainSequence()
    {
        var net = new NeuromorphicRecurrentNetwork(8, 32, 4);
        net.TrainSequence(_trainInputs, _trainTargets, 0.005f);
    }
    
    [Benchmark]
    public void Reservoir_TrainReadout()
    {
        var net = new NeuromorphicReservoirNetwork(8, 200, 4);
        net.TrainReadout(_trainInputs, _trainTargets);
    }
    
    [Benchmark]
    public void Task_EdgeClassifier_Train()
    {
        var classifier = NeuromorphicTasks.CreateEdgeClassifier(8, 4);
        classifier.TrainReadout(_trainInputs, _trainTargets);
    }
    
    private float[][] GenerateRandomData(int count, int dim)
    {
        var r = new Random(42);
        var data = new float[count][];
        for (int i = 0; i < count; i++)
        {
            data[i] = new float[dim];
            for (int j = 0; j < dim; j++) data[i][j] = (float)r.NextDouble();
        }
        return data;
    }
}

public class Program
{
    public static void Main(string[] args)
    {
        if (args.Length > 0 && args[0].Equals("--pareto", StringComparison.OrdinalIgnoreCase))
        {
            BenchmarkRunnerApp.ParetoSuite.Run();
            return;
        }
        if (args.Length > 0 && args[0].Equals("--temporal", StringComparison.OrdinalIgnoreCase))
        {
            BenchmarkRunnerApp.ParetoSuite.RunTemporal();
            return;
        }
        if (args.Length > 0 && args[0].Equals("--batch-size", StringComparison.OrdinalIgnoreCase))
        {
            BenchmarkRunnerApp.ParetoSuite.RunBatchAndSize();
            return;
        }
        if (args.Length > 0 && args[0].Equals("--events", StringComparison.OrdinalIgnoreCase))
        {
            BenchmarkRunnerApp.EventBenchmarkSuite.Run();
            return;
        }

        Console.WriteLine("=== 103KNN Neuromorphic Benchmarks ===");
        Console.WriteLine();
        
        Console.WriteLine("Running Inference Benchmarks...");
        BenchmarkRunner.Run<NeuromorphicBenchmarks>();
        
        Console.WriteLine();
        Console.WriteLine("Running Training Benchmarks...");
        BenchmarkRunner.Run<TrainingBenchmarks>();
        
        Console.WriteLine();
        Console.WriteLine("Done!");
    }
}