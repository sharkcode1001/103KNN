using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using Microsoft.Win32;
using _103KNN.Studio;
using NowLib;

namespace _103KNN;

public partial class MainWindow : Window
{
    private readonly GlobalNetworkSettings _networkSettings = new();
    private readonly TrainingSettings _trainingSettings = new();
    private readonly ModelTrainerEngine _trainerEngine = new();
    private readonly ObservableCollection<BenchmarkResultItem> _benchmarkResults = new();
    private NeuralApiServer? _httpServer;
    private CancellationTokenSource? _benchCts;
    private bool _isDarkTheme = false;
    private bool _isEnglish = true;
    private DispatcherTimer? _structureDebounce;
    private List<LearningCurvePoint> _learningCurvePoints = new();
    private BenchmarkSessionType _activeSessionType = BenchmarkSessionType.FeedforwardNeural;
    private readonly Dictionary<BenchmarkSessionType, BenchmarkSessionState> _sessions = new()
    {
        [BenchmarkSessionType.FeedforwardNeural] = new(BenchmarkSessionType.FeedforwardNeural),
        [BenchmarkSessionType.TemporalSequential] = new(BenchmarkSessionType.TemporalSequential),
        [BenchmarkSessionType.TabularEnsembles] = new(BenchmarkSessionType.TabularEnsembles)
    };
    private BenchmarkSessionState ActiveSession => _sessions[_activeSessionType];

    public MainWindow()
    {
        InitializeComponent();
        BenchDataGrid.ItemsSource = _benchmarkResults;
        InitStudio();
        ApplyTheme(_isDarkTheme);
        ApplyLanguage(_isEnglish);
    }

    private void InitStudio()
    {
        var layers = _networkSettings.ParseStructure();
        if (layers.Count >= 2)
        {
            DesignerCanvas.UpdateStructure(layers);
        }

        DesignerCanvas.StructureChanged += (_, _) =>
        {
            UpdateTopologyStats();
            if (!_trainerEngine.IsTraining) EnsureMapsInitialized();
        };
        UpdateTopologyStats();

        _trainerEngine.OnLog += msg => Dispatcher.Invoke(() => TrainerLog(msg));
        _trainerEngine.OnProgressUpdated += () => Dispatcher.Invoke(() =>
        {
            UpdateTrainerStatusUI();
            if (_trainerEngine.CurrentEpoch > 0)
            {
                LossChart.AddPoint(_trainerEngine.CurrentEpoch, _trainerEngine.CurrentMSE);
            }
        });
        _trainerEngine.OnTrainingStateChanged += training => Dispatcher.Invoke(() =>
        {
            BtnTrainerStart.IsEnabled = !training;
            BtnTrainerStop.IsEnabled = training;
        });
        _trainerEngine.OnTopologyChanged += maps => Dispatcher.Invoke(() =>
        {
            TrainerCanvas.LoadExistingStructure(maps);
            DesignerCanvas.LoadExistingStructure(maps);
            UpdateTopologyStats();
        });

        _httpServer = new NeuralApiServer(this, 5000);
        bool started = _httpServer.Start();
        TxtServerStatus.Text = started
            ? (_isEnglish ? "API: localhost:5000 (Active)" : "API: localhost:5000 (Activa)")
            : (_isEnglish ? "API: port 5000 busy" : "API: puerto 5000 ocupado");

        TxtActiveModelBadge.Text = FormatArchName(SelectedArchitecture);
        DesignerLog(_isEnglish ? "103KNN Neural Studio initialized." : "103KNN Neural Studio inicializado.");

        LoadStandardDatasetsIntoComboBox();

        // Ablation panel visibility tied to Neuromorphic checkboxes
        ChkBenchNeuro.Checked += (_, _) => UpdateAblationVisibility();
        ChkBenchNeuro.Unchecked += (_, _) => UpdateAblationVisibility();
        ChkBenchNeuroRecurrent.Checked += (_, _) => UpdateAblationVisibility();
        ChkBenchNeuroRecurrent.Unchecked += (_, _) => UpdateAblationVisibility();

        SwitchBenchmarkSession(BenchmarkSessionType.FeedforwardNeural);
    }

    private void UpdateAblationVisibility()
    {
        if (ExpNeuroAblation == null) return;
        bool show = (_activeSessionType == BenchmarkSessionType.FeedforwardNeural && ChkBenchNeuro.IsChecked == true)
                 || (_activeSessionType == BenchmarkSessionType.TabularEnsembles && ChkBenchNeuro.IsChecked == true)
                 || (_activeSessionType == BenchmarkSessionType.TemporalSequential && ChkBenchNeuroRecurrent.IsChecked == true);
        ExpNeuroAblation.Visibility = show ? Visibility.Visible : Visibility.Collapsed;
    }

    private void BenchSession_Changed(object sender, RoutedEventArgs e)
    {
        if (!IsLoaded) return;
        if (sender == RadSessionFeedforward) SwitchBenchmarkSession(BenchmarkSessionType.FeedforwardNeural);
        else if (sender == RadSessionTemporal) SwitchBenchmarkSession(BenchmarkSessionType.TemporalSequential);
        else if (sender == RadSessionTrees) SwitchBenchmarkSession(BenchmarkSessionType.TabularEnsembles);
    }

    private void SwitchBenchmarkSession(BenchmarkSessionType sessionType)
    {
        _activeSessionType = sessionType;
        var allowed = new HashSet<NetworkArchitectureType>(BenchmarkSessionState.GetArchitecturesForSession(sessionType));

        ChkBenchNeuro.Visibility = allowed.Contains(NetworkArchitectureType.Neuromorphic) ? Visibility.Visible : Visibility.Collapsed;
        ChkBenchPureSimdMlp.Visibility = allowed.Contains(NetworkArchitectureType.PureCSharpSimdMlp) ? Visibility.Visible : Visibility.Collapsed;
        ChkBenchNeuroRecurrent.Visibility = allowed.Contains(NetworkArchitectureType.NeuromorphicRecurrent) ? Visibility.Visible : Visibility.Collapsed;
        ChkBenchNeuroReservoir.Visibility = allowed.Contains(NetworkArchitectureType.NeuromorphicReservoir) ? Visibility.Visible : Visibility.Collapsed;
        ChkBenchStdMlp.Visibility = allowed.Contains(NetworkArchitectureType.StandardMlp) ? Visibility.Visible : Visibility.Collapsed;
        ChkBenchResNet.Visibility = allowed.Contains(NetworkArchitectureType.ResNetTabular) ? Visibility.Visible : Visibility.Collapsed;
        ChkBenchNowral.Visibility = allowed.Contains(NetworkArchitectureType.Nowral) ? Visibility.Visible : Visibility.Collapsed;
        ChkBenchNewNow.Visibility = allowed.Contains(NetworkArchitectureType.NewNow) ? Visibility.Visible : Visibility.Collapsed;
        ChkBenchLstm.Visibility = allowed.Contains(NetworkArchitectureType.Lstm) ? Visibility.Visible : Visibility.Collapsed;
        ChkBenchLibQuid.Visibility = allowed.Contains(NetworkArchitectureType.LibQuid) ? Visibility.Visible : Visibility.Collapsed;
        ChkBenchFastTree.Visibility = allowed.Contains(NetworkArchitectureType.FastTree) ? Visibility.Visible : Visibility.Collapsed;
        ChkBenchFastForest.Visibility = allowed.Contains(NetworkArchitectureType.FastForest) ? Visibility.Visible : Visibility.Collapsed;

        UpdateSessionProtocolUI();
        UpdateAblationVisibility();
        LoadStandardDatasetsIntoComboBox();

        // Restore this session's isolated results & charts
        var state = ActiveSession;
        _benchmarkResults.Clear();
        foreach (var item in state.DisplayResults)
            _benchmarkResults.Add(item);
        _lastAggregatedResults = state.AggregatedResults.ToList();
        _learningCurvePoints = state.LearningCurvePoints.ToList();

        BenchDataGrid.Items.Refresh();
        BenchChart.SetResults(_benchmarkResults);
        if (state.IsScalabilityChart)
        {
            LearningCurveChart.SetAxisTitles(
                _isEnglish ? "Dataset Size (samples)" : "Tamaño del Dataset (muestras)",
                _isEnglish ? "Training Time (ms)" : "Tiempo de Entrenamiento (ms)",
                useLogY: false);
        }
        else
        {
            LearningCurveChart.SetAxisTitles(null, null, useLogY: true);
        }
        LearningCurveChart.SetPoints(_learningCurvePoints);
        ParetoChart.SetPoints(state.ParetoPoints);

        if (state.RawInputs != null && state.RawTargets != null)
        {
            _trainerEngine.SetData(state.RawInputs, state.RawTargets, normalize: true);
        }
        UpdateDatasetLabels();
    }

    private void UpdateSessionProtocolUI()
    {
        if (LblSessionProtocolBadge == null || ChkBenchTrainTestSplit == null) return;
        bool en = _isEnglish;
        LblSessionProtocolBadge.Text = _activeSessionType switch
        {
            BenchmarkSessionType.TemporalSequential => en
                ? "Protocol: Chronological 80/20 Split • Preserves Time Order • Shared Seeds"
                : "Protocolo: División Cronológica 80/20 • Preserva Orden Temporal • Mismas Semillas",
            BenchmarkSessionType.TabularEnsembles => en
                ? "Protocol: Random 80/20 Split • SNN vs GBDT/RF • MSE & Latency Focus"
                : "Protocolo: División Aleatoria 80/20 • SNN vs GBDT/RF • Foco MSE y Latencia",
            _ => en
                ? "Protocol: Random 80/20 Split • Unified Mini-Batch • Shared Seeds"
                : "Protocolo: División Aleatoria 80/20 • Mini-Batch Unificado • Mismas Semillas"
        };

        ChkBenchTrainTestSplit.Content = _activeSessionType == BenchmarkSessionType.TemporalSequential
            ? (en ? "80/20 Chronological Split (Temporal Order)" : "División Cronológica 80/20 (Orden Temporal)")
            : (en ? "80/20 Train/Test Split (Generalization)" : "División 80/20 Train/Test (Generalización)");
    }

    private void LoadStandardDatasetsIntoComboBox()
    {
        try
        {
            var categories = BenchmarkSessionState.GetDatasetCategoriesForSession(_activeSessionType);
            var datasets = DatasetLoader.ListStandard(categories).ToList();
            CmbBenchStandardDataset.ItemsSource = datasets;
            CmbBenchStandardDataset.DisplayMemberPath = "DisplayName";
            CmbBenchStandardDataset.SelectedIndex = -1;
        }
        catch (Exception ex)
        {
            BenchmarkLog($"Warning: Could not load standard datasets: {ex.Message}");
        }
    }

    private void CmbBenchStandardDataset_SelectionChanged(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
    {
        if (CmbBenchStandardDataset.SelectedItem is not DatasetInfo info) return;

        // Update topology to match dataset
        var layers = info.SuggestedTopology.Split('-').Select(int.Parse).ToArray();
        _networkSettings.Structure = info.SuggestedTopology;
        DesignerCanvas.UpdateStructure(layers.ToList());

        // Load the dataset into trainer and active session
        try
        {
            var (inputs, targets) = DatasetLoader.LoadData(info, info.InputDim, info.OutputDim);
            _trainerEngine.SetData(inputs, targets, normalize: true);
            ActiveSession.RawInputs = inputs;
            ActiveSession.RawTargets = targets;
            ActiveSession.ActiveDatasetName = info.DisplayName;

            BenchmarkLog($"Loaded standard dataset: {info.DisplayName} ({info.Samples} samples, {info.InputDim}→{info.OutputDim})");
            BenchmarkLog($"Suggested topology: {info.SuggestedTopology}, Target MSE: {info.TargetMse}, Max Epochs: {info.MaxEpochs}");

            // Auto-fill benchmark parameters from dataset metadata
            TxtBenchTargetError.Text = info.TargetMse.ToString("F6", System.Globalization.CultureInfo.InvariantCulture);
            TxtBenchEpochs.Text = info.MaxEpochs.ToString();

            UpdateTrainerStatusUI();
            UpdateDatasetLabels();
        }
        catch (Exception ex)
        {
            BenchmarkLog($"Error loading dataset: {ex.Message}");
        }
    }

    protected override void OnClosed(EventArgs e)
    {
        _benchCts?.Cancel();
        _httpServer?.Stop();
        _trainerEngine.Dispose();
        base.OnClosed(e);
    }

    // --- Cambio de Idioma (EN / ES) ---

    private void BtnLangToggle_Click(object sender, RoutedEventArgs e)
    {
        _isEnglish = !_isEnglish;
        ApplyLanguage(_isEnglish);
    }

    private void ApplyLanguage(bool en)
    {
        BtnLangToggle.Content = en ? "🌐 ES" : "🌐 EN";
        BtnThemeToggle.Content = _isDarkTheme
            ? (en ? "☀️ Light Theme" : "☀️ Tema Claro")
            : (en ? "🌙 Dark Theme" : "🌙 Tema Oscuro");

        TxtHeaderSubtitle.Text = en
            ? "Interactive Topology Design • Multi-Architecture Training • Efficiency Benchmark"
            : "Diseño Interactivo de Topologías • Entrenamiento Multi-Arquitectura • Comparativa de Eficiencia";
        LblHeaderArchPrefix.Text = en ? "Architecture: " : "Arquitectura: ";

        NavDesigner.Content = en ? "Architecture Designer" : "Diseñador de Arquitectura";
        NavTrainer.Content = en ? "Trainer & Evaluation" : "Entrenador y Evaluación";
        NavBenchmark.Content = en ? "Architecture Comparator" : "Comparador de Arquitecturas";

        // Diseñador
        LblTopologyTitle.Text = en ? "Network Topology" : "Topología de Red";
        LblTopologyHint.Text = en
            ? "Click 2 adjacent neurons to toggle connections"
            : "Clic en 2 neuronas adyacentes para editar conexiones";
        LblDesignerLogTitle.Text = en ? "DESIGN LOG" : "REGISTRO DE DISEÑO";
        LblArchTypeTitle.Text = en ? "ARCHITECTURE TYPE" : "TIPO DE ARQUITECTURA";

        CmbArchNowral.Content = en ? "Nowral (Static)" : "Nowral (Estática)";
        CmbArchLibQuid.Content = en ? "LibQuid (Liquid)" : "LibQuid (Líquida)";
        CmbArchNewNow.Content = en ? "NewNow (Dynamic)" : "NewNow (Dinámica)";
        CmbArchNeuro.Content = "103KNN Neuromorphic";
        CmbArchFastTree.Content = en ? "FastTree (GBDT Tabular)" : "FastTree (GBDT Tabular)";
        CmbArchFastForest.Content = "FastForest (Random Forest)";
        CmbArchStdMlp.Content = "Standard MLP (PyTorch)";
        CmbArchResNet.Content = "ResNet-Tabular (Skip)";
        CmbArchLstm.Content = en ? "LSTM (Recurrent)" : "LSTM (Recurrente)";

        BtnShowNetProps.Content = en ? "Network Props" : "Propiedades Red";
        BtnShowTrainProps.Content = en ? "Training Config" : "Config. Entreno";
        LblStructure.Text = en ? "Structure (neurons per layer — auto-applies)" : "Estructura (neuronas por capa — auto-aplica)";
        LblActivation.Text = en ? "Activation Function" : "Función de Activación";
        LblOptimizer.Text = en ? "Optimizer" : "Optimizador";
        LblStdpRate.Text = en ? "STDP Rate (103KNN Neuromorphic)" : "Tasa STDP (103KNN Neuromorphic)";

        BtnFullConnect.Content = en ? "Restore Connections" : "Restaurar Conexiones";
        BtnStartTraining.Content = en ? "Build & Train →" : "Construir y Entrenar →";

        // Entrenador
        LblKpiDataset.Text = "DATASET";
        LblKpiEpoch.Text = en ? "CURRENT EPOCH" : "ÉPOCA ACTUAL";
        LblKpiMse.Text = en ? "MSE LOSS" : "ERROR MSE";
        LblTrainerOpsTitle.Text = SelectedArchitecture == NetworkArchitectureType.Neuromorphic
            ? (en ? "SPIKES / SAMPLE" : "ESPIGAS / MUESTRA")
            : (en ? "OPS / INFERENCE" : "OPS / INFERENCIA");

        LblLossChartTitle.Text = en ? "CONVERGENCE CURVE (REAL-TIME MSE)" : "CURVA DE CONVERGENCIA (MSE EN TIEMPO REAL)";
        LblTrainerLogTitle.Text = en ? "TRAINING CONSOLE" : "CONSOLA DE ENTRENAMIENTO";
        BtnSaveModel.Content = en ? "Save Model" : "Guardar Modelo";
        BtnLoadModel.Content = en ? "Load Model" : "Cargar Modelo";
        LblDatasetGoalTitle.Text = en ? "DATASET & TARGET" : "DATASET Y OBJETIVO";
        BtnLoadCsv.Content = en ? "Load CSV" : "Cargar CSV";
        BtnLoadParquet.Content = en ? "Load Parquet" : "Cargar Parquet";
        LblTargetError.Text = en ? "Target Error (MSE):" : "Error Objetivo (MSE):";
        BtnResetTrainer.Content = en ? "Reset Weights" : "Reiniciar Pesos";
        BtnTrainerStart.Content = en ? "▶ Start" : "▶ Iniciar";
        BtnTrainerStop.Content = en ? "⏹ Stop" : "⏹ Detener";
        LblLiveInferenceTitle.Text = en ? "LIVE INFERENCE" : "INFERENCIA EN VIVO";
        LblInputValuesHint.Text = en ? "Input values (comma-separated)" : "Valores de entrada (separados por coma)";
        BtnPredict.Content = en ? "Run Prediction" : "Ejecutar Predicción";
        if (LblPredictResult.Text.StartsWith("Result:") || LblPredictResult.Text.StartsWith("Resultado:"))
            LblPredictResult.Text = en ? "Result: -" : "Resultado: -";

        // Comparador
        LblBenchChartTitle.Text = en ? "TIME & CONVERGENCE COMPARISON" : "COMPARATIVA DE TIEMPO Y CONVERGENCIA";
        LblBenchTableTitle.Text = en ? "COMPARATIVE METRICS BY ARCHITECTURE" : "MÉTRICAS COMPARATIVAS POR ARQUITECTURA";
        ColBenchArch.Header = en ? "Architecture" : "Arquitectura";
        ColBenchMse.Header = en ? "Train MSE" : "MSE Train";
        ColBenchTestMse.Header = en ? "Test MSE" : "MSE Test";
        ColBenchEpochs.Header = en ? "Epochs" : "Épocas";
        ColBenchTime.Header = en ? "Total Time" : "Tiempo Total";
        ColBenchMsEpoch.Header = en ? "ms / Epoch" : "ms / Época";
        ColBenchInference.Header = en ? "Infer (µs/sample)" : "Inferencia (µs/muestra)";
        ColBenchOps.Header = en ? "Ops / Spikes" : "Ops / Espigas";
        ColBenchResult.Header = en ? "Result" : "Resultado";
        LblBenchSessionTitle.Text = en ? "COMPARATOR SESSION:" : "SESIÓN COMPARADOR:";
        RadSessionFeedforward.Content = en ? "⚡ Feedforward Neural" : "⚡ Feedforward Neuronal";
        RadSessionTemporal.Content = en ? "⏱ Temporal / Sequential" : "⏱ Temporal / Secuencial";
        RadSessionTrees.Content = en ? "🌲 Tabular vs Trees" : "🌲 Tabular vs Árboles";
        UpdateSessionProtocolUI();

        LblBenchConfigTitle.Text = en ? "BENCHMARK SETUP" : "CONFIGURAR COMPARATIVA";
        LblBenchArchsTitle.Text = en ? "ARCHITECTURES TO EVALUATE" : "ARQUITECTURAS A EVALUAR";
        ChkBenchNowral.Content = en ? "Nowral (Static)" : "Nowral (Estática)";
        ChkBenchLibQuid.Content = en ? "LibQuid (Liquid)" : "LibQuid (Líquida)";
        ChkBenchNewNow.Content = en ? "NewNow (Dynamic)" : "NewNow (Dinámica)";
        ChkBenchNeuro.Content = "103KNN Neuromorphic (Feedforward)";
        ChkBenchNeuroRecurrent.Content = "103KNN Neuromorphic (Recurrent)";
        ChkBenchNeuroReservoir.Content = "103KNN Neuromorphic (Reservoir LSM)";
        ChkAblationStrictSpiking.Content = en ? "Strict Spiking Mode (LIF-only)" : "Modo Spiking Estricto (solo LIF)";

        LblBenchDatasetTitle.Text = en ? "COMMON DATASET & TOPOLOGY" : "DATASET Y TOPOLOGÍA COMÚN";
        BtnBenchLoadCsv.Content = en ? "Load CSV" : "Cargar CSV";
        BtnBenchLoadParquet.Content = en ? "Load Parquet" : "Cargar Parquet";
        BtnBenchSynthetic.Content = en ? "Generate Synthetic Dataset (240)" : "Generar Dataset Sintético (240)";
        LblBenchParamsTitle.Text = en ? "TEST PARAMETERS" : "PARÁMETROS DE PRUEBA";
        LblBenchMaxEpochs.Text = en ? "Max Epochs per Model" : "Máximo de Épocas por Modelo";
        LblBenchTargetMse.Text = en ? "Target Error (MSE)" : "Error Objetivo (MSE)";
        BtnRunBenchmark.Content = en ? "▶ Run Benchmark" : "▶ Ejecutar Comparativa";
        BtnCopyBenchmark.Content = en ? "📋 Copy Report" : "📋 Copiar Reporte";

        TxtActiveModelBadge.Text = FormatArchName(SelectedArchitecture);
        UpdateTopologyStats();
        UpdateTrainerStatusUI();

        DesignerCanvas.SetLanguage(en);
        TrainerCanvas.SetLanguage(en);
        LossChart.SetLanguage(en);
        BenchChart.SetLanguage(en);
        LearningCurveChart.SetLanguage(en);
        ParetoChart.SetLanguage(en);
    }

    // --- Cambio de Tema Claro / Oscuro ---

    private void BtnThemeToggle_Click(object sender, RoutedEventArgs e)
    {
        _isDarkTheme = !_isDarkTheme;
        ApplyTheme(_isDarkTheme);
    }

    private void ApplyTheme(bool isDark)
    {
        if (isDark)
        {
            Resources["BgWindow"] = new SolidColorBrush(Color.FromRgb(11, 15, 25));
            Resources["BgCard"] = new SolidColorBrush(Color.FromRgb(19, 25, 43));
            Resources["BgElevated"] = new SolidColorBrush(Color.FromRgb(14, 19, 34));
            Resources["BgControl"] = new SolidColorBrush(Color.FromRgb(30, 41, 59));
            Resources["BgInput"] = new SolidColorBrush(Color.FromRgb(13, 16, 26));
            Resources["BorderSubtle"] = new SolidColorBrush(Color.FromRgb(35, 45, 75));
            Resources["BorderControl"] = new SolidColorBrush(Color.FromRgb(51, 65, 85));
            Resources["TextPrimary"] = new SolidColorBrush(Color.FromRgb(248, 250, 252));
            Resources["TextSecondary"] = new SolidColorBrush(Color.FromRgb(148, 163, 184));
            Resources["TextMuted"] = new SolidColorBrush(Color.FromRgb(100, 116, 139));
            Resources["AccentPrimary"] = new SolidColorBrush(Color.FromRgb(56, 189, 248));
            Resources["AccentSuccess"] = new SolidColorBrush(Color.FromRgb(52, 211, 153));
            BtnThemeToggle.Content = _isEnglish ? "☀️ Light Theme" : "☀️ Tema Claro";
        }
        else
        {
            Resources["BgWindow"] = new SolidColorBrush(Color.FromRgb(241, 245, 249));
            Resources["BgCard"] = new SolidColorBrush(Color.FromRgb(255, 255, 255));
            Resources["BgElevated"] = new SolidColorBrush(Color.FromRgb(248, 250, 252));
            Resources["BgControl"] = new SolidColorBrush(Color.FromRgb(226, 232, 240));
            Resources["BgInput"] = new SolidColorBrush(Color.FromRgb(248, 250, 252));
            Resources["BorderSubtle"] = new SolidColorBrush(Color.FromRgb(203, 213, 225));
            Resources["BorderControl"] = new SolidColorBrush(Color.FromRgb(148, 163, 184));
            Resources["TextPrimary"] = new SolidColorBrush(Color.FromRgb(15, 23, 42));
            Resources["TextSecondary"] = new SolidColorBrush(Color.FromRgb(71, 85, 105));
            Resources["TextMuted"] = new SolidColorBrush(Color.FromRgb(100, 116, 139));
            Resources["AccentPrimary"] = new SolidColorBrush(Color.FromRgb(2, 132, 199));
            Resources["AccentSuccess"] = new SolidColorBrush(Color.FromRgb(5, 150, 105));
            BtnThemeToggle.Content = _isEnglish ? "🌙 Dark Theme" : "🌙 Tema Oscuro";
        }

        DesignerCanvas.SetDarkTheme(isDark);
        TrainerCanvas.SetDarkTheme(isDark);
        LossChart.SetDarkTheme(isDark);
        BenchChart.SetDarkTheme(isDark);
        LearningCurveChart.SetDarkTheme(isDark);
        ParetoChart.SetDarkTheme(isDark);
    }

    private NetworkArchitectureType SelectedArchitecture => CmbArchitecture.SelectedIndex switch
    {
        0 => NetworkArchitectureType.Nowral,
        1 => NetworkArchitectureType.LibQuid,
        2 => NetworkArchitectureType.NewNow,
        4 => NetworkArchitectureType.FastTree,
        5 => NetworkArchitectureType.FastForest,
        6 => NetworkArchitectureType.StandardMlp,
        7 => NetworkArchitectureType.ResNetTabular,
        8 => NetworkArchitectureType.Lstm,
        _ => NetworkArchitectureType.Neuromorphic
    };

    private string FormatArchName(NetworkArchitectureType arch) => arch switch
    {
        NetworkArchitectureType.Nowral => _isEnglish ? "Nowral (Static)" : "Nowral (Estática)",
        NetworkArchitectureType.LibQuid => _isEnglish ? "LibQuid (Liquid)" : "LibQuid (Líquida)",
        NetworkArchitectureType.NewNow => _isEnglish ? "NewNow (Dynamic)" : "NewNow (Dinámica)",
        NetworkArchitectureType.FastTree => "FastTree (GBDT)",
        NetworkArchitectureType.FastForest => "FastForest (RF)",
        NetworkArchitectureType.StandardMlp => "Standard MLP (PyTorch)",
        NetworkArchitectureType.PureCSharpSimdMlp => "Pure C# SIMD/CSR MLP",
        NetworkArchitectureType.ResNetTabular => "ResNet-Tabular",
        NetworkArchitectureType.Lstm => "LSTM (Recurrent)",
        NetworkArchitectureType.NeuromorphicRecurrent => "103KNN Neuro (Recurrent)",
        NetworkArchitectureType.NeuromorphicReservoir => "103KNN Neuro (Reservoir)",
        _ => "103KNN Neuromorphic"
    };

    private IActivation CreateSelectedActivation() => CmbActivation.SelectedIndex switch
    {
        0 => new ReLUActivation(),
        1 => new SigmoidActivation(),
        _ => new LeakyReLUActivation()
    };

    private void SyncSettingsFromUI()
    {
        _networkSettings.Structure = TxtStructure.Text.Trim();
        _networkSettings.Activation = CmbActivation.SelectedIndex switch
        {
            0 => ActivationType.ReLU,
            1 => ActivationType.Sigmoid,
            _ => ActivationType.LeakyReLU
        };

        if (double.TryParse(TxtLearningRate.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double lr))
            _trainingSettings.LearningRate = lr;
        if (int.TryParse(TxtBatchSize.Text, out int bs))
            _trainingSettings.BatchSize = Math.Max(1, bs);
        _trainingSettings.Optimizer = CmbOptimizer.SelectedIndex switch
        {
            1 => OptimizerType.SGD,
            2 => OptimizerType.RMSprop,
            _ => OptimizerType.Adam
        };
        if (double.TryParse(TxtStdpRate.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double stdp))
            _trainingSettings.StdpRate = stdp;
    }

    private void UpdateTopologyStats()
    {
        if (TxtTopologyStats == null || DesignerCanvas == null) return;
        int layerCount = DesignerCanvas.Maps.Count > 0 ? DesignerCanvas.Maps.Count + 1 : 0;
        TxtTopologyStats.Text = _isEnglish
            ? $"Layers: {layerCount}  •  Neurons: {DesignerCanvas.TotalNeurons}  •  Connections: {DesignerCanvas.TotalConnections}"
            : $"Capas: {layerCount}  •  Neuronas: {DesignerCanvas.TotalNeurons}  •  Conexiones: {DesignerCanvas.TotalConnections}";
    }

    // --- Navegación ---

    private void NavDesigner_Checked(object sender, RoutedEventArgs e) => SwitchView(ViewDesigner);
    private void NavTrainer_Checked(object sender, RoutedEventArgs e) => SwitchView(ViewTrainer);
    private void NavBenchmark_Checked(object sender, RoutedEventArgs e)
    {
        SwitchView(ViewBenchmark);
        UpdateDatasetLabels();
    }

    private void SwitchView(Grid target)
    {
        if (ViewDesigner == null || ViewTrainer == null || ViewBenchmark == null) return;
        ViewDesigner.Visibility = target == ViewDesigner ? Visibility.Visible : Visibility.Collapsed;
        ViewTrainer.Visibility = target == ViewTrainer ? Visibility.Visible : Visibility.Collapsed;
        ViewBenchmark.Visibility = target == ViewBenchmark ? Visibility.Visible : Visibility.Collapsed;
    }

    // --- Diseñador ---

    private void CmbArchitecture_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (DesignerCanvas == null || TxtActiveModelBadge == null) return;
        string name = FormatArchName(SelectedArchitecture);
        TxtActiveModelBadge.Text = name;
        DesignerLog(_isEnglish ? $"Selected architecture: {name}" : $"Arquitectura seleccionada: {name}");
    }

    private void BtnShowNetProps_Click(object sender, RoutedEventArgs e)
    {
        PnlNetProperties.Visibility = Visibility.Visible;
        PnlTrainProperties.Visibility = Visibility.Collapsed;
        BtnShowNetProps.SetResourceReference(BorderBrushProperty, "AccentPrimary");
        BtnShowNetProps.SetResourceReference(ForegroundProperty, "AccentPrimary");
        BtnShowTrainProps.SetResourceReference(BorderBrushProperty, "BorderControl");
        BtnShowTrainProps.SetResourceReference(ForegroundProperty, "TextPrimary");
    }

    private void BtnShowTrainProps_Click(object sender, RoutedEventArgs e)
    {
        PnlNetProperties.Visibility = Visibility.Collapsed;
        PnlTrainProperties.Visibility = Visibility.Visible;
        BtnShowTrainProps.SetResourceReference(BorderBrushProperty, "AccentPrimary");
        BtnShowTrainProps.SetResourceReference(ForegroundProperty, "AccentPrimary");
        BtnShowNetProps.SetResourceReference(BorderBrushProperty, "BorderControl");
        BtnShowNetProps.SetResourceReference(ForegroundProperty, "TextPrimary");
    }

    private void TxtStructure_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (DesignerCanvas == null) return;
        if (_structureDebounce == null)
        {
            _structureDebounce = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(250) };
            _structureDebounce.Tick += (_, _) =>
            {
                _structureDebounce.Stop();
                SyncSettingsFromUI();
                var layers = _networkSettings.ParseStructure();
                if (layers.Count >= 2)
                {
                    DesignerCanvas.GenerateLayers(layers[0], layers.Skip(1).Take(layers.Count - 2).ToArray(), layers[^1]);
                    UpdateDatasetLabels();
                    DesignerLog(_isEnglish ? $"Structure updated: {string.Join("-", layers)}" : $"Estructura actualizada: {string.Join("-", layers)}");
                }
            };
        }
        _structureDebounce.Stop();
        _structureDebounce.Start();
    }

    private void BtnFullConnect_Click(object sender, RoutedEventArgs e)
    {
        DesignerCanvas.MakeFullConnectivity();
        DesignerLog(_isEnglish ? "All connections restored." : "Todas las conexiones restauradas.");
    }

    public Task BuildNetworkWithAnimation()
    {
        DesignerLog(_isEnglish ? $"Architecture [{FormatArchName(SelectedArchitecture)}] ready." : $"Arquitectura [{FormatArchName(SelectedArchitecture)}] lista.");
        return Task.CompletedTask;
    }

    private void BtnStartTraining_Click(object sender, RoutedEventArgs e) => OpenTrainerView();

    public void OpenTrainerView()
    {
        if (DesignerCanvas.Maps.Count == 0) return;

        SyncSettingsFromUI();
        var arch = SelectedArchitecture;
        var activation = CreateSelectedActivation();

        LossChart.Clear();
        _trainerEngine.Initialize(arch, DesignerCanvas.Maps, activation, _trainingSettings);
        TrainerCanvas.LoadExistingStructure(_trainerEngine.Maps);

        string name = FormatArchName(arch);
        LblTrainerTitle.Text = name.ToUpperInvariant();
        LblTrainerOpsTitle.Text = arch == NetworkArchitectureType.Neuromorphic
            ? (_isEnglish ? "SPIKES / SAMPLE" : "ESPIGAS / MUESTRA")
            : (_isEnglish ? "OPS / INFERENCE" : "OPS / INFERENCIA");
        TxtActiveModelBadge.Text = name;
        NavTrainer.IsChecked = true;
        UpdateTrainerStatusUI();
    }

    // --- Entrenador ---

    private async void BtnTrainerStart_Click(object sender, RoutedEventArgs e)
    {
        LossChart.Clear();
        float targetError = float.TryParse(TxtTargetError.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out float te)
            ? te
            : 0.0001f;
        await _trainerEngine.StartTrainingAsync(targetError);
    }

    private void BtnTrainerStop_Click(object sender, RoutedEventArgs e) => _trainerEngine.Stop();

    private void BtnResetTrainer_Click(object sender, RoutedEventArgs e)
    {
        SyncSettingsFromUI();
        LossChart.Clear();
        _trainerEngine.Initialize(SelectedArchitecture, DesignerCanvas.Maps, CreateSelectedActivation(), _trainingSettings);
        TrainerCanvas.LoadExistingStructure(_trainerEngine.Maps);
        TrainerLog(_isEnglish ? "Weights reset." : "Pesos reiniciados.");
    }

    private void BtnLoadCsv_Click(object sender, RoutedEventArgs e)
    {
        var ofd = new OpenFileDialog { Filter = "CSV Files (*.csv)|*.csv|All files (*.*)|*.*" };
        if (ofd.ShowDialog() != true) return;
        try
        {
            EnsureMapsInitialized();
            _trainerEngine.LoadCsv(ofd.FileName);
            UpdateTrainerStatusUI();
            UpdateDatasetLabels();
        }
        catch (Exception ex)
        {
            MessageBox.Show($"CSV error: {ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void BtnLoadParquet_Click(object sender, RoutedEventArgs e)
    {
        var ofd = new OpenFileDialog { Filter = "Parquet Files (*.parquet)|*.parquet" };
        if (ofd.ShowDialog() != true) return;
        try
        {
            EnsureMapsInitialized();
            _trainerEngine.LoadParquet(ofd.FileName);
            UpdateTrainerStatusUI();
            UpdateDatasetLabels();
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Parquet error: {ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void EnsureMapsInitialized()
    {
        if (DesignerCanvas.Maps.Count == 0) return;

        bool mismatch = _trainerEngine.Maps.Count != DesignerCanvas.Maps.Count;
        if (!mismatch)
        {
            for (int i = 0; i < DesignerCanvas.Maps.Count; i++)
            {
                if (_trainerEngine.Maps[i].SourceSize != DesignerCanvas.Maps[i].SourceSize ||
                    _trainerEngine.Maps[i].TargetSize != DesignerCanvas.Maps[i].TargetSize ||
                    _trainerEngine.Maps[i].Connections.Count != DesignerCanvas.Maps[i].Connections.Count)
                {
                    mismatch = true;
                    break;
                }
            }
        }

        if (mismatch)
        {
            SyncSettingsFromUI();
            _trainerEngine.Initialize(SelectedArchitecture, DesignerCanvas.Maps, CreateSelectedActivation(), _trainingSettings);
        }
    }

    private void BtnSaveModel_Click(object sender, RoutedEventArgs e)
    {
        var sfd = new SaveFileDialog { Filter = "Model JSON (*.json)|*.json", DefaultExt = "json" };
        if (sfd.ShowDialog() != true) return;
        try
        {
            string basePath = sfd.FileName.EndsWith(".json", StringComparison.OrdinalIgnoreCase)
                ? sfd.FileName[..^5]
                : sfd.FileName;
            _trainerEngine.SaveModel(basePath);
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Save error: {ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void BtnLoadModel_Click(object sender, RoutedEventArgs e)
    {
        var ofd = new OpenFileDialog { Filter = "Model JSON (*.json)|*.json" };
        if (ofd.ShowDialog() != true) return;
        try
        {
            _trainerEngine.LoadModel(ofd.FileName);
            LossChart.Clear();
            UpdateTrainerStatusUI();
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Load error: {ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void BtnPredict_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var raw = TxtPredictInput.Text.Split(new[] { ',', ';', '\t' }, StringSplitOptions.RemoveEmptyEntries)
                .Select(s => float.Parse(s.Trim(), CultureInfo.InvariantCulture))
                .ToArray();

            var res = _trainerEngine.Predict(raw);
            string prefix = _isEnglish ? "Result" : "Resultado";
            LblPredictResult.Text = res.Success && res.Prediction != null
                ? $"{prefix}: [{string.Join(", ", res.Prediction.Select(v => v.ToString("F4")))}]"
                : $"Error: {res.Error}";
        }
        catch
        {
            LblPredictResult.Text = _isEnglish
                ? "Error: Invalid format (use comma-separated numbers)."
                : "Error: Formato inválido (usa valores separados por coma).";
        }
    }

    // --- Comparador de Arquitecturas ---

    private void BtnBenchSynthetic_Click(object sender, RoutedEventArgs e)
    {
        if (DesignerCanvas.Maps.Count == 0) return;
        int inDim = DesignerCanvas.Maps[0].SourceSize;
        int outDim = DesignerCanvas.Maps[^1].TargetSize;
        var (inputs, targets) = ModelTrainerEngine.GenerateSyntheticDataset(inDim, outDim, sampleCount: 240);
        _trainerEngine.SetData(inputs, targets);
        ActiveSession.RawInputs = inputs;
        ActiveSession.RawTargets = targets;
        ActiveSession.ActiveDatasetName = "Synthetic (240)";
        UpdateTrainerStatusUI();
        UpdateDatasetLabels();
    }

    private List<NetworkArchitectureType> GetSelectedArchitecturesForActiveSession()
    {
        var allowed = new HashSet<NetworkArchitectureType>(BenchmarkSessionState.GetArchitecturesForSession(_activeSessionType));
        var selected = new List<NetworkArchitectureType>();
        void TryAdd(CheckBox chk, NetworkArchitectureType arch)
        {
            if (allowed.Contains(arch) && chk.IsChecked == true)
                selected.Add(arch);
        }

        TryAdd(ChkBenchNeuro, NetworkArchitectureType.Neuromorphic);
        TryAdd(ChkBenchPureSimdMlp, NetworkArchitectureType.PureCSharpSimdMlp);
        TryAdd(ChkBenchNeuroRecurrent, NetworkArchitectureType.NeuromorphicRecurrent);
        TryAdd(ChkBenchNeuroReservoir, NetworkArchitectureType.NeuromorphicReservoir);
        TryAdd(ChkBenchStdMlp, NetworkArchitectureType.StandardMlp);
        TryAdd(ChkBenchResNet, NetworkArchitectureType.ResNetTabular);
        TryAdd(ChkBenchNowral, NetworkArchitectureType.Nowral);
        TryAdd(ChkBenchNewNow, NetworkArchitectureType.NewNow);
        TryAdd(ChkBenchLstm, NetworkArchitectureType.Lstm);
        TryAdd(ChkBenchLibQuid, NetworkArchitectureType.LibQuid);
        TryAdd(ChkBenchFastTree, NetworkArchitectureType.FastTree);
        TryAdd(ChkBenchFastForest, NetworkArchitectureType.FastForest);
        return selected;
    }

    private async void BtnRunBenchmark_Click(object sender, RoutedEventArgs e)
    {
        await ExecuteBenchmarkCoreAsync();
    }

    private async Task ExecuteBenchmarkCoreAsync()
    {
        if (DesignerCanvas.Maps.Count == 0)
        {
            MessageBox.Show(_isEnglish ? "Define the network structure first." : "Define la estructura de red primero.", "Info", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        if (_trainerEngine.RawInputs == null || _trainerEngine.RawTargets == null)
        {
            BtnBenchSynthetic_Click(this, new RoutedEventArgs());
        }

        var selectedArchs = GetSelectedArchitecturesForActiveSession();

        if (selectedArchs.Count == 0)
        {
            MessageBox.Show(_isEnglish ? "Select at least one architecture in the current session." : "Selecciona al menos una arquitectura en la sesión actual.", "Info", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        SyncSettingsFromUI();
        long maxEpochs = long.TryParse(TxtBenchEpochs.Text, out long ep) ? Math.Max(1, ep) : 40;
        float targetMse = float.TryParse(TxtBenchTargetError.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out float tm) ? tm : 0.0001f;

        var rawInputs = _trainerEngine.RawInputs!;
        var rawTargets = _trainerEngine.RawTargets!;
        var maps = DesignerCanvas.Maps;
        var activation = CreateSelectedActivation();

        // Benchmark configuration from UI
        int numRuns = int.TryParse(TxtBenchNumRuns.Text, out int nr) ? Math.Max(1, nr) : 5;
        int warmupRuns = int.TryParse(TxtBenchWarmupRuns.Text, out int wr) ? Math.Max(0, wr) : 3;
        var seeds = TxtBenchSeeds.Text.Split(',', StringSplitOptions.RemoveEmptyEntries)
            .Select(s => int.TryParse(s.Trim(), out int seed) ? seed : 42)
            .ToArray();
        if (seeds.Length == 0) seeds = new[] { 42, 123, 456, 789, 101112 };

        var benchConfig = new BenchmarkConfig
        {
            SessionType = _activeSessionType,
            NumRuns = numRuns,
            WarmupRuns = warmupRuns,
            Seeds = seeds,
            UseTrainTestSplit = ChkBenchTrainTestSplit.IsChecked == true && rawInputs.Length >= 10,
            ChronologicalSplit = _activeSessionType == BenchmarkSessionType.TemporalSequential,
            TestSplitRatio = 0.2,
            MatchMode = ChkBenchMatchParams.IsChecked == true
                ? CmbBenchMatchMode.SelectedIndex switch
                {
                    1 => ParamsMatchMode.Params,
                    2 => ParamsMatchMode.Flops,
                    _ => ParamsMatchMode.None
                }
                : ParamsMatchMode.None
        };

        _benchCts = new CancellationTokenSource();
        BtnRunBenchmark.IsEnabled = false;
        BtnStopBenchmark.IsEnabled = true;

        _learningCurvePoints.Clear();
        ActiveSession.IsScalabilityChart = false;

        var aggregatedResults = new List<BenchmarkResultAggregated>();

        try
        {
            foreach (var arch in selectedArchs)
            {
                if (_benchCts.Token.IsCancellationRequested) break;

                var archName = FormatArchName(arch);
                var rawRuns = new List<BenchmarkResultItem>();
                var effectiveMaps = ModelTrainerEngine.AdjustMapsForMatchMode(arch, maps, benchConfig.MatchMode);
                bool isNeuroFamily = arch == NetworkArchitectureType.Neuromorphic
                    || arch == NetworkArchitectureType.NeuromorphicRecurrent
                    || arch == NetworkArchitectureType.NeuromorphicReservoir;

                BenchmarkLog($"[{_activeSessionType}] {(_isEnglish ? "Starting" : "Iniciando")} {archName} - {benchConfig.NumRuns} runs...");

                for (int runIdx = 0; runIdx < benchConfig.NumRuns; runIdx++)
                {
                    if (_benchCts.Token.IsCancellationRequested) break;

                    int seed = benchConfig.Seeds[runIdx % benchConfig.Seeds.Length];
                    var runRng = new Random(seed);

                    // Prepare train/eval split for this run (chronological for Temporal, seeded random otherwise)
                    float[][] trainInputs = rawInputs;
                    float[][] trainTargets = rawTargets;
                    float[][] evalInputs = rawInputs;
                    float[][] evalTargets = rawTargets;

                    if (benchConfig.UseTrainTestSplit)
                    {
                        int trainCount = Math.Max(5, (int)(rawInputs.Length * (1.0 - benchConfig.TestSplitRatio)));
                        if (benchConfig.ChronologicalSplit)
                        {
                            trainInputs = rawInputs.Take(trainCount).ToArray();
                            trainTargets = rawTargets.Take(trainCount).ToArray();
                            evalInputs = rawInputs.Skip(trainCount).ToArray();
                            evalTargets = rawTargets.Skip(trainCount).ToArray();
                        }
                        else
                        {
                            int[] perm = Enumerable.Range(0, rawInputs.Length).OrderBy(_ => runRng.Next()).ToArray();
                            trainInputs = perm.Take(trainCount).Select(idx => rawInputs[idx]).ToArray();
                            trainTargets = perm.Take(trainCount).Select(idx => rawTargets[idx]).ToArray();
                            evalInputs = perm.Skip(trainCount).Select(idx => rawInputs[idx]).ToArray();
                            evalTargets = perm.Skip(trainCount).Select(idx => rawTargets[idx]).ToArray();
                        }
                    }

                    using var benchEngine = new ModelTrainerEngine();
                    var ablation = isNeuroFamily
                        ? new NeuroAblationConfig
                        {
                            UseStdp = ChkAblationStdp.IsChecked == true,
                            UseLateralInhibition = ChkAblationLateralInhibition.IsChecked == true,
                            UseStrictSpiking = ChkAblationStrictSpiking.IsChecked == true,
                            UseThresholdAdaptation = ChkAblationThresholdAdapt.IsChecked == true
                        }
                        : null;
                    benchEngine.Initialize(arch, effectiveMaps, activation, _trainingSettings, ablation, seed: seed);
                    benchEngine.SetData(trainInputs, trainTargets, normalize: true);

                    // Subscribe to learning curve events
                    var runLearningCurve = new List<LearningCurvePoint>();
                    benchEngine.OnEpochCompleted += (epoch, mse) =>
                    {
                        runLearningCurve.Add(new LearningCurvePoint
                        {
                            Epoch = epoch,
                            Mse = mse,
                            Architecture = archName,
                            RunIndex = runIdx
                        });
                    };

                    using var cancelReg = _benchCts.Token.Register(() => benchEngine.Stop());

                    var sw = Stopwatch.StartNew();
                    await benchEngine.StartTrainingAsync(targetMse, maxEpochs);
                    sw.Stop();

                    if (_benchCts.Token.IsCancellationRequested) break;

                    // Warmup runs (discard)
                    benchEngine.ResetTemporalState();
                    for (int w = 0; w < benchConfig.WarmupRuns; w++)
                    {
                        for (int i = 0; i < Math.Min(10, evalInputs.Length); i++)
                        {
                            benchEngine.Predict(evalInputs[i]);
                        }
                    }

                    // Measure test MSE (clean temporal state inside EvaluateNormalizedMse)
                    float testMse = benchEngine.EvaluateNormalizedMse(evalInputs, evalTargets);

                    // Measure inference latency
                    double inferNormUs = 0;
                    double inferPureUs = 0;
                    long lifSum = 0, evSum = 0, synSum = 0;
                    int pureCount = 0;

                    var normEval = new float[evalInputs.Length][];
                    for (int i = 0; i < evalInputs.Length; i++)
                        normEval[i] = benchEngine.NormalizeInput(evalInputs[i]);

                    // End-to-end inference (prime windowed models outside timer so every measured sample succeeds)
                    benchEngine.ResetTemporalState();
                    if ((arch == NetworkArchitectureType.LibQuid || arch == NetworkArchitectureType.Lstm) && evalInputs.Length >= 4)
                    {
                        for (int p = 0; p < 4; p++) benchEngine.Predict(evalInputs[p]);
                    }
                    var infSw = Stopwatch.StartNew();
                    int evalCount = 0;
                    for (int i = 0; i < evalInputs.Length; i++)
                    {
                        var pred = benchEngine.Predict(evalInputs[i]);
                        if (pred.Success) evalCount++;
                    }
                    infSw.Stop();
                    inferNormUs = evalCount > 0 ? infSw.Elapsed.TotalMicroseconds / evalCount : 0;

                    // Pure inference (pre-normalized)
                    // NOTE: PredictNormalized routes through ModelTrainerEngine.Predict dispatch + _neuroPredScratch,
                    // whereas Frozen below calls frozenEval.Predict directly. Compare Frozen vs PureCSharpSimdMlp.PredictInto
                    // directly with identical warmup/denominator/percentiles/allocations when benchmarking rivals.
                    benchEngine.ResetTemporalState();
                    if ((arch == NetworkArchitectureType.LibQuid || arch == NetworkArchitectureType.Lstm) && normEval.Length >= 4)
                    {
                        for (int p = 0; p < 4; p++) benchEngine.PredictNormalized(normEval[p]);
                    }
                    int pureReps = Math.Max(1, 400 / Math.Max(1, normEval.Length));
                    long pureT0 = Stopwatch.GetTimestamp();
                    for (int rep = 0; rep < pureReps; rep++)
                    {
                        for (int i = 0; i < normEval.Length; i++)
                        {
                            if (benchEngine.PredictNormalized(normEval[i]))
                            {
                                pureCount++;
                                if (arch == NetworkArchitectureType.Neuromorphic && rep == 0)
                                {
                                    lifSum += benchEngine.LastLifFiredCount;
                                    evSum += benchEngine.LastPropagatedEventCount;
                                    synSum += benchEngine.LastSynapticOpsCount;
                                }
                            }
                        }
                    }
                    long pureT1 = Stopwatch.GetTimestamp();
                    inferPureUs = pureCount > 0 ? ((pureT1 - pureT0) * 1_000_000.0 / Stopwatch.Frequency) / pureCount : 0;

                    if (arch == NetworkArchitectureType.Neuromorphic)
                    {
                        using var frozenEval = benchEngine.CreateFrozenNeuromorphicEvaluator();
                        if (frozenEval != null && normEval.Length > 0)
                        {
                            var fDest = new float[frozenEval.OutputDim];
                            for (int w = 0; w < 200; w++) frozenEval.Predict(normEval[w % normEval.Length], fDest);
                            int frTotal = pureReps * normEval.Length;
                            var frTimes = new double[frTotal];
                            long frAlloc0 = GC.GetAllocatedBytesForCurrentThread();
                            int frIdx = 0;
                            for (int rep = 0; rep < pureReps; rep++)
                                for (int i = 0; i < normEval.Length; i++)
                                {
                                    long t0 = Stopwatch.GetTimestamp();
                                    frozenEval.Predict(normEval[i], fDest);
                                    long t1 = Stopwatch.GetTimestamp();
                                    frTimes[frIdx++] = (t1 - t0) * 1_000_000.0 / Stopwatch.Frequency;
                                }
                            long frAlloc1 = GC.GetAllocatedBytesForCurrentThread();
                            Array.Sort(frTimes);
                            double frSum = 0; foreach (var t in frTimes) frSum += t;
                            double frozenUs = frSum / frTotal;
                            double frP50 = frTimes[frTotal / 2];
                            double frP95 = frTimes[(int)(frTotal * 0.95)];
                            double frAllocB = (double)(frAlloc1 - frAlloc0) / frTotal;
                            BenchmarkLog($"  [103KNN Frozen direct] mean={frozenUs:F2} µs, p50={frP50:F2} µs, p95={frP95:F2} µs, alloc={frAllocB:F1} B (NOT directly comparable to PredictNormalized dispatch: {inferPureUs:F2} µs)");
                        }
                    }
                    int neuroSampleCount = Math.Max(1, normEval.Length);

                    var runItem = new BenchmarkResultItem
                    {
                        Architecture = archName,
                        FinalMse = benchEngine.CurrentMSE,
                        TestMse = float.IsNaN(testMse) ? null : testMse,
                        EpochsRun = benchEngine.CurrentEpoch,
                        TotalMs = sw.Elapsed.TotalMilliseconds,
                        MsPerEpoch = benchEngine.CurrentEpoch > 0 ? sw.Elapsed.TotalMilliseconds / benchEngine.CurrentEpoch : sw.Elapsed.TotalMilliseconds,
                        InferenceUsPerSample = inferNormUs,
                        PureInferenceUsPerSample = inferPureUs,
                        IsNeuromorphic = arch == NetworkArchitectureType.Neuromorphic,
                        LifFiredCount = pureCount > 0 ? lifSum / neuroSampleCount : 0,
                        PropagatedEventCount = pureCount > 0 ? evSum / neuroSampleCount : 0,
                        SynapticOpsCount = pureCount > 0 ? synSum / neuroSampleCount : 0,
                        PeakWorkingSetMB = benchEngine.PeakWorkingSetMB,
                        PeakManagedMB = benchEngine.PeakManagedMemoryMB,
                        ActiveSynapses = benchEngine.GetActiveSynapseCount(),
                        ModelSizeKb = benchEngine.MeasureModelDiskKb(),
                        OpsOrSpikes = benchEngine.LastOpsOrSpikes,
                        Status = benchEngine.CurrentMSE <= targetMse
                            ? (_isEnglish ? "Target reached" : "Objetivo alcanzado")
                            : (_isEnglish ? "Completed" : "Completado")
                    };

                    rawRuns.Add(runItem);

                    // Store learning curve points for this run
                    _learningCurvePoints.AddRange(runLearningCurve);

                    // Update UI with progress
                    _ = Dispatcher.BeginInvoke(() =>
                    {
                        BenchmarkLog($"  {(_isEnglish ? "Run" : "Ejecución")} {runIdx + 1}/{benchConfig.NumRuns} (seed={seed}) - MSE: {benchEngine.CurrentMSE:F6}, TestMSE: {(float.IsNaN(testMse) ? "N/A" : testMse.ToString("F6"))}, Epochs: {benchEngine.CurrentEpoch}, Time: {sw.Elapsed.TotalMilliseconds:F0}ms");
                    });
                }

                if (rawRuns.Count == 0) continue;

                // Aggregate statistics
                var agg = AggregateResults(archName, rawRuns, arch == NetworkArchitectureType.Neuromorphic);
                aggregatedResults.Add(agg);

                _ = Dispatcher.BeginInvoke(() =>
                {
                    BenchmarkLog($"{(_isEnglish ? "Completed" : "Completado")} {archName}: MSE={agg.MeanTrainMseDisplay}, TestMSE={agg.MeanTestMseDisplay}, Time={agg.MeanTotalMsDisplay}");
                });
            }

            // Save & display learning curves for active session
            ActiveSession.LearningCurvePoints.Clear();
            ActiveSession.LearningCurvePoints.AddRange(_learningCurvePoints);
            _ = Dispatcher.BeginInvoke(() =>
            {
                LearningCurveChart.SetAxisTitles(null, null, useLogY: true);
                LearningCurveChart.SetPoints(_learningCurvePoints);
            });

            // Display & persist aggregated results in active session
            DisplayAggregatedResults(aggregatedResults);
        }
        finally
        {
            BtnRunBenchmark.IsEnabled = true;
            BtnStopBenchmark.IsEnabled = false;
        }
    }

    private BenchmarkResultAggregated AggregateResults(string archName, List<BenchmarkResultItem> runs, bool isNeuromorphic)
    {
        double Mean(IEnumerable<double> v) => v.DefaultIfEmpty(0).Average();
        double Std(IEnumerable<double> v)
        {
            var arr = v.ToArray();
            if (arr.Length <= 1) return 0;
            double m = arr.Average();
            return Math.Sqrt(arr.Sum(x => (x - m) * (x - m)) / (arr.Length - 1));
        }

        return new BenchmarkResultAggregated
        {
            Architecture = archName,
            MeanTrainMse = Mean(runs.Select(r => (double)r.FinalMse)),
            StdTrainMse = Std(runs.Select(r => (double)r.FinalMse)),
            MeanTestMse = Mean(runs.Select(r => (double)(r.TestMse ?? r.FinalMse))),
            StdTestMse = Std(runs.Select(r => (double)(r.TestMse ?? r.FinalMse))),
            MeanEpochs = Mean(runs.Select(r => (double)r.EpochsRun)),
            StdEpochs = Std(runs.Select(r => (double)r.EpochsRun)),
            MeanTotalMs = Mean(runs.Select(r => r.TotalMs)),
            StdTotalMs = Std(runs.Select(r => r.TotalMs)),
            MeanInferenceUs = Mean(runs.Select(r => r.InferenceUsPerSample)),
            StdInferenceUs = Std(runs.Select(r => r.InferenceUsPerSample)),
            MeanPureInferenceUs = Mean(runs.Select(r => r.PureInferenceUsPerSample)),
            StdPureInferenceUs = Std(runs.Select(r => r.PureInferenceUsPerSample)),
            OpsOrSpikes = (long)Mean(runs.Select(r => (double)r.OpsOrSpikes)),
            MeanLifFired = (long)Mean(runs.Select(r => (double)r.LifFiredCount)),
            MeanPropagatedEvents = (long)Mean(runs.Select(r => (double)r.PropagatedEventCount)),
            MeanSynapticOps = (long)Mean(runs.Select(r => (double)r.SynapticOpsCount)),
            MeanPeakWorkingSetMB = (long)Mean(runs.Select(r => (double)r.PeakWorkingSetMB)),
            MeanPeakManagedMB = (long)Mean(runs.Select(r => (double)r.PeakManagedMB)),
            MeanActiveSynapses = (long)Mean(runs.Select(r => (double)r.ActiveSynapses)),
            MeanModelSizeKb = Mean(runs.Select(r => r.ModelSizeKb)),
            RawRuns = runs,
            IsNeuromorphic = isNeuromorphic,
            Status = runs.All(r => r.Status == runs[0].Status)
                ? runs[0].Status
                : $"{runs.Count(r => r.FinalMse <= 0.005f)}/{runs.Count} target"
        };
    }

    private void DisplayAggregatedResults(List<BenchmarkResultAggregated> results)
    {
        // Convert to BenchmarkResultItem for existing UI (DataGrid + Chart)
        var displayItems = results.Select(agg => new BenchmarkResultItem
        {
            Architecture = agg.Architecture,
            FinalMse = (float)agg.MeanTrainMse,
            TestMse = (float)agg.MeanTestMse,
            EpochsRun = (long)agg.MeanEpochs,
            TotalMs = agg.MeanTotalMs,
            MsPerEpoch = agg.MeanEpochs > 0 ? agg.MeanTotalMs / agg.MeanEpochs : agg.MeanTotalMs,
            InferenceUsPerSample = agg.MeanInferenceUs,
            PureInferenceUsPerSample = agg.MeanPureInferenceUs,
            IsNeuromorphic = agg.IsNeuromorphic,
            LifFiredCount = agg.MeanLifFired,
            PropagatedEventCount = agg.MeanPropagatedEvents,
            SynapticOpsCount = agg.MeanSynapticOps,
            PeakWorkingSetMB = agg.MeanPeakWorkingSetMB,
            PeakManagedMB = agg.MeanPeakManagedMB,
            ActiveSynapses = agg.MeanActiveSynapses,
            ModelSizeKb = agg.MeanModelSizeKb,
            OpsOrSpikes = agg.OpsOrSpikes,
            Status = agg.Status
        }).ToList();

        _benchmarkResults.Clear();
        foreach (var item in displayItems)
            _benchmarkResults.Add(item);

        BenchDataGrid.Items.Refresh();
        BenchChart.SetResults(_benchmarkResults);

        // Populate Pareto chart
        var paretoPoints = results.Select(agg => new ParetoPoint
        {
            Architecture = agg.Architecture,
            TestMse = agg.MeanTestMse,
            InferenceUs = agg.MeanInferenceUs,
            OpsOrSpikes = agg.OpsOrSpikes,
            IsNeuromorphic = agg.IsNeuromorphic
        }).ToList();
        ParetoChart.SetPoints(paretoPoints);

        // Tag best performers
        if (displayItems.Count > 1)
        {
            var bestMse = displayItems.OrderBy(r => r.TestMse ?? r.FinalMse).First();
            var fastest = displayItems.OrderBy(r => r.TotalMs).First();
            foreach (var r in displayItems)
            {
                var tags = new List<string>();
                if (r == bestMse) tags.Add(_isEnglish ? "Lowest MSE" : "Menor MSE");
                if (r == fastest) tags.Add(_isEnglish ? "Fastest" : "Más rápido");
                if (tags.Count > 0) r.Status = string.Join(" + ", tags);
            }
            BenchDataGrid.Items.Refresh();
        }

        // Store aggregated results in active session for isolation & export
        _lastAggregatedResults = results;
        ActiveSession.DisplayResults.Clear();
        ActiveSession.DisplayResults.AddRange(displayItems);
        ActiveSession.AggregatedResults.Clear();
        ActiveSession.AggregatedResults.AddRange(results);
        ActiveSession.ParetoPoints.Clear();
        ActiveSession.ParetoPoints.AddRange(paretoPoints);
    }

    private List<BenchmarkResultAggregated> _lastAggregatedResults = new();

    private void BtnStopBenchmark_Click(object sender, RoutedEventArgs e) => _benchCts?.Cancel();

    private async void BtnScalabilitySweep_Click(object sender, RoutedEventArgs e)
    {
        if (DesignerCanvas.Maps.Count == 0)
        {
            MessageBox.Show(_isEnglish ? "Define the network structure first." : "Define la estructura de red primero.", "Info", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        if (_trainerEngine.RawInputs == null || _trainerEngine.RawTargets == null)
        {
            BtnBenchSynthetic_Click(this, new RoutedEventArgs());
        }

        var selectedArchs = GetSelectedArchitecturesForActiveSession();

        if (selectedArchs.Count == 0)
        {
            MessageBox.Show(_isEnglish ? "Select at least one architecture in the current session." : "Selecciona al menos una arquitectura en la sesión actual.", "Info", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        SyncSettingsFromUI();
        long maxEpochs = long.TryParse(TxtBenchEpochs.Text, out long ep) ? Math.Max(1, ep) : 40;
        float targetMse = float.TryParse(TxtBenchTargetError.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out float tm) ? tm : 0.0001f;

        var rawInputs = _trainerEngine.RawInputs!;
        var rawTargets = _trainerEngine.RawTargets!;
        var maps = DesignerCanvas.Maps;
        var activation = CreateSelectedActivation();

        // Scalability sweep: test with increasing dataset sizes
        var datasetSizes = new[] { 100, 200, 500, 1000, 2000, 5000 };
        var sweepResults = new Dictionary<string, List<(int Size, double TimeMs, double Mse)>>();

        _benchCts = new CancellationTokenSource();
        BtnRunBenchmark.IsEnabled = false;
        BtnScalabilitySweep.IsEnabled = false;
        BtnStopBenchmark.IsEnabled = true;

        try
        {
            foreach (var arch in selectedArchs)
            {
                if (_benchCts.Token.IsCancellationRequested) break;

                var archName = FormatArchName(arch);
                var archResults = new List<(int Size, double TimeMs, double Mse)>();
                sweepResults[archName] = archResults;

                BenchmarkLog($"{(_isEnglish ? "Scalability Sweep" : "Barrido Escalabilidad")} {archName}...");

                foreach (var size in datasetSizes)
                {
                    if (_benchCts.Token.IsCancellationRequested) break;
                    if (size > rawInputs.Length) continue;

                    // Subsample dataset (chronological prefix for Temporal, seeded random otherwise)
                    float[][] subInputs;
                    float[][] subTargets;
                    if (_activeSessionType == BenchmarkSessionType.TemporalSequential)
                    {
                        subInputs = rawInputs.Take(size).ToArray();
                        subTargets = rawTargets.Take(size).ToArray();
                    }
                    else
                    {
                        var rng = new Random(42);
                        var indices = Enumerable.Range(0, rawInputs.Length).OrderBy(_ => rng.Next()).Take(size).ToArray();
                        subInputs = indices.Select(i => rawInputs[i]).ToArray();
                        subTargets = indices.Select(i => rawTargets[i]).ToArray();
                    }

                    using var benchEngine = new ModelTrainerEngine();
                    benchEngine.Initialize(arch, maps, activation, _trainingSettings, seed: 42);
                    benchEngine.SetData(subInputs, subTargets, normalize: true);

                    using var cancelReg = _benchCts.Token.Register(() => benchEngine.Stop());

                    var sw = Stopwatch.StartNew();
                    await benchEngine.StartTrainingAsync(targetMse, maxEpochs);
                    sw.Stop();

                    if (_benchCts.Token.IsCancellationRequested) break;

                    archResults.Add((size, sw.Elapsed.TotalMilliseconds, benchEngine.CurrentMSE));

                    _ = Dispatcher.BeginInvoke(() =>
                    {
                        BenchmarkLog($"  {archName} @ {size} samples: {sw.Elapsed.TotalMilliseconds:F0}ms, MSE={benchEngine.CurrentMSE:F6}");
                    });
                }
            }

            // Plot scalability results on LearningCurveChart with proper axis titles & linear scale
            var sweepPoints = new List<LearningCurvePoint>();
            foreach (var kvp in sweepResults)
            {
                foreach (var r in kvp.Value)
                {
                    sweepPoints.Add(new LearningCurvePoint
                    {
                        Epoch = r.Size,  // Dataset size on X
                        Mse = (float)r.TimeMs,  // Training time (ms) on Y
                        Architecture = kvp.Key,
                        RunIndex = 0
                    });
                }
            }
            ActiveSession.IsScalabilityChart = true;
            ActiveSession.LearningCurvePoints.Clear();
            ActiveSession.LearningCurvePoints.AddRange(sweepPoints);
            LearningCurveChart.SetAxisTitles(
                _isEnglish ? "Dataset Size (samples)" : "Tamaño del Dataset (muestras)",
                _isEnglish ? "Training Time (ms)" : "Tiempo de Entrenamiento (ms)",
                useLogY: false);
            LearningCurveChart.SetPoints(sweepPoints);

            BenchmarkLog($"{(_isEnglish ? "Scalability sweep completed" : "Barrido de escalabilidad completado")}");
        }
        finally
        {
            BtnRunBenchmark.IsEnabled = true;
            BtnScalabilitySweep.IsEnabled = true;
            BtnStopBenchmark.IsEnabled = false;
        }
    }

    private void BtnCopyBenchmark_Click(object sender, RoutedEventArgs e)
    {
        if (_lastAggregatedResults.Count == 0 && _benchmarkResults.Count == 0)
        {
            MessageBox.Show(
                _isEnglish ? "Run a benchmark first before copying the report." : "Ejecuta primero una comparativa antes de copiar el reporte.",
                "103KNN Neural Studio",
                MessageBoxButton.OK,
                MessageBoxImage.Information);
            return;
        }

        var sb = new System.Text.StringBuilder();
        sb.AppendLine("# 103KNN Neural Studio — Benchmark Report");
        sb.AppendLine($"- **Timestamp:** {DateTime.Now:yyyy-MM-dd HH:mm:ss}");
        sb.AppendLine($"- **OS / Runtime:** {Environment.OSVersion} | .NET {Environment.Version} | CPU Cores: {Environment.ProcessorCount}");
        sb.AppendLine($"- **{LblBenchTopology.Text}**");
        sb.AppendLine($"- **{LblBenchDataset.Text}**");
        sb.AppendLine($"- **Parameters:** Max Epochs = `{TxtBenchEpochs.Text}`, Target MSE = `{TxtBenchTargetError.Text}`, Learning Rate = `{TxtLearningRate.Text}`, Batch Size = `{TxtBatchSize.Text}`, 80/20 Split = `{(ChkBenchTrainTestSplit.IsChecked == true)}`");
        sb.AppendLine($"- **Runs per architecture:** {(_lastAggregatedResults.Count > 0 ? _lastAggregatedResults[0].RawRuns.Count : 1)}");
        sb.AppendLine();

        if (_lastAggregatedResults.Count > 0)
        {
            sb.AppendLine("| Architecture | Train MSE (mean ± std) | Test MSE (mean ± std) | Epochs (mean ± std) | Total Time (mean ± std) | Infer Norm (mean ± std) | Pure Infer (mean ± std) | Ops / SNN Metrics | Result |");
            sb.AppendLine("|---|---:|---:|---:|---:|---:|---:|---|---|");

            foreach (var agg in _lastAggregatedResults)
            {
                sb.AppendLine($"| {agg.Architecture} | {agg.MeanTrainMseDisplay} | {agg.MeanTestMseDisplay} | {agg.MeanEpochsDisplay} | {agg.MeanTotalMsDisplay} | {agg.MeanInferenceDisplay} | {agg.MeanPureInferenceDisplay} | {agg.OpsDisplay} | {agg.Status} |");
            }

            sb.AppendLine();
            sb.AppendLine("## Raw Runs Detail");
            sb.AppendLine();
            foreach (var agg in _lastAggregatedResults)
            {
                sb.AppendLine($"### {agg.Architecture}");
                sb.AppendLine("| Run | Train MSE | Test MSE | Epochs | Total Time (ms) | Infer Norm (µs) | Pure Infer (µs) |");
                sb.AppendLine("|---:|---:|---:|---:|---:|---:|---:|");
                for (int i = 0; i < agg.RawRuns.Count; i++)
                {
                    var r = agg.RawRuns[i];
                    sb.AppendLine($"| {i + 1} | {r.FinalMse:F6} | {(r.TestMse?.ToString("F6") ?? "N/A")} | {r.EpochsRun} | {r.TotalMs:F1} | {r.InferenceUsPerSample:F1} | {r.PureInferenceUsPerSample:F1} |");
                }
                sb.AppendLine();
            }
        }
        else
        {
            // Fallback to legacy single-run format
            sb.AppendLine("| Architecture | Train MSE | Test MSE | Epochs | Total Time | ms / Epoch | Infer (Norm µs) | Pure Infer (µs) | Ops / SNN Metrics | Result |");
            sb.AppendLine("|---|---:|---:|---:|---:|---:|---:|---:|---|---|");
            foreach (var r in _benchmarkResults)
            {
                sb.AppendLine($"| {r.Architecture} | {r.FinalMseDisplay} | {r.TestMseDisplay} | {r.EpochsRun} | {r.TotalMsDisplay} | {r.MsPerEpochDisplay} | {r.InferenceDisplay} | {r.PureInferenceDisplay} | {r.OpsDisplay} | {r.Status} |");
            }
        }

        Clipboard.SetText(sb.ToString());
        BtnCopyBenchmark.Content = _isEnglish ? "✓ Copied!" : "✓ ¡Copiado!";
    }

    private void BtnExportCsv_Click(object sender, RoutedEventArgs e)
    {
        if (_lastAggregatedResults.Count == 0) return;
        var dlg = new Microsoft.Win32.SaveFileDialog { Filter = "CSV files (*.csv)|*.csv", FileName = "benchmark_results.csv" };
        if (dlg.ShowDialog() == true)
        {
            File.WriteAllText(dlg.FileName, BenchmarkExporter.ToCsv(_lastAggregatedResults));
            BenchmarkLog($"Exported CSV to {dlg.FileName}");
        }
    }

    private void BtnExportJson_Click(object sender, RoutedEventArgs e)
    {
        if (_lastAggregatedResults.Count == 0) return;
        var dlg = new Microsoft.Win32.SaveFileDialog { Filter = "JSON files (*.json)|*.json", FileName = "benchmark_results.json" };
        if (dlg.ShowDialog() == true)
        {
            File.WriteAllText(dlg.FileName, BenchmarkExporter.ToJson(_lastAggregatedResults));
            BenchmarkLog($"Exported JSON to {dlg.FileName}");
        }
    }

    private void BtnExportLatex_Click(object sender, RoutedEventArgs e)
    {
        if (_lastAggregatedResults.Count == 0) return;
        var dlg = new Microsoft.Win32.SaveFileDialog { Filter = "LaTeX files (*.tex)|*.tex", FileName = "benchmark_results.tex" };
        if (dlg.ShowDialog() == true)
        {
            File.WriteAllText(dlg.FileName, BenchmarkExporter.ToLatex(_lastAggregatedResults));
            BenchmarkLog($"Exported LaTeX to {dlg.FileName}");
        }
    }

    private void UpdateDatasetLabels()
    {
        if (LblBenchDataset != null)
        {
            LblBenchDataset.Text = _isEnglish
                ? $"Active dataset: {_trainerEngine.SampleCount} samples"
                : $"Dataset activo: {_trainerEngine.SampleCount} muestras";
        }
        if (LblBenchTopology != null && DesignerCanvas.Maps.Count > 0)
        {
            var layers = new List<int> { DesignerCanvas.Maps[0].SourceSize };
            layers.AddRange(DesignerCanvas.Maps.Select(m => m.TargetSize));
            LblBenchTopology.Text = _isEnglish
                ? $"Topology: {string.Join("-", layers)} ({DesignerCanvas.TotalConnections} connections) | LR: {_trainingSettings.LearningRate}"
                : $"Topología: {string.Join("-", layers)} ({DesignerCanvas.TotalConnections} conexiones) | LR: {_trainingSettings.LearningRate}";
        }
    }

    private void UpdateTrainerStatusUI()
    {
        LblTrainerSamples.Text = _isEnglish
            ? $"{_trainerEngine.SampleCount} samples"
            : $"{_trainerEngine.SampleCount} muestras";
        LblTrainerEpoch.Text = $"{_trainerEngine.CurrentEpoch:N0}";
        LblTrainerOps.Text = $"{_trainerEngine.LastOpsOrSpikes:N0}";
        LblTrainerMSE.Text = $"{_trainerEngine.CurrentMSE:F6}";
        UpdateDatasetLabels();
    }

    private void DesignerLog(string msg)
    {
        TxtDesignerLog.AppendText($"[{DateTime.Now:HH:mm:ss}] {msg}{Environment.NewLine}");
        TxtDesignerLog.ScrollToEnd();
    }

    private void TrainerLog(string msg)
    {
        TxtTrainerLog.AppendText($"[{DateTime.Now:HH:mm:ss}] {msg}{Environment.NewLine}");
        TxtTrainerLog.ScrollToEnd();
    }

    public event Action<string>? OnLog;

    private void BenchmarkLog(string msg)
    {
        TrainerLog(msg);
        OnLog?.Invoke(msg);
    }

    // --- API HTTP Local ---

    public object GetRemoteStatus() => new
    {
        status = "ok",
        networkType = SelectedArchitecture.ToString(),
        hasTrainer = _trainerEngine.Maps.Count > 0,
        layers = DesignerCanvas.Maps.Count + 1,
        connections = DesignerCanvas.TotalConnections,
        samples = _trainerEngine.SampleCount
    };

    public void SwitchViewByName(string view)
    {
        switch (view.ToLowerInvariant())
        {
            case "designer":
                NavDesigner.IsChecked = true;
                break;
            case "trainer":
                NavTrainer.IsChecked = true;
                break;
            case "benchmark":
                NavBenchmark.IsChecked = true;
                break;
        }
    }

    public object LoadRemoteCsv(string path)
    {
        EnsureMapsInitialized();
        _trainerEngine.LoadCsv(path);
        UpdateTrainerStatusUI();
        UpdateDatasetLabels();
        return new { status = "ok", samples = _trainerEngine.SampleCount, path };
    }

    public object GenerateRemoteSynthetic(int sampleCount)
    {
        if (DesignerCanvas.Maps.Count == 0)
            return new { status = "error", message = "No topology defined" };
        int inDim = DesignerCanvas.Maps[0].SourceSize;
        int outDim = DesignerCanvas.Maps[^1].TargetSize;
        var (inputs, targets) = ModelTrainerEngine.GenerateSyntheticDataset(inDim, outDim, Math.Max(10, sampleCount));
        _trainerEngine.SetData(inputs, targets);
        UpdateTrainerStatusUI();
        UpdateDatasetLabels();
        return new { status = "ok", samples = _trainerEngine.SampleCount };
    }

    public async Task<object> RunRemoteBenchmarkAsync(BenchmarkRunRequest req)
    {
        var tcs = new TaskCompletionSource<object>();
        await Dispatcher.InvokeAsync(async () =>
        {
            try
            {
                NavBenchmark.IsChecked = true;
                if (req.LearningRate.HasValue)
                    TxtLearningRate.Text = req.LearningRate.Value.ToString(CultureInfo.InvariantCulture);
                if (req.BatchSize.HasValue)
                    TxtBatchSize.Text = req.BatchSize.Value.ToString();
                TxtBenchEpochs.Text = req.MaxEpochs.ToString();
                TxtBenchTargetError.Text = req.TargetError.ToString(CultureInfo.InvariantCulture);

                var set = new HashSet<int>(req.Architectures ?? new[] { 0, 1, 2, 3, 4, 5 });
                ChkBenchNowral.IsChecked = set.Contains(0);
                ChkBenchLibQuid.IsChecked = set.Contains(1);
                ChkBenchNewNow.IsChecked = set.Contains(2);
                ChkBenchNeuro.IsChecked = set.Contains(3);
                ChkBenchFastTree.IsChecked = set.Contains(4);
                ChkBenchFastForest.IsChecked = set.Contains(5);
                ChkBenchStdMlp.IsChecked = set.Contains(6);
                ChkBenchResNet.IsChecked = set.Contains(7);
                ChkBenchLstm.IsChecked = set.Contains(8);
                ChkBenchTrainTestSplit.IsChecked = req.TrainTestSplit;

                await ExecuteBenchmarkCoreAsync();
                tcs.SetResult(GetRemoteBenchmarkResults());
            }
            catch (Exception ex)
            {
                tcs.SetResult(new { status = "error", message = ex.Message });
            }
        });
        return await tcs.Task;
    }

    public object GetRemoteBenchmarkResults() => new
    {
        status = "ok",
        topology = LblBenchTopology.Text,
        samples = _trainerEngine.SampleCount,
        results = _benchmarkResults.ToArray()
    };

    public void ApplyRemoteDesign(int type, int inputs, int[] hidden, int outputs)
    {
        CmbArchitecture.SelectedIndex = Math.Clamp(type, 0, 8);
        var list = new List<int> { inputs };
        list.AddRange(hidden);
        list.Add(outputs);
        TxtStructure.Text = string.Join(" ", list);
        DesignerCanvas.GenerateLayers(inputs, hidden, outputs);
        DesignerCanvas.MakeFullConnectivity();
        _trainerEngine.Initialize(SelectedArchitecture, DesignerCanvas.Maps, CreateSelectedActivation(), _trainingSettings);
        UpdateDatasetLabels();
        DesignerLog($"Remote design applied: {string.Join("-", list)} ({FormatArchName(SelectedArchitecture)}).");
    }

    public void SetRemoteData(float[][] inputs, float[][] targets)
    {
        _trainerEngine.SetData(inputs, targets);
        UpdateTrainerStatusUI();
    }

    public void ExecuteRemoteTraining()
    {
        LossChart.Clear();
        float targetError = float.TryParse(TxtTargetError.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out float te)
            ? te
            : 0.0001f;
        _ = _trainerEngine.StartTrainingAsync(targetError);
    }

    public object GetTrainingProgress() => new
    {
        status = "ok",
        epoch = _trainerEngine.CurrentEpoch,
        mse = _trainerEngine.CurrentMSE,
        isTraining = _trainerEngine.IsTraining
    };

    public void StopRemoteTraining() => _trainerEngine.Stop();

    public object ExecuteRemotePredict(float[] inputData) => _trainerEngine.Predict(inputData);
}
