namespace _103KNN.Neuromorphic.Core;

/// <summary>
/// Representa un evento graduado con fuente, instante temporal, amplitud continua y polaridad.
/// </summary>
public readonly record struct GradedEvent(
    int Source,
    float Timestamp,
    float Amplitude = 1.0f,
    sbyte Polarity = 1
);

/// <summary>
/// Métricas de ejecución perezosa por llamada a <c>PredictEvents</c>.
/// </summary>
public readonly record struct EventMetrics(
    long EventsProcessed,
    long HiddenEventsEmitted,
    long SynapticOps,
    long NeuronsUpdated,
    float LastTimestamp
);
