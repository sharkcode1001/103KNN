using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Shapes;

namespace _103KNN.Studio;

public sealed class ParetoPoint
{
    public string Architecture { get; set; } = "";
    public double TestMse { get; set; }
    public double InferenceUs { get; set; }
    public long OpsOrSpikes { get; set; }
    public bool IsNeuromorphic { get; set; }
    public bool IsParetoOptimal { get; set; }
}

public class ParetoChart : Canvas
{
    private List<ParetoPoint> _points = new();
    private bool _isDarkTheme = false;
    private bool _isEnglish = true;

    private Brush ChartBg => _isDarkTheme
        ? new SolidColorBrush(Color.FromRgb(13, 16, 26))
        : new SolidColorBrush(Color.FromRgb(248, 250, 252));
    private Brush TextBrush => _isDarkTheme
        ? new SolidColorBrush(Color.FromRgb(226, 232, 240))
        : new SolidColorBrush(Color.FromRgb(30, 41, 59));
    private Brush SubTextBrush => _isDarkTheme
        ? new SolidColorBrush(Color.FromRgb(148, 163, 184))
        : new SolidColorBrush(Color.FromRgb(100, 116, 139));
    private Brush GridBrush => _isDarkTheme
        ? new SolidColorBrush(Color.FromRgb(30, 41, 59))
        : new SolidColorBrush(Color.FromRgb(226, 232, 240));
    private Brush AxisBrush => _isDarkTheme
        ? new SolidColorBrush(Color.FromRgb(148, 163, 184))
        : new SolidColorBrush(Color.FromRgb(100, 116, 139));

    private static readonly Brush[] PointColors =
    {
        new SolidColorBrush(Color.FromRgb(56, 189, 248)),  // Sky
        new SolidColorBrush(Color.FromRgb(129, 140, 248)), // Indigo
        new SolidColorBrush(Color.FromRgb(246, 177, 122)), // Amber
        new SolidColorBrush(Color.FromRgb(52, 211, 153)),  // Emerald
        new SolidColorBrush(Color.FromRgb(244, 114, 182)), // Pink
        new SolidColorBrush(Color.FromRgb(167, 139, 250)), // Violet
        new SolidColorBrush(Color.FromRgb(45, 212, 191)),  // Teal
        new SolidColorBrush(Color.FromRgb(251, 146, 60)),  // Orange
        new SolidColorBrush(Color.FromRgb(96, 165, 250))   // Blue
    };

    private static readonly Brush ParetoBrush = new SolidColorBrush(Color.FromRgb(255, 193, 7)); // Amber/Gold
    private static readonly Brush DominatedBrush = new SolidColorBrush(Color.FromRgb(150, 150, 150));

    public ParetoChart()
    {
        Background = ChartBg;
        ClipToBounds = true;
        SizeChanged += (_, _) => Redraw();
    }

    public void SetDarkTheme(bool isDark)
    {
        _isDarkTheme = isDark;
        Background = ChartBg;
        Redraw();
    }

    public void SetLanguage(bool isEnglish)
    {
        _isEnglish = isEnglish;
        Redraw();
    }

    public void SetPoints(IEnumerable<ParetoPoint> points)
    {
        _points = points.ToList();
        ComputeParetoFrontier();
        Redraw();
    }

    private void ComputeParetoFrontier()
    {
        // Pareto optimal: no other point is better in BOTH MSE (lower) AND Latency (lower)
        foreach (var p in _points)
        {
            p.IsParetoOptimal = !_points.Any(other => 
                other != p &&
                other.TestMse <= p.TestMse &&
                other.InferenceUs <= p.InferenceUs &&
                (other.TestMse < p.TestMse || other.InferenceUs < p.InferenceUs));
        }
    }

    public void Redraw()
    {
        Children.Clear();
        double w = ActualWidth > 100 ? ActualWidth : 640;
        double h = ActualHeight > 60 ? ActualHeight : 300;

        if (_points.Count == 0)
        {
            var empty = new TextBlock
            {
                Text = _isEnglish
                    ? "Run a benchmark to see Pareto frontier (MSE vs Latency)"
                    : "Ejecuta una comparativa para ver la frontera de Pareto (MSE vs Latencia)",
                Foreground = SubTextBrush,
                FontSize = 12,
                FontStyle = FontStyles.Italic
            };
            SetLeft(empty, Math.Max(16, (w - 350) * 0.5));
            SetTop(empty, h * 0.45);
            Children.Add(empty);
            return;
        }

        const double leftMargin = 70;
        const double rightMargin = 140;
        const double topMargin = 30;
        const double bottomMargin = 50;
        double plotW = w - leftMargin - rightMargin;
        double plotH = h - topMargin - bottomMargin;

        // Find min/max for axes (log scale) with safe padding to avoid log(0) or division by zero
        double minMse = Math.Max(_points.Min(p => p.TestMse), 1e-10);
        double maxMse = Math.Max(_points.Max(p => p.TestMse), 1e-10);
        double minLat = Math.Max(_points.Min(p => p.InferenceUs), 0.01);
        double maxLat = Math.Max(_points.Max(p => p.InferenceUs), 0.01);

        if (maxMse <= minMse * 1.0001)
        {
            minMse = Math.Max(minMse * 0.5, 1e-10);
            maxMse = maxMse * 2.0;
        }
        if (maxLat <= minLat * 1.0001)
        {
            minLat = Math.Max(minLat * 0.5, 0.01);
            maxLat = maxLat * 2.0;
        }

        double logMinMse = Math.Log(minMse);
        double logMaxMse = Math.Log(maxMse);
        double logMinLat = Math.Log(minLat);
        double logMaxLat = Math.Log(maxLat);

        double MapX(double lat)
        {
            double l = Math.Log(Math.Max(lat, 0.01));
            double t = (l - logMinLat) / (logMaxLat - logMinLat);
            return Math.Clamp(leftMargin + plotW * t, leftMargin, w - rightMargin);
        }

        double MapY(double mse)
        {
            // Lower MSE -> smaller y -> higher on chart (matches "lower ↑ better")
            double l = Math.Log(Math.Max(mse, 1e-10));
            double t = (l - logMinMse) / (logMaxMse - logMinMse);
            return Math.Clamp(topMargin + plotH * t, topMargin, h - bottomMargin);
        }

        // Y axis (MSE - log scale, inverted so lower is better = higher on chart)
        var yAxis = new Line { X1 = leftMargin, Y1 = topMargin, X2 = leftMargin, Y2 = h - bottomMargin, Stroke = AxisBrush, StrokeThickness = 1 };
        Children.Add(yAxis);
        // X axis (Latency - log scale)
        var xAxis = new Line { X1 = leftMargin, Y1 = h - bottomMargin, X2 = w - rightMargin, Y2 = h - bottomMargin, Stroke = AxisBrush, StrokeThickness = 1 };
        Children.Add(xAxis);

        // Grid lines
        for (int i = 0; i <= 5; i++)
        {
            // Horizontal (MSE: top = minMse, bottom = maxMse)
            double y = topMargin + (plotH * i / 5);
            if (i > 0)
            {
                var grid = new Line { X1 = leftMargin, Y1 = y, X2 = w - rightMargin, Y2 = y, Stroke = GridBrush, StrokeThickness = 0.5, StrokeDashArray = new DoubleCollection { 4, 4 } };
                Children.Add(grid);
            }
            double mseVal = Math.Exp(logMinMse + (logMaxMse - logMinMse) * i / 5);
            var label = new TextBlock { Text = mseVal < 0.001 ? mseVal.ToString("E1") : mseVal.ToString("F4"), Foreground = SubTextBrush, FontSize = 9, FontFamily = new FontFamily("Consolas") };
            SetLeft(label, leftMargin - 58);
            SetTop(label, y - 7);
            Children.Add(label);

            // Vertical (Latency: left = minLat, right = maxLat)
            double x = leftMargin + (plotW * i / 5);
            if (i > 0)
            {
                var gridV = new Line { X1 = x, Y1 = topMargin, X2 = x, Y2 = h - bottomMargin, Stroke = GridBrush, StrokeThickness = 0.5, StrokeDashArray = new DoubleCollection { 4, 4 } };
                Children.Add(gridV);
            }
            double latVal = Math.Exp(logMinLat + (logMaxLat - logMinLat) * i / 5);
            var labelV = new TextBlock { Text = latVal < 1 ? latVal.ToString("F2") : latVal.ToString("F0"), Foreground = SubTextBrush, FontSize = 9, FontFamily = new FontFamily("Consolas") };
            SetLeft(labelV, x - 18);
            SetTop(labelV, h - bottomMargin + 5);
            Children.Add(labelV);
        }

        // Axis titles
        var yTitle = new TextBlock { Text = _isEnglish ? "Test MSE (log, lower ↑ better)" : "Test MSE (log, menor ↑ mejor)", Foreground = TextBrush, FontSize = 10, FontWeight = FontWeights.SemiBold, LayoutTransform = new RotateTransform(-90) };
        SetLeft(yTitle, 10);
        SetTop(yTitle, topMargin + plotH / 2 - 30);
        Children.Add(yTitle);

        var xTitle = new TextBlock { Text = _isEnglish ? "Inference Latency µs (log, lower ← better)" : "Latencia inferencia µs (log, menor ← mejor)", Foreground = TextBrush, FontSize = 10, FontWeight = FontWeights.SemiBold };
        SetLeft(xTitle, leftMargin + plotW / 2 - 60);
        SetTop(xTitle, h - 20);
        Children.Add(xTitle);

        // Draw Pareto frontier line (connect Pareto optimal points sorted by MSE)
        var paretoPoints = _points.Where(p => p.IsParetoOptimal).OrderBy(p => p.TestMse).ToList();
        if (paretoPoints.Count >= 2)
        {
            var frontier = new Polyline
            {
                Stroke = ParetoBrush,
                StrokeThickness = 2,
                StrokeDashArray = new DoubleCollection { 6, 4 },
                Fill = null
            };
            foreach (var p in paretoPoints)
            {
                frontier.Points.Add(new Point(MapX(p.InferenceUs), MapY(p.TestMse)));
            }
            Children.Add(frontier);
        }

        // Draw points
        int colorIdx = 0;
        foreach (var p in _points)
        {
            double x = MapX(p.InferenceUs);
            double y = MapY(p.TestMse);

            bool isPareto = p.IsParetoOptimal;
            var color = isPareto ? ParetoBrush : PointColors[colorIdx % PointColors.Length];
            colorIdx++;

            // Bubble size based on Ops/Spikes (log scale)
            double opsLog = Math.Log(Math.Max(1, p.OpsOrSpikes));
            double maxOpsLog = Math.Log(Math.Max(1, _points.Max(q => q.OpsOrSpikes)));
            double minOpsLog = Math.Log(Math.Max(1, _points.Min(q => q.OpsOrSpikes)));
            double sizeRatio = maxOpsLog > minOpsLog ? (opsLog - minOpsLog) / (maxOpsLog - minOpsLog) : 0.5;
            double radius = 6 + sizeRatio * 18; // 6 to 24

            var ellipse = new Ellipse
            {
                Width = radius * 2,
                Height = radius * 2,
                Fill = color,
                Stroke = isPareto ? ParetoBrush : new SolidColorBrush(Color.FromRgb(255, 255, 255)),
                StrokeThickness = isPareto ? 3 : 1,
                ToolTip = $"{p.Architecture}\nMSE: {p.TestMse:E2}\nLatency: {p.InferenceUs:F1} µs\nOps: {p.OpsOrSpikes:N0}\n{(isPareto ? (_isEnglish ? "PARETO OPTIMAL" : "ÓPTIMO DE PARETO") : "")}"
            };
            SetLeft(ellipse, x - radius);
            SetTop(ellipse, y - radius);
            Children.Add(ellipse);

            // Architecture label for Pareto optimal points
            if (isPareto)
            {
                var label = new TextBlock
                {
                    Text = p.Architecture,
                    Foreground = ParetoBrush,
                    FontSize = 10,
                    FontWeight = FontWeights.Bold
                };
                SetLeft(label, x + radius + 4);
                SetTop(label, y - radius - 2);
                Children.Add(label);
            }
        }

        // Legend
        double legendX = w - rightMargin + 10;
        double legendY = topMargin;

        // Pareto optimal legend
        var paretoLegend = new Ellipse { Width = 14, Height = 14, Fill = ParetoBrush, Stroke = ParetoBrush, StrokeThickness = 2 };
        SetLeft(paretoLegend, legendX);
        SetTop(paretoLegend, legendY + 2);
        Children.Add(paretoLegend);
        var paretoLabel = new TextBlock { Text = _isEnglish ? "Pareto Optimal" : "Óptimo de Pareto", Foreground = TextBrush, FontSize = 10 };
        SetLeft(paretoLabel, legendX + 20);
        SetTop(paretoLabel, legendY);
        Children.Add(paretoLabel);
        legendY += 22;

        // Bubble size legend
        var sizeLabel = new TextBlock { Text = _isEnglish ? "Bubble size = Ops/Spikes" : "Burbuja = Ops/Espigas", Foreground = SubTextBrush, FontSize = 9, FontStyle = FontStyles.Italic };
        SetLeft(sizeLabel, legendX);
        SetTop(sizeLabel, legendY);
        Children.Add(sizeLabel);
    }
}