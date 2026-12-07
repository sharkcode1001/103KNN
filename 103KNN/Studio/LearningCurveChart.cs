using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Shapes;

namespace _103KNN.Studio;

public sealed class LearningCurvePoint
{
    public int Epoch { get; set; }
    public float Mse { get; set; }
    public string Architecture { get; set; } = "";
    public int RunIndex { get; set; }
}

public class LearningCurveChart : Canvas
{
    private List<LearningCurvePoint> _points = new();
    private bool _isDarkTheme = false;
    private bool _isEnglish = true;
    private double _minMse = 0;
    private double _maxMse = 1;
    private int _maxEpoch = 100;
    private string? _customXTitle;
    private string? _customYTitle;
    private bool _useLogY = true;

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

    private static readonly Brush[] CurveColors =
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

    public LearningCurveChart()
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

    public void SetAxisTitles(string? xTitle = null, string? yTitle = null, bool useLogY = true)
    {
        _customXTitle = xTitle;
        _customYTitle = yTitle;
        _useLogY = useLogY;
        Redraw();
    }

    public void SetPoints(IEnumerable<LearningCurvePoint> points)
    {
        _points = points.ToList();
        if (_points.Count > 0)
        {
            _minMse = _points.Min(p => p.Mse);
            _maxMse = _points.Max(p => p.Mse);
            _maxEpoch = Math.Max(1, _points.Max(p => p.Epoch));
        }
        Redraw();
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
                    ? "Run a benchmark to see learning curves"
                    : "Ejecuta una comparativa para ver curvas de aprendizaje",
                Foreground = SubTextBrush,
                FontSize = 12,
                FontStyle = FontStyles.Italic
            };
            SetLeft(empty, Math.Max(16, (w - 300) * 0.5));
            SetTop(empty, h * 0.45);
            Children.Add(empty);
            return;
        }

        const double leftMargin = 60;
        const double rightMargin = 120;
        const double topMargin = 30;
        const double bottomMargin = 40;
        double plotW = w - leftMargin - rightMargin;
        double plotH = h - topMargin - bottomMargin;

        // Y axis (log scale for MSE)
        var yAxis = new Line { X1 = leftMargin, Y1 = topMargin, X2 = leftMargin, Y2 = h - bottomMargin, Stroke = AxisBrush, StrokeThickness = 1 };
        Children.Add(yAxis);
        // X axis
        var xAxis = new Line { X1 = leftMargin, Y1 = h - bottomMargin, X2 = w - rightMargin, Y2 = h - bottomMargin, Stroke = AxisBrush, StrokeThickness = 1 };
        Children.Add(xAxis);

        // Safe Y range (avoid log(0) or division by zero)
        double safeMinY = _useLogY ? Math.Max(_minMse, 1e-10) : Math.Min(0, _minMse);
        double safeMaxY = _useLogY ? Math.Max(_maxMse, 1e-10) : _maxMse;
        if (safeMaxY <= safeMinY * 1.0001)
        {
            safeMinY = _useLogY ? Math.Max(safeMinY * 0.5, 1e-10) : Math.Max(0, safeMinY - 1.0);
            safeMaxY = _useLogY ? safeMaxY * 2.0 : safeMaxY + 1.0;
        }
        double logMinY = Math.Log(Math.Max(safeMinY, 1e-10));
        double logMaxY = Math.Log(Math.Max(safeMaxY, 1e-10));

        // Grid lines (horizontal)
        for (int i = 0; i <= 5; i++)
        {
            double y = topMargin + (plotH * i / 5);
            if (i > 0)
            {
                var grid = new Line { X1 = leftMargin, Y1 = y, X2 = w - rightMargin, Y2 = y, Stroke = GridBrush, StrokeThickness = 0.5, StrokeDashArray = new DoubleCollection { 4, 4 } };
                Children.Add(grid);
            }

            double val = _useLogY
                ? Math.Exp(logMaxY - (logMaxY - logMinY) * i / 5)
                : safeMaxY - (safeMaxY - safeMinY) * i / 5;
            string labelTxt = _useLogY
                ? (val < 0.001 ? val.ToString("E1") : val.ToString("F4"))
                : val.ToString("F0");
            var label = new TextBlock { Text = labelTxt, Foreground = SubTextBrush, FontSize = 9, FontFamily = new FontFamily("Consolas") };
            SetLeft(label, leftMargin - 54);
            SetTop(label, y - 7);
            Children.Add(label);
        }

        // X axis labels
        for (int i = 0; i <= 5; i++)
        {
            double x = leftMargin + (plotW * i / 5);
            int epochVal = (int)(_maxEpoch * i / 5);
            var label = new TextBlock { Text = epochVal.ToString(), Foreground = SubTextBrush, FontSize = 9, FontFamily = new FontFamily("Consolas") };
            SetLeft(label, x - 15);
            SetTop(label, h - bottomMargin + 5);
            Children.Add(label);
        }

        // Axis titles
        string yAxisText = _customYTitle ?? (_isEnglish ? "MSE (log scale)" : "MSE (escala log)");
        string xAxisText = _customXTitle ?? (_isEnglish ? "Epoch" : "Época");
        var yTitle = new TextBlock { Text = yAxisText, Foreground = TextBrush, FontSize = 10, FontWeight = FontWeights.SemiBold, LayoutTransform = new RotateTransform(-90) };
        SetLeft(yTitle, 10);
        SetTop(yTitle, topMargin + plotH / 2 - 30);
        Children.Add(yTitle);

        var xTitle = new TextBlock { Text = xAxisText, Foreground = TextBrush, FontSize = 10, FontWeight = FontWeights.SemiBold };
        SetLeft(xTitle, leftMargin + plotW / 2 - 30);
        SetTop(xTitle, h - 20);
        Children.Add(xTitle);

        // Group points by architecture and run
        var grouped = _points
            .GroupBy(p => (p.Architecture, p.RunIndex))
            .OrderBy(g => g.Key.Architecture)
            .ToList();

        // Legend
        double legendX = w - rightMargin + 10;
        double legendY = topMargin;
        int colorIdx = 0;

        foreach (var group in grouped)
        {
            var arch = group.Key.Architecture;
            var run = group.Key.RunIndex;
            var color = CurveColors[colorIdx % CurveColors.Length];
            colorIdx++;

            // Draw curve
            var orderedPoints = group.OrderBy(p => p.Epoch).ToList();
            if (orderedPoints.Count < 2) continue;

            var poly = new Polyline
            {
                Stroke = color,
                StrokeThickness = 2,
                Fill = null
            };

            foreach (var p in orderedPoints)
            {
                double x = leftMargin + (plotW * (p.Epoch / (double)Math.Max(1, _maxEpoch)));
                double normY = _useLogY
                    ? (Math.Log(Math.Max(p.Mse, 1e-10)) - logMinY) / (logMaxY - logMinY)
                    : (p.Mse - safeMinY) / (safeMaxY - safeMinY);
                double y = topMargin + plotH - (plotH * normY);
                if (double.IsNaN(y) || double.IsInfinity(y)) y = h - bottomMargin;
                y = Math.Clamp(y, topMargin, h - bottomMargin);
                poly.Points.Add(new Point(x, y));
            }
            Children.Add(poly);

            // Legend entry
            var legendLine = new Line { X1 = legendX, Y1 = legendY + 6, X2 = legendX + 20, Y2 = legendY + 6, Stroke = color, StrokeThickness = 3 };
            Children.Add(legendLine);

            var legendText = new TextBlock { Text = $"{arch} (run {run + 1})", Foreground = TextBrush, FontSize = 10 };
            SetLeft(legendText, legendX + 25);
            SetTop(legendText, legendY);
            Children.Add(legendText);

            legendY += 22;
        }
    }
}