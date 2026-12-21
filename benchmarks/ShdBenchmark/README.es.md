**Español** | [English](README.md)

# Harness de Benchmark SHD (Reproducible)

Reproduce la comparativa emparejada de 5 semillas **Val + Test oficial** en **Spiking Heidelberg Digits (SHD)** de Zenke Lab:
- **103KNN `Base CE+Adam H=188`** (`135.568` params, `tau = 2,0 s`, `mini-batch = 32`, `lr = 1e-3`, época fija `12`, `cap = 512`, `baseTh = 0,50`, `adapt = 0,10`, `ref = 20 ms`).
- **Rival MLP (`2100 → 64 → 20`)** (`135.764` params) sobre conteos ponderados exponenciales con 3 `τ` (`τ = 0,03 / 0,15 / 0,75 s`).

> **Divulgación:** `shd_test` fue visto en la corrida fallida de 2b; este harness ejecuta una única configuración congelada en época fija 12 sin ningún ajuste posterior.

## Descargar dataset (no se incluye en git)

```powershell
curl.exe -L -o datasets/standard/temporal/shd_train.h5.gz https://zenkelab.org/datasets/shd/shd_train.h5.gz
curl.exe -L -o datasets/standard/temporal/shd_test.h5.gz  https://zenkelab.org/datasets/shd/shd_test.h5.gz
```

## Ejecutar

```powershell
dotnet run --project benchmarks/ShdBenchmark/ShdBenchmark.csproj -c Release
```

El harness descomprime automáticamente los `.h5.gz` en la primera ejecución, aplica binning de duración completa de `100 ms` en `[0, 1,40 s]` (`amp = log1p(count) * 0,25`), split determinista 80/20 Train/Val (`seed 2026`), y semillas emparejadas `11, 29, 47, 83, 131`.
