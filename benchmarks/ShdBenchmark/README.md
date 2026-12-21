[Español](README.es.md) | **English**

# SHD Benchmark Harness (Reproducible)

Reproduces the 5-seed paired **Val + Official Test** comparison on Zenke Lab's **Spiking Heidelberg Digits (SHD)**:
- **103KNN `Base CE+Adam H=188`** (`135,568` params, `tau = 2.0 s`, `mini-batch = 32`, `lr = 1e-3`, fixed epoch `12`, `cap = 512`, `baseTh = 0.50`, `adapt = 0.10`, `ref = 20 ms`).
- **Rival MLP (`2100 → 64 → 20`)** (`135,764` params) on 3-`τ` exponential-weighted channel counts (`τ = 0.03 / 0.15 / 0.75 s`).

> **Disclosure:** `shd_test` was seen in the failed 2b run; this harness runs a single frozen configuration at fixed epoch 12 with no post-test tuning.

## Download dataset (not committed to git)

```powershell
curl.exe -L -o datasets/standard/temporal/shd_train.h5.gz https://zenkelab.org/datasets/shd/shd_train.h5.gz
curl.exe -L -o datasets/standard/temporal/shd_test.h5.gz  https://zenkelab.org/datasets/shd/shd_test.h5.gz
```

## Run

```powershell
dotnet run --project benchmarks/ShdBenchmark/ShdBenchmark.csproj -c Release
```

The harness automatically decompresses `.h5.gz` files on first run, uses `100 ms` full-duration binning across `[0, 1.40 s]` (`amp = log1p(count) * 0.25`), deterministic 80/20 Train/Val split (`seed 2026`), and paired seeds `11, 29, 47, 83, 131`.
