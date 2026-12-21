**Español** | [English](README.md)

# 103KNN Neural Studio

**Un estudio nativo de .NET 10 para computación neuromórfica y redes neuronales multi-arquitectura.**

`103KNN` combina un motor de redes neuronales de espigas (SNN) impulsado por eventos **100% en C# puro** (`103KNN.Neuromorphic`) con un estudio WPF interactivo para diseñar topologías dispersas, entrenar modelos y comparar arquitecturas neuromórficas frente a redes estáticas, dinámicas y líquidas.

> ⚠️ **FASE EXPERIMENTAL / PRE-RELEASE ALPHA (`1.0.1-alpha.6`, propuesta siguiente: `1.0.1-alpha.7`)**  
> Paquetes en desarrollo activo; las APIs pueden cambiar entre versiones menores. Consulta [CHANGELOG.md](CHANGELOG.md) para limitaciones conocidas.

## Benchmark de audio real: Spiking Heidelberg Digits (SHD, 5 semillas, época fija 12)

> "A iso-parámetros, 103KNN supera al MLP de kernels multi-tau en SHD: +2 pp en validación y +10 pp con hablantes nuevos, silencio casi gratis; latencia en ráfaga densa aún mayor."

Harness reproducible: [`benchmarks/ShdBenchmark`](benchmarks/ShdBenchmark/README.es.md) (binning completo de `100 ms`, `mini-batch = 32`, `lr = 1e-3`, `tau = 2,0 s`, época fija `12`).  
**Divulgación:** `shd_test` fue visto previamente en la corrida fallida de 2b; esta evaluación de test fue una única pasada congelada sin ajustes posteriores.

- `103KNN Base CE+Adam H=188`: `135.568` params (`700 → 188 → 20`), `188` floats de estado.
- `Rival MLP`: `135.764` params (`2100 → 64 → 20`) sobre conteos ponderados exponenciales con 3 `τ` (`τ = 0,03 / 0,15 / 0,75 s`).

| Semilla | Rival Val % | 103KNN Val % | Δ Val | Rival Test % | 103KNN Test % | Δ Test | Test Shuf % | p50 (µs) | Sil (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 60,64 | 65,17 | +4,54 | 51,86 | 64,44 | +12,59 | 7,60 | 1.491,9 | 0,0580 |
| 29 | 61,68 | 66,58 | +4,90 | 50,93 | 65,19 | +14,27 | 7,33 | 1.215,7 | 0,0503 |
| 47 | 63,03 | 64,99 | +1,96 | 53,22 | 60,73 | +7,51 | 7,73 | 1.220,6 | 0,0488 |
| 83 | 60,39 | 64,13 | +3,74 | 51,99 | 60,78 | +8,79 | 7,29 | 1.226,3 | 0,0540 |
| 131 | 66,40 | 61,01 | −5,40 | 52,78 | 59,58 | +6,80 | 6,85 | 1.480,9 | 0,0600 |

- **Val (mismos hablantes, ep 12 fija):** Rival `62,43 ± 2,19%` | 103KNN `64,38 ± 1,86%` | `Δ = +1,95 ± 3,81 pp` | Gana `4/5`.
- **Test oficial (hablantes nuevos, ep 12 fija):** Rival `52,16 ± 0,80%` | 103KNN `62,15 ± 2,24%` | `Δ = +9,99 ± 2,93 pp` | Gana `5/5`.
- **Controles:** shuffle de timestamps en test `7,36%` (`−54,79 pp`), silencio `0,0542 µs` (`0` ops ocultas), `p50 = 1.327,1 µs` en ráfaga densa (mayor que un paso denso estático de MLP).

## Paquete opt-in `103KNN.Temporal`

Ver [`103KNN.Temporal/README.es.md`](103KNN.Temporal/README.es.md) (validado en sintético Orden+Hueco iso-parámetro `70,5%` vs `55,5% / 58,6%`; no supera a la base de un solo `τ` en SHD real).

Para benchmarks completos de cruce, persistencia y uso del estudio, consulta [README.md](README.md) (inglés) y [CHANGELOG.md](CHANGELOG.md).
