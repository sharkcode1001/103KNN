# GitHub Labels for 103KNN Neuromorphic

## Status
| Label | Color | Description |
|-------|-------|-------------|
| `status:needs-triage` | `#FBCA04` | New issue, not yet reviewed |
| `status:confirmed` | `#0E8A16` | Reproducible, accepted |
| `status:wont-fix` | `#FFFFFF` | Not planned (with reason) |
| `status:blocked` | `#D93F0B` | Waiting on external dependency |

## Type
| Label | Color | Description |
|-------|-------|-------------|
| `bug` | `#D93F0B` | Incorrect behavior |
| `enhancement` | `#A2EEEF` | New feature or improvement |
| `documentation` | `#0075CA` | Docs, examples, README |
| `performance` | `#FEF2C0` | Speed, memory, SIMD |
| `breaking-change` | `#B60205` | API break (requires major version) |

## Component
| Label | Color | Description |
|-------|-------|-------------|
| `area:core` | `#5319E7` | Feedforward SNN |
| `area:recurrent` | `#5319E7` | Recurrent SNN / BPTT |
| `area:convolutional` | `#5319E7` | Conv1D / Conv2D SNN |
| `area:reservoir` | `#5319E7` | LSM / ESN |
| `area:tasks` | `#5319E7` | Task factories |
| `area:studio` | `#5319E7` | WPF Studio app |
| `area:packaging` | `#5319E7` | NuGet, CI/CD |

## Experimental-Specific
| Label | Color | Description |
|-------|-------|-------------|
| `experimental` | `#F9D0C4` | Pre-release, APIs may change |
| `needs-validation` | `#FEF2C0` | Numerical correctness needs verification |
| `known-limitation` | `#D4C5F9` | Matches CHANGELOG Known Limitations |
| `alpha-feedback` | `#F9D0C4` | Feedback from alpha testers |

## Priority
| Label | Color | Description |
|-------|-------|-------------|
| `priority:critical` | `#B60205` | Blocks release, data loss, crash |
| `priority:high` | `#D93F0B` | Significant impact |
| `priority:medium` | `#FBCA04` | Normal |
| `priority:low` | `#0E8A16` | Nice to have |

## Release
| Label | Color | Description |
|-------|-------|-------------|
| `release:alpha` | `#F9D0C4` | Target: next alpha |
| `release:beta` | `#FEF2C0` | Target: next beta |
| `release:stable` | `#0E8A16` | Target: next stable |

---

## Usage in Issues

```yaml
# Bug in Conv1D training
labels: ["bug", "area:convolutional", "experimental", "needs-validation", "priority:high"]

# Feature request for Reservoir
labels: ["enhancement", "area:reservoir", "experimental", "alpha-feedback"]

# Breaking API change
labels: ["breaking-change", "release:stable"]
```

## Auto-Labeling (suggested for GitHub Actions)

```yaml
# .github/workflows/labeler.yml
name: Auto-label
on: [issues, pull_request]
jobs:
  label:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/labeler@v5
        with:
          repo-token: "${{ secrets.GITHUB_TOKEN }}"
          configuration-path: .github/labeler.yml
```