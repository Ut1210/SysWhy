# SysWhy: Explainable System Anomaly Detector

SysWhy monitors system and per-process telemetry via `psutil`, detects anomalies using a **2-of-3 consensus** of statistical models written from scratch in NumPy (**Z-score**, **PCA + Mahalanobis $D^2/Q$**, and **Isolation Forest**), decomposes the triggered score into **per-feature contributions**, attributes the **culprit process**, and produces a **plain-English explanation**.

## Project Layout

- `config.yaml` — sampling interval, 30 s rolling window, common features, model parameters
- `syswhy/collector/` — cross-platform `psutil` sampler, Windows/Linux adapter, CSV/JSONL/SQLite storage
- `syswhy/features/` — counter-to-rate rolling windowing and from-scratch `StandardScaler`
- `syswhy/models/` — `ZScoreDetector`, `PCAMahalanobisDetector`, `FullMahalanobisDetector`, `IsolationForestDetector`, `SysWhyEnsemble`
- `syswhy/explain/` — $D^2$ and $Q$ contribution decomposition, culprit process attribution, template narrator
- `syswhy/dashboard/app.py` — Streamlit dashboard (replay + live mode)
- `inject/` — cross-platform fault injectors (`cpu_hog`, `mem_leak`, `io_storm`, `process_burst`, `run_scenarios`)
- `eval/` — precision/recall/F1/TTD metrics, `sklearn` parity + $n < d$ singularity experiment, timeline & ROC/PR plots
- `docs/` — mathematical derivations (`derivations.md`), related-work table (`comparison.md`), report outline
- `tests/` — unit and end-to-end tests (`test_pca.py`, `test_mahalanobis.py`, `test_iforest.py`, `test_end_to_end.py`)

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quick Commands

```powershell
# 1. Run unit + end-to-end tests
python -m unittest discover -s tests -v

# 2. Verify sklearn parity and n < d singularity experiment
python main.py compare

# 3. Collect clean baseline + run labeled fault injection suite
python -m inject.run_scenarios --baseline-sec 90 --fault-sec 25 --cooldown-sec 35

# 4. Evaluate detectors and generate plots in eval/output/
python main.py eval --baseline data/raw/<baseline>.csv --labeled data/labeled/<run>.csv

# 5. Live monitoring in terminal
python main.py monitor --baseline data/raw/<baseline>.csv --duration 60

# 6. Launch Streamlit dashboard
python main.py dashboard
```

## Cross-Platform Notes

- Built primarily for **Windows** and portable to **Linux** via `syswhy/collector/platform_adapter.py`.
- `psutil.swap_memory().sin/sout` are always `0` on Windows, so swap-in/swap-out rates are excluded from `COMMON_FEATURES` and recorded only on Linux.
- Protected OS processes that raise `psutil.AccessDenied` / `NoSuchProcess` are skipped safely.
