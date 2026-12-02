# Related Work Comparison

> Note: Verify and fill exact repository URLs after reviewing each cited project directly before final submission.

| Project | Detection Method | Explains Why? | Gap SysWhy Fills |
|---|---|---|---|
| **sysmon-ai** | Isolation Forest (`sklearn`), threshold auto-calibration, time-to-threshold forecasting | No per-feature explanation listed | Math hidden inside `sklearn`; no $D^2/Q$ decomposition or process attribution |
| **System-Monitor** | Isolation Forest on process behavior, PyQt5 UI, macOS only | No | macOS only, no cross-platform support, no fault-injection evaluation |
| **PulseDash** | Univariate Z-score ($\ge 2.5\sigma$) over rolling window, SLO & incident tracking | No | Univariate only; misses correlated multivariate anomalies |
| **AI anomaly detector (lablab)** | Isolation Forest, Tkinter dashboard, CSV logging, C backend | No | No statistical feature contribution or culprit narration |
| **Netdata** | $k$-means ($k=2$) per metric, flagged when all 18 models agree; ranks anomaly severity | Partly | Per-metric rather than multivariate PCA subspace; large production stack |
| **RustWhy / GoWhoAteMy** | Rule-based thresholds and spike detection | Yes, by rules | Hand-written thresholds rather than learned multivariate statistics |
| **Reveal (arXiv 2510.26008)** | Z-score + Mahalanobis in PCA subspace + Isolation Forest combined by agreement | Not the focus | Research paper on hardware telemetry rather than an explainable desktop tool |
| **SysWhy (this project)** | Z-score + PCA ($D^2$ & $Q$) + from-scratch NumPy Isolation Forest, 2-of-3 vote | **Yes** ($D^2/Q$ contributions + culprit process + plain-English narrator) | Joins multivariate statistical detection, exact math explainability, process attribution, and labeled fault-injection evaluation |
