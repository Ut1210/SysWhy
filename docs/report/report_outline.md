# SysWhy Final Report Outline & Viva Reference

## Suggested Report Chapters
1. **Introduction & Problem Statement** — Why black-box detectors lack operator trust and rule-based explainers miss correlated anomalies.
2. **Related Work** — Summary from [comparison.md](../comparison.md).
3. **Methodology & Mathematical Derivations** — Full walkthrough from [derivations.md](../derivations.md) including the $n < d$ covariance singularity experiment.
4. **System Architecture & Cross-Platform Design** — `psutil` collector, Windows/Linux `platform_adapter.py` (excluding `swap_sin`/`swap_sout` on Windows), 30 s rolling window rates, 2-of-3 voting ensemble, contribution decomposition, culprit attribution, and plain-English narrator.
5. **Fault Injection & Evaluation** — Precision, recall, F1, time-to-detect, explanation hit rate, ROC/PR curves, and `sklearn` parity checks (`eval/output/`).
6. **Limitations & Future Work** — Baseline dependence, benign heavy workloads outside baseline, single-machine baselines; stretch goals: forecasting, concept drift, Ollama narrator rewrite.
7. **Conclusion**

## Viva Quick Reference
- **Why Mahalanobis instead of Euclidean?** Accounts for feature scale and correlation so joint moves are not double-counted.
- **Why PCA before Mahalanobis?** Full $\Sigma$ is singular when $n < d$ or metrics are collinear; PCA keeps stable variance directions.
- **What do $D^2$ and $Q$ catch?** $D^2$ catches large moves inside normal correlation directions; $Q$ catches correlation-breaking patterns the subspace cannot express.
- **How does Isolation Forest work?** Random axis-aligned splits isolate outliers in fewer steps, giving shorter average path length $E[h(x)]$ and higher $s(x, n)$.
- **How do you explain an alert?** Split $D^2$ or $Q$ into per-feature contributions summing back to the score, then rank processes by change in the top contributing feature.
- **How are thresholds chosen?** 99th percentile of each detector's scores on clean baseline data, combined via 2-of-3 consensus.
