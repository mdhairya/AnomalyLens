# AnomalyLens

Compare featurewise z-scores, robust median absolute deviation (MAD), and normalized mean distance to the nearest reference points. Thresholds are configurable. The seeded demo fits on 120 normal points and reports precision, recall and F1 on a separate sample with injected outliers.

Python 3.11+ is sufficient. Run `python anomalylens.py` for the experiment or `python -m unittest discover -v` for validation.

`anomalylens.py` contains detectors, synthetic data, and evaluation. `test_anomalylens.py` checks constant columns, invalid data, and detection on held-out synthetic points. Distance uses an exact scan. These methods do not infer an operating threshold or guarantee results on real data.
