import unittest
from anomalylens import Detector, metrics, sample


class DetectorTests(unittest.TestCase):
    def test_constant_columns(self):
        for method in ("mad", "zscore", "distance"):
            detector = Detector([[5], [5], [5]], method)
            self.assertEqual(detector.predict([[5], [9]], 3), [False, True])

    def test_injected_outliers(self):
        reference, rows, labels = sample()
        for method, threshold in [("mad", 3), ("zscore", 3), ("distance", 2)]:
            result = metrics(labels, Detector(reference, method).predict(rows, threshold))
            self.assertEqual(result["recall"], 1)
            self.assertGreater(result["precision"], 0.8)

    def test_invalid_inputs(self):
        for bad in ([], [[1], [2, 3]], [[float("inf")]]):
            with self.assertRaises(ValueError):
                Detector(bad)
        with self.assertRaises(ValueError):
            Detector([[1]]).predict([[1]], 0)
