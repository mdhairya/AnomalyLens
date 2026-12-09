"""Fit featurewise and distance-based anomaly detectors on a reference sample."""
from math import dist, inf, isfinite
from random import Random
from statistics import mean, median, pstdev


def matrix(rows, width=None):
    values = [tuple(map(float, row)) for row in rows]
    if not values or not values[0]:
        raise ValueError("Expected a nonempty matrix")
    width = len(values[0]) if width is None else width
    if any(len(row) != width or not all(map(isfinite, row)) for row in values):
        raise ValueError("Expected finite rows of consistent width")
    return values


class Detector:
    def __init__(self, reference, method="mad", neighbors=3):
        self.reference = matrix(reference)
        self.width = len(self.reference[0])
        if method not in ("zscore", "mad", "distance"):
            raise ValueError("Unknown detector")
        if method == "distance" and (type(neighbors) is not int or not 1 <= neighbors <= len(self.reference)):
            raise ValueError("Invalid neighbor count")
        self.method, self.neighbors = method, neighbors
        columns = list(zip(*self.reference))
        center = median if method == "mad" else mean
        self.centers = tuple(map(center, columns))
        self.scales = tuple(
            1.4826 * median(abs(x - c) for x in col) if method == "mad" else pstdev(col)
            for col, c in zip(columns, self.centers)
        )
        if method == "distance":
            self.normalized = [self.normalize(row) for row in self.reference]

    def normalize(self, row):
        return tuple((x - c) / (s or 1.0) for x, c, s in zip(row, self.centers, self.scales))

    def scores(self, rows):
        values = matrix(rows, self.width)
        if self.method == "distance":
            return [mean(sorted(dist(self.normalize(row), ref) for ref in self.normalized)[:self.neighbors])
                    for row in values]
        return [max(abs(x - c) / s if s else (0.0 if x == c else inf)
                    for x, c, s in zip(row, self.centers, self.scales)) for row in values]

    def predict(self, rows, threshold):
        if not isfinite(threshold) or threshold <= 0:
            raise ValueError("Threshold must be finite and positive")
        return [score > threshold for score in self.scores(rows)]


def metrics(labels, predictions):
    if len(labels) != len(predictions) or not labels:
        raise ValueError("Labels and predictions must have the same nonzero length")
    tp = sum(y and p for y, p in zip(labels, predictions))
    fp = sum(not y and p for y, p in zip(labels, predictions))
    fn = sum(y and not p for y, p in zip(labels, predictions))
    return {"precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def sample(seed=9):
    rng = Random(seed)
    normal = [(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(200)]
    outliers = [(rng.gauss(6, 0.4), rng.gauss(-6, 0.4)) for _ in range(20)]
    return normal[:120], normal[120:] + outliers, [False] * 80 + [True] * 20


if __name__ == "__main__":
    reference, evaluation, labels = sample()
    for name, threshold in [("zscore", 3), ("mad", 3), ("distance", 2)]:
        print(name, metrics(labels, Detector(reference, name).predict(evaluation, threshold)))
