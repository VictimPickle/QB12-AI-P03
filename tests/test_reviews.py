import json
import tempfile
import unittest
from argparse import Namespace
from itertools import combinations
from pathlib import Path

import pandas as pd

from review_nlp.__main__ import predict, score, train
from review_nlp.bert import windows
from review_nlp.data import LABELS, TARGET, load, normalize, prepare, split


def fixture():
    phrases = ("خریدش عالی بود", "اصلا پیشنهاد نمی‌کنم", "هنوز مطمئن نیستم")
    return pd.DataFrame([
        {"product_id": str(i), "body": f"{text} مدل {i}", TARGET: label, "rate": i}
        for i in range(50) for label, text in zip(LABELS, phrases)
    ])


class ReviewTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize("  نَمي‌كنمـ  "), "نمی کنم")

    def test_metadata_and_missing_fields(self):
        frame = fixture()
        frame.loc[0, "body"] = None
        frame.loc[1, TARGET] = "unknown"
        frame.loc[2, "product_id"] = None
        clean = prepare(frame)
        self.assertEqual(len(clean), len(frame) - 3)
        self.assertNotIn("rate", clean)
        self.assertEqual(clean.text.iloc[0], "خریدش عالی بود مدل 1")

    def test_disjoint_and_repeatable(self):
        frame = fixture()
        repeated = frame.assign(body="نظر تکراری")
        data = prepare(pd.concat([frame, repeated], ignore_index=True))
        parts = split(data, 42)
        for a, b in combinations(parts.values(), 2):
            for column in ("product_id", "text"):
                self.assertTrue(set(a[column]).isdisjoint(b[column]))
        for key, part in split(data, 42).items():
            pd.testing.assert_frame_equal(part, parts[key])

    def test_missing_class(self):
        with self.assertRaisesRegex(ValueError, "class coverage"):
            split(prepare(fixture().query("recommendation_status != 'no_idea'")), 42)

    def test_fixed_labels(self):
        self.assertAlmostEqual(score(["recommended"], ["recommended"]), 1 / 3)

    def test_partial_update(self):
        self.assertEqual([len(x) for x in windows(range(33), 32)], [32, 1])

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "input.csv"
            out = root / "run"
            fixture().to_csv(data, index=False)
            train(Namespace(data=data, output=out, seed=42, limit=500, bert=None))
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(len(report["validation_macro_f1"]), 3)
            self.assertEqual(sum(map(sum, report["test"]["confusion_matrix"])), 15)
            self.assertEqual(predict(out, report["winner"], ["خریدش عالی بود"])[0], LABELS[0])

    def test_csv_parquet_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv, parquet = Path(tmp) / "x.csv", Path(tmp) / "x.parquet"
            fixture().to_csv(csv, index=False)
            fixture().to_parquet(parquet)
            pd.testing.assert_frame_equal(load(csv, 75, 12), load(parquet, 75, 12))
