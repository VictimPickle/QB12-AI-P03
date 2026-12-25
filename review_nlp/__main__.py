"""Train, evaluate and serve the selected classifier from the command line."""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .data import LABELS, TARGET, load, normalize, split


def features():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=80000,
                                 sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 max_features=120000, sublinear_tf=True)),
    ])


def score(actual, predicted):
    return float(f1_score(actual, predicted, labels=LABELS, average="macro", zero_division=0))


def train(args):
    rows = load(args.data, args.limit, args.seed)
    cohorts = split(rows, args.seed)
    fit, valid, test = cohorts.values()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    encoder = features()
    x = encoder.fit_transform(fit.text)
    xv = encoder.transform(valid.text)
    scores = {}
    best = None
    for c in (0.25, 1.0, 4.0):
        model = LinearSVC(C=c, class_weight="balanced", random_state=args.seed)
        model.fit(x, fit[TARGET])
        key = f"svm-{c}"
        scores[key] = score(valid[TARGET], model.predict(xv))
        if best is None or scores[key] > scores[best]:
            best = key
            winner = Pipeline([("features", encoder), ("classifier", model)])
    joblib.dump(winner, out / "svm.joblib")
    if args.bert:
        from .bert import tune
        scores.update(tune(fit, valid, out, args.bert, args.seed, score))
    best = max(scores, key=scores.get)
    predicted = predict(out, best, test.text.tolist())
    actual = test[TARGET]
    report = {
        "seed": args.seed, "sample_limit": args.limit, "sampled": len(rows),
        "removed_duplicates": len(rows) - sum(map(len, cohorts.values())),
        "cohorts": {k: {"products": int(v.product_id.nunique()),
                        "counts": v[TARGET].value_counts().to_dict()} for k, v in cohorts.items()},
        "validation_macro_f1": scores, "winner": best, "labels": LABELS,
        "test": {"macro_f1": score(actual, predicted),
                 "confusion_matrix": confusion_matrix(actual, predicted, labels=LABELS).tolist(),
                 "by_class": classification_report(actual, predicted, labels=LABELS,
                                                   output_dict=True, zero_division=0)},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"winner": best, "test_macro_f1": report["test"]["macro_f1"]}))


def predict(out, winner, texts):
    if winner.startswith("svm-"):
        return joblib.load(out / "svm.joblib").predict(texts)
    from .bert import infer
    return infer(out / winner, texts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("data", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--limit", type=int, default=40000)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--bert", metavar="MODEL", help="Also tune a local or Hugging Face model")
    query = commands.add_parser("predict")
    query.add_argument("output", type=Path)
    query.add_argument("text", nargs="+")
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        texts = [normalize(t) for t in args.text]
        if not all(texts):
            parser.error("Empty review")
        report = json.loads((args.output / "report.json").read_text(encoding="utf-8"))
        for label in predict(args.output, report["winner"], texts):
            print(label)


if __name__ == "__main__":
    main()
