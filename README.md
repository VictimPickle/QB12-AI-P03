# Persian product reviews · Quera AI Bootcamp

Can a review tell us whether its author would recommend a product? A buyer may praise the packaging and still advise against buying it. This project predicts the author's purchase recommendation from Persian text across three classes.

**[Training and inference](review_nlp/) · [Evaluation tests](tests/test_reviews.py) · [Original notebook](Part3/Part3_Solution.ipynb)**

## Project scope

This repository contains a team submission for Quera AI Bootcamp 12. Mobin Ghorbani worked on the NLP classification task in Part 3. The Python package provides a reproducible path through that task. [Part 2](Part2/) contains the team's shopping assistant work and [Part 4](Part4/) contains the wider evaluation notebook.

| Review | Illustrative label |
| --- | --- |
| صداش واضحه و به نظرم ارزش خرید داره | `recommended` |
| ظاهرش خوبه ولی بعد دو روز خراب شد، نخرید | `not_recommended` |
| تازه رسیده، هنوز امتحانش نکردم | `no_idea` |

These examples explain the labels. They are hand-written and are not benchmark predictions.

## Run locally

Use Python 3.12 from the repository root. Download `digikala-comments.csv` from the [fixed dataset revision](https://huggingface.co/datasets/RadeAI/Digikala_comments_products/tree/89c3133b169c8d3793db8834f56f32fee33d9db0) into `data/`. A Parquet file with the same fields works too.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m review_nlp train data/digikala-comments.csv runs/cpu --limit 40000 --seed 42
python -m review_nlp predict runs/cpu "با این قیمت خریدش رو پیشنهاد نمی‌کنم"
```

Choose a fresh output directory for each run. Keep the environment used to train the model and load only trusted local artifacts. The test suite creates its own small Persian fixture and runs offline.

## Experiment design

1. **Sample** up to 40,000 eligible rows by seeded random priority in chunks of 50,000. The loader reads only the text fields, product ID and target. Rows with empty text, missing product IDs or unknown labels are discarded.
2. **Normalize** Arabic variants of Persian letters, diacritics, whitespace and half spaces. Join the available title, body, advantages and disadvantages. Ratings, buyer flags and product IDs never enter the classifier.
3. **Split by product** into roughly 80% training, 10% validation and 10% test products. Remove exact normalized text seen in earlier partitions and repeated product/text/label triples within a partition. This tests unseen products and unseen wording. It can underrepresent short, common reviews. Near duplicates can remain.
4. **Fit on training text** using word unigrams and bigrams plus character n-grams of length 3–5. Character features capture spelling variants. A class-balanced linear SVM searches three regularization strengths on the same features.
5. **Select by validation Macro F1**, weighting each class equally. Only the winning checkpoint is evaluated on the test set. The run stops if any split lacks a class.

### Optional ParsBERT comparison

```bash
python -m pip install -r requirements-bert.txt
python -m review_nlp train data/digikala-comments.csv runs/comparison --bert HooshvareLab/bert-fa-base-uncased
```

The first run downloads weights unless you pass a local model directory. Three learning rates are evaluated on the same split as the SVM. Each trial retains its best validation checkpoint. Training uses dynamic padding, a 128-token cap, class-weighted cross entropy and AdamW. Four microbatches of eight form an update. A shorter last update uses its actual class-weight total. CUDA is used when available. Budget disk space for three checkpoints.

## Read the results

Open `report.json` in the run directory for class counts, product counts, excluded duplicates, validation scores, the selected model and test metrics. Confusion matrix rows are true labels and columns are predictions in the stored label order. Inspect recall for `not_recommended` and confusion with `no_idea` alongside Macro F1.

No full-data score is claimed here. The original notebook preserves the earlier LightGBM and ParsBERT experiments. Use the package for new comparisons because the filtering and checkpoint selection differ.
