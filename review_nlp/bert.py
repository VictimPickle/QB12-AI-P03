"""Optional transformer backend with independent checkpoints per trial."""

from math import ceil

from .data import LABELS, TARGET

BATCH = 8
ACCUMULATION = 4
TRIALS = (("bert-a", 1e-5, 4), ("bert-b", 2e-5, 3), ("bert-c", 3e-5, 3))


def windows(order, size):
    for start in range(0, len(order), size):
        yield order[start:start + size]


def _predict(model, tokenizer, texts):
    import torch

    model.eval()
    labels = []
    with torch.inference_mode():
        for batch in windows(texts, BATCH * 2):
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=128,
                               return_tensors="pt").to(model.device)
            labels.extend(LABELS[i] for i in model(**inputs).logits.argmax(-1).tolist())
    return labels


def infer(path, texts):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model = AutoModelForSequenceClassification.from_pretrained(path)
    return _predict(model, AutoTokenizer.from_pretrained(path), texts)


def tune(train, valid, out, source, seed, score):
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup, set_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(source)
    targets = torch.tensor([LABELS.index(y) for y in train[TARGET]], device=device)
    weights = len(train) / (len(LABELS) * targets.bincount().float())
    effective_batch = BATCH * ACCUMULATION
    scores = {}
    for name, lr, epochs in TRIALS:
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
            label2id={label: i for i, label in enumerate(LABELS)},
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        steps = ceil(len(train) / effective_batch) * epochs
        schedule = get_linear_schedule_with_warmup(optimizer, int(steps * 0.1), steps)
        scores[name] = -1.0
        for _ in range(epochs):
            model.train()
            for group in windows(torch.randperm(len(train)).tolist(), effective_batch):
                optimizer.zero_grad(set_to_none=True)
                # Normalize over the whole update, including a partial final window.
                denominator = weights[targets[group]].sum()
                for indices in windows(group, BATCH):
                    tokens = tokenizer(train.text.iloc[indices].tolist(), padding=True,
                                       truncation=True, max_length=128, return_tensors="pt")
                    logits = model(**tokens.to(device)).logits
                    loss = torch.nn.functional.cross_entropy(
                        logits, targets[indices], weight=weights, reduction="sum"
                    )
                    (loss / denominator).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
            value = score(valid[TARGET], _predict(model, tokenizer, valid.text.tolist()))
            if value > scores[name]:
                scores[name] = value
                model.save_pretrained(out / name)
                tokenizer.save_pretrained(out / name)
        del model, optimizer, schedule, logits, loss
    return scores
