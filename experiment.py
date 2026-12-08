"""Train a digit recognizer, simulate matched procedure runs, and test order alerts."""

import argparse
import csv
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from reasoning import ACTIONS, EDGES, LEGAL, N_ACTIONS, ONE_VIOLATION, ORDERS
from reasoning import broken_edges, decode, threshold_from_valid


@dataclass
class Runs:
    # Cards are indexed by pair and by digit before we put them in either order.
    cards: np.ndarray
    mask_positions: np.ndarray
    valid: np.ndarray
    error: np.ndarray


def split_images(labels, seed):
    indices = np.arange(len(labels))
    train, held = train_test_split(indices, test_size=0.4, stratify=labels, random_state=seed)
    valid, test = train_test_split(held, test_size=0.5, stratify=labels[held], random_state=seed)
    return train, valid, test


def sample_runs(images, labels, split, count, rng):
    # Both members of a pair use the exact same handwriting and mask per digit.
    ids = np.column_stack([
        rng.choice(split[labels[split] == d], size=count) for d in range(N_ACTIONS)
    ])
    return Runs(
        cards=images[ids],
        mask_positions=rng.random((count, N_ACTIONS)),
        valid=ORDERS[rng.choice(LEGAL, size=count)],
        error=ORDERS[rng.choice(ONE_VIOLATION, size=count)],
    )


def masked_cards(runs, width):
    if not 0 <= width <= 8:
        raise ValueError("Mask width must be 0 to 8 columns")
    starts = (runs.mask_positions * (9 - width)).astype(int)
    columns = np.arange(8)
    covered = (columns >= starts[..., None]) & (columns < starts[..., None] + width)
    return np.where(covered[:, :, None, :], 0, runs.cards)


def score_cards(model, cards):
    flat = cards.reshape(-1, 64) / 16.0
    return model.predict_proba(flat).reshape(len(cards), N_ACTIONS, N_ACTIONS)


def in_order(items, orders, pair_ids):
    return items[pair_ids[:, None], orders]


def demo_examples(cards, pairs, truth, actual_error, decoded, flags, threshold):
    examples = []
    for is_error, flagged, label in (
        (True, True, "Caught order error"), (False, True, "False alarm"),
        (True, False, "Missed order error"), (False, False, "Correctly cleared"),
    ):
        matches = np.flatnonzero((actual_error == is_error) & (flags == flagged))
        if not len(matches):
            continue
        i = matches[0]
        seq = truth[i]
        examples.append({
            "label": label, "pair": int(pairs[i]) + 1, "error": is_error, "flag": flagged,
            "images": cards[pairs[i], seq].astype(int).reshape(N_ACTIONS, 64).tolist(),
            "truth": seq.tolist(), "visual": decoded.visual[i].tolist(),
            "unrestricted": decoded.unrestricted[i].tolist(),
            "legal": decoded.legal[i].tolist(), "illegal": decoded.illegal[i].tolist(),
            "margin": float(decoded.margin[i]), "threshold": threshold,
            "violations": [[int(a), int(b)] for a, b in broken_edges(seq)],
        })
    return examples


def evaluate(model, runs, width, threshold, keep_examples):
    cards = masked_cards(runs, width)
    base_p = score_cards(model, cards)
    count = len(cards)
    truth = np.vstack((runs.valid, runs.error))
    pair_ids = np.tile(np.arange(count), 2)
    is_error = np.repeat([False, True], count)
    decoded = decode(in_order(base_p, truth, pair_ids))
    flags = decoded.margin > threshold
    # The fixed zero-margin baseline and calibrated detector use the same score.
    checks = decoded.margin > 0
    metrics = {
        "width": width, "valid_runs": count, "error_runs": count,
        "threshold": threshold,
        "zero_margin_hits": int(checks[is_error].sum()),
        "zero_margin_false_alarms": int(checks[~is_error].sum()),
        "alert_hits": int(flags[is_error].sum()),
        "alert_false_alarms": int(flags[~is_error].sum()),
        "margin_auc": float(roc_auc_score(is_error, decoded.margin)),
    }
    for name in ("visual", "unrestricted", "legal"):
        correct = getattr(decoded, name) == truth
        metrics[name + "_valid_step_hits"] = int(correct[~is_error].sum())
        metrics[name + "_error_step_hits"] = int(correct[is_error].sum())
    examples = demo_examples(cards, pair_ids, truth, is_error, decoded, flags, threshold) if keep_examples else []
    return metrics, examples


def run_seed(images, labels, seed, args, keep_examples):
    train, val, test = split_images(labels, seed)
    model = MLPClassifier(hidden_layer_sizes=(32,), alpha=0.5, solver="lbfgs",
                          max_iter=500, random_state=seed)
    model.fit(images[train].reshape(len(train), 64) / 16.0, labels[train])
    val_rng, test_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    calibration = sample_runs(images, labels, val, args.pairs, val_rng)
    val_p = score_cards(model, masked_cards(calibration, args.calibration_width))
    val_p = in_order(val_p, calibration.valid, np.arange(args.pairs))
    val_scores = decode(val_p).margin
    threshold = threshold_from_valid(val_scores, args.target_fpr)
    test_runs = sample_runs(images, labels, test, args.pairs, test_rng)
    rows, cases = [], {}
    for w in args.widths:
        metrics, examples = evaluate(model, test_runs, w, threshold, keep_examples)
        rows.append({"seed": seed, **metrics})
        if keep_examples:
            cases[str(w)] = examples
    split_info = {
        "seed": seed, "train_images": len(train), "validation_images": len(val),
        "test_images": len(test), "calibration_valid_runs": args.pairs,
        "calibration_false_alarms": int((val_scores > threshold).sum()),
        "threshold": threshold,
    }
    return rows, split_info, cases


def aggregate(rows, widths):
    result = []
    for w in widths:
        group = [r for r in rows if r["width"] == w]
        counts = {k: sum(r[k] for r in group) for k in group[0]
                  if k.endswith(("_hits", "_alarms", "_runs"))}
        result.append({"width": w, **counts,
                       "mean_within_seed_auc": float(np.mean([r["margin_auc"] for r in group]))})
    return result


def write_outputs(directory, summary, cases):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    rows = summary["per_seed"]
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "seed": summary["config"]["seeds"][0], "calibration": summary["config"]["calibration_width"],
        "budget": summary["config"]["target_fpr"],
        "actions": ACTIONS, "edges": EDGES, "cases": cases,
    }
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    (directory / "demo.html").write_text(template.replace("/*__DATA__*/null", json.dumps(payload)), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--pairs", type=int, default=400,
                        help="Validation normal runs and test pairs per seed (default: 400)")
    parser.add_argument("--widths", type=int, nargs="+", default=[0, 3, 5],
                        help="Test mask widths in columns (0 through 8)")
    parser.add_argument("--calibration-width", type=int, default=3)
    parser.add_argument("--target-fpr", type=float, default=0.05,
                        help="Maximum fraction flagged on normal calibration runs")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not 0 < args.target_fpr < 1 or args.pairs < 1:
        parser.error("Set --target-fpr between 0 and 1 and --pairs to a positive integer.")
    if any(w < 0 or w > 8 for w in [*args.widths, args.calibration_width]):
        parser.error("Mask widths must be integers between 0 and 8.")
    if len(set(args.widths)) != len(args.widths) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Supply distinct widths and distinct seeds.")
    if any(s < 0 or s > 2**32 - 1 for s in args.seeds):
        parser.error("Each seed must be an integer from 0 through 4294967295.")

    digits = load_digits(n_class=N_ACTIONS)
    rows, splits, cases = [], [], {}
    with threadpool_limits(limits=1):
        for i, seed in enumerate(args.seeds):
            part, split, examples = run_seed(digits.images, digits.target, seed, args, i == 0)
            rows.extend(part)
            splits.append(split)
            if i == 0:
                cases = examples
    combined = aggregate(rows, args.widths)
    summary = {
        "config": {k: v for k, v in vars(args).items() if k != "output"},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scikit-learn": sklearn.__version__},
        "actions": ACTIONS, "edges": EDGES, "splits": splits,
        "per_seed": rows, "combined": combined,
    }
    write_outputs(args.output, summary, cases)
    print("Width   Normal step accuracy (visual / one of each / hard rules)   Errors flagged   False alarms")
    for r in combined:
        steps = r["valid_runs"] * N_ACTIONS
        acc = " / ".join(f'{r[n + "_valid_step_hits"] / steps:5.1%}' for n in ("visual", "unrestricted", "legal"))
        hit_rate = r["alert_hits"] / r["error_runs"]
        false_rate = r["alert_false_alarms"] / r["valid_runs"]
        print(f'{r["width"]:>5}   {acc:>36}               {hit_rate:>7.2%}       {false_rate:>7.2%}')
    print(f"Full counts: {args.output / 'metrics.csv'}\nInteractive examples: {args.output / 'demo.html'}")


if __name__ == "__main__":
    main()
