import json
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")


def load_json(filename):
    with (RESULTS_DIR / filename).open(encoding="utf-8") as f:
        return json.load(f)


loss_list = load_json("loss_list.json")
training_metadata = load_json("training_metadata.json")
base_records = load_json("baseline_results.json")
records = load_json("test_results.json")
lettuce_records = load_json("lettuce_results.json")
peak_gb = load_json("peak_gb.json")


def summarize(name, rs):
    tp = sum(r["tp"] for r in rs)
    precision = tp / max(sum(r["n_pred"] for r in rs), 1)
    recall = tp / max(sum(r["n_gold"] for r in rs), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    ex_tp = sum(bool(r["pred"]) and bool(r["gold"]) for r in rs)
    ex_precision = ex_tp / max(sum(bool(r["pred"]) for r in rs), 1)
    ex_recall = ex_tp / max(sum(bool(r["gold"]) for r in rs), 1)
    ex_f1 = 2 * ex_precision * ex_recall / max(ex_precision + ex_recall, 1e-9)

    acc = sum(bool(r["pred"]) == bool(r["gold"]) for r in rs) / len(rs)
    bad = sum(not r["valid_json"] for r in rs)
    print(f"{name:10} n={len(rs):4} | span P={precision:.3f} R={recall:.3f} F1={f1:.3f} "
          f"| example P={ex_precision:.3f} R={ex_recall:.3f} F1={ex_f1:.3f} "
          f"| acc={acc:.3f} invalid={bad}")


def summarize_label_types(rs):
    counts = {}
    for record in rs:
        for label in record["gold_labels"]:
            label_type = label.get("label_type") or "UNKNOWN"
            counts.setdefault(label_type, [0, 0])
            counts[label_type][1] += 1
            counts[label_type][0] += int(label["caught"])

    for label_type, (caught, total) in sorted(counts.items()):
        print(f"{label_type:40} caught={caught}/{total} ({caught / total:.1%})")


window = max(1, min(200, len(loss_list) // 20))
smooth = [sum(loss_list[i - window:i]) / window
          for i in range(window, len(loss_list) + 1)]
plt.figure(figsize=(3.3, 2.2))
plt.plot(range(window, len(loss_list) + 1), smooth)
for epoch in range(1, training_metadata["epochs"]):
    plt.axvline(
        epoch * training_metadata["batches_per_epoch"],
        color="grey", ls=":", lw=0.8,
    )

plt.xlabel("Training batch")
plt.ylabel("Training loss")
plt.savefig(RESULTS_DIR / "loss.pdf", bbox_inches="tight")
plt.show()
plt.close()


ALL = [("BASELINE", base_records), ("LORA", records),
       ("LETTUCEDETECT", lettuce_records)]

for label, rs in ALL:
    print(f"\n{label}")
    summarize("All", rs)
    for task in sorted({r["task_type"] for r in rs}):
        summarize(task, [r for r in rs if r["task_type"] == task])
    print("Gold-span catch rate by hallucination type")
    summarize_label_types(rs)

print("\nInference cost")
for label, rs in ALL:
    t = sorted(r["seconds"] for r in rs)
    print(f"{label:14} median {t[len(t) // 2]:.3f}s | p95 {t[int(0.95 * (len(t) - 1))]:.3f}s | "
          f"{1000 * sum(t) / len(t):.0f} GPU-s per 1000 | peak {peak_gb[label]:.1f} GB")