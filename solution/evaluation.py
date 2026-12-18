"""Assignment metrics. The assistant receives only each row's input."""
import json
import math
from statistics import mean


def f1(pairs):
    tp = sum(pred and gold for pred, gold in pairs)
    positives = sum(pred + gold for pred, gold in pairs)
    return 2 * tp / positives if positives else 1.0


def score(pairs):
    hits = []
    for p, gold in pairs:
        relevant = set(gold["relevant_source_ids"])
        if relevant:
            hits.append(bool(relevant.intersection(c["id"] for c in p["citations"])))
    metrics = {
        "solvability_accuracy": mean(p["solvable_by_ai"]["value"] == g["solvable_by_ai"] for p, g in pairs),
        "clarity_f1": f1([(not p["clarity"]["is_clear"], not g["is_clear"]) for p, g in pairs]),
        "technical_routing_f1": f1([(p["requires_technical_team"], g["requires_technical_team"]) for p, g in pairs]),
        "citation_hit_rate": mean(hits) if hits else 0.0,
        "avg_cost_usd_per_ticket": mean(p["telemetry"]["cost_usd"] for p, _ in pairs),
    }
    return {name: round(float(value), 4) for name, value in metrics.items()}


def evaluate(assistant, gold, out, name):
    rows = json.loads(gold.read_text(encoding="utf-8-sig"))
    if not rows:
        raise ValueError("Evaluation requires at least one ticket")
    pairs = [(assistant.predict(row["input"]), row["gold"]) for row in rows]
    result = {"schema_version": "1.0", "candidate_name": name, "dataset": gold.name,
              "n_tickets": len(pairs), "metrics": score(pairs)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    latencies = sorted(p["telemetry"]["latency_ms"] for p, _ in pairs)
    modules = mean(p["classification"]["module"] == g["module"] for p, g in pairs)
    print(json.dumps(result, indent=2))
    print(f"Module accuracy {modules:.1%} | Mean {mean(latencies):.2f} ms | "
          f"p95 {latencies[math.ceil(0.95 * len(pairs)) - 1]:.3f} ms | "
          f"Within 15 s {mean(ms <= 15000 for ms in latencies):.1%}")
