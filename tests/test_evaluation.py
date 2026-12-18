from solution.evaluation import f1, score


def test_f1():
    assert f1([(False, False)]) == 1
    assert f1([(False, True)]) == 0
    assert f1([(True, True), (False, True), (True, False)]) == 0.5


def test_denominators_rounding_and_positive_class():
    prediction = {"solvable_by_ai": {"value": True}, "clarity": {"is_clear": False},
                  "requires_technical_team": True, "telemetry": {"cost_usd": 0.00018},
                  "citations": [{"id": "a"}]}
    gold = {"solvable_by_ai": True, "is_clear": False, "requires_technical_team": False,
            "relevant_source_ids": ["a", "b"]}
    other = dict(gold, is_clear=True, solvable_by_ai=False, relevant_source_ids=[])
    assert score([(prediction, gold), (prediction, other)]) == {
        "solvability_accuracy": 0.5, "clarity_f1": 0.6667, "technical_routing_f1": 0.0,
        "citation_hit_rate": 1.0, "avg_cost_usd_per_ticket": 0.0002}
    assert score([(prediction, other)])["citation_hit_rate"] == 0.0
