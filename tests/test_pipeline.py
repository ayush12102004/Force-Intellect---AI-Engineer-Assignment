import json
from pathlib import Path

import pytest

from solution.__main__ import predict_file
from solution.domain import Ticket
from solution.retrieval import documents
from validation.validate_submission import validate


@pytest.mark.parametrize("description, module, guidance", [
    ("I cannot attach the file named sep/21.pdf even though it is small.", "other", "slash"),
    ("Serial numbers on imports lose their leading zeros", "inventory", "serial column"),
    ("My petty cash voucher reason is cut short on the preview", "finance", "wide"),
    ("Petty cash voucher reason field is empty on the draft and preview", "finance", "receipt"),
    ("Our warehouse packing message isn't on the customer copy", "sales", "customer message"),
    ("The shift needs a reprint of the emergency contact list. The phone on paper is old "
     "but the current page is correct.", "hr_payroll", "print a current"),
    ("A deactivated supplier's old contact still receives our PO emails", "procurement", "order email"),
])
def test_paraphrases(assistant, ticket, description, module, guidance):
    p = assistant.predict(dict(ticket, module="sales", description=description))
    assert p["classification"]["module"] == module
    assert guidance in " ".join(p["solution"]["steps"]).lower()
    assert p["citations"] and not p["requires_technical_team"]


@pytest.mark.parametrize("description", [
    "Can someone train our accounts team?",
    "We need a new CRM integration",
    "Can you build us a custom report of last quarter's expenses?",
    "How much will our licence renewal cost for twelve seats?",
    "Move our legacy records into the new system.",
    "Could you quote a one-hour onboarding session for our accounts clerks?",
    "We want an Excel export option on the dispatch screen. That option has never existed.",
    "Staff want a quote for an in-person product walkthrough next week.",
])
def test_manual(assistant, ticket, description):
    p = assistant.predict(dict(ticket, description=description))
    assert not p["solvable_by_ai"]["value"]
    assert p["visibility"] == "manual" and p["solution"] is None


@pytest.mark.parametrize("description, module", [
    ("I completed training last month. The cash book still hides cancelled payments. How can I see them?", "finance"),
    ("This is not a training request. The current delivery note has no phone number.", "sales"),
    ("The inventory shipment page shows stock in the reserve warehouse and none available for the customer's delivery.", "inventory"),
    ("The borrowing record for a returned crate is still overdue. The due-back date matches.", "inventory"),
])
def test_classification_with_distractors(assistant, ticket, description, module):
    p = assistant.predict(dict(ticket, description=description, module="sales"))
    assert p["solvable_by_ai"]["value"]
    assert p["classification"]["module"] == module


@pytest.mark.parametrize("description", [
    "My inventory stock figures are wrong in the system.",
    "Inventory numbers look wrong. Can you help?",
])
def test_vague_stock_request(assistant, ticket, description):
    p = assistant.predict(dict(ticket, description=description))
    assert not p["clarity"]["is_clear"] and p["clarity"]["suggested_rewrite"]
    assert "item and store" in p["clarity"]["missing_information"]
    assert not p["citations"] and p["confidence"] < 0.5


def test_datetime_validation_in_batch(assistant, ticket, tmp_path):
    dates = ["2026-01-01T12:30:00Z", "yesterday", "2026-02-30T12:00:00Z",
             "2026-01-01T00:00:00", "2026-12-06T10:01:34.5+05:30"]
    records = [dict(ticket, ticket_id=f"T-{7500+i}", created_at=value) for i, value in enumerate(dates)]
    src, dst = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    predict_file(assistant, src, dst)
    predictions = list(map(json.loads, dst.read_text(encoding="utf-8").splitlines()))
    assert [p["ticket_id"] for p in predictions] == [r["ticket_id"] for r in records]
    assert [p["visibility"] for p in predictions] == ["direct", "manual", "manual", "manual", "direct"]
    assert all("latency_ms" in p["telemetry"] for p in predictions)


def test_opposite_intentions(assistant, ticket):
    text = "PRC-GR-055 on receipt of excess goods. "
    accept, refuse, unknown = [assistant.predict(dict(ticket, description=text + intent))
                               for intent in ["We want to keep all units.",
                                              "Buyer wants to send the surplus back.", ""]]
    assert "approval" in str(accept["solution"])
    assert "return" in str(refuse["solution"])
    assert not unknown["clarity"]["is_clear"]
    assert "amends" not in str(unknown["solution"])


def test_same_code_different_causes(assistant, ticket):
    def check(desc):
        return assistant.predict(dict(ticket, description="SAL-EINV-401 " + desc))

    assert check("token service stopped, saved login works")["requires_technical_team"]
    assert not check("portal password changed and saved password is old")["requires_technical_team"]
    assert not check("help")["clarity"]["is_clear"]


def test_unsupported_and_unclear_are_distinct(assistant, ticket):
    unknown = assistant.predict(dict(ticket, description="FIN-XYZ-258: posted bills vanish when sorting by tax rate."))
    assert unknown["solvable_by_ai"]["value"] and unknown["clarity"]["is_clear"]
    assert not unknown["citations"] and unknown["confidence"] < 0.2
    assert "No reliable" in unknown["solution"]["summary"]
    unclear = assistant.predict(dict(ticket, description="System not working please fix asap"))
    assert unclear["clarity"]["missing_information"] and unclear["clarity"]["suggested_rewrite"]
    assert not unclear["clarity"]["is_clear"]


def test_unknown_incident(assistant, ticket):
    p = assistant.predict(dict(ticket, description="Database deadlock on request ID 755882. No response for 2 hours."))
    assert p["requires_technical_team"] and not p["citations"]
    assert "Unconfirmed" in p["technical_solution"]["root_cause_hypothesis"]


def test_two_issues(assistant, ticket):
    p = assistant.predict(dict(ticket, description="The count form is empty. Also PDF preview of payslips shows an old company logo."))
    assert len(p["citations"]) == 2
    assert "store" in str(p["solution"]) and "branding" in str(p["solution"])


def test_packing_target_and_existing_copy(assistant, ticket):
    for target, existing, field in [("customer", "warehouse picking", "Customer message"),
                                    ("picking", "customer", "Warehouse message")]:
        text = (f"Need packing instructions to appear on the {target} copy. "
                f"They already appear in the {existing} copy.")
        p = assistant.predict(dict(ticket, description=text))
        assert len(p["solution"]["steps"]) == 1
        assert f"{target} copy:" in p["solution"]["steps"][0]
        assert field in p["solution"]["steps"][0]


def test_negated_conditions(assistant, ticket):
    text = ("SAL-EINV-401. The token service has not stopped. It is running. "
            "We switched the portal password this morning.")
    p = assistant.predict(dict(ticket, description=text))
    assert not p["requires_technical_team"]
    assert "password" in str(p["solution"])
    text = "A help page mentions a database deadlock. That did not happen. The cash book hides cancelled payments."
    p = assistant.predict(dict(ticket, description=text))
    assert not p["requires_technical_team"]
    assert "Show cancelled" in str(p["solution"])
    text = "The wrench is back in its cupboard, but the tool loan still appears overdue. The due-back date is correct."
    p = assistant.predict(dict(ticket, description=text))
    assert "hand-back" in str(p["solution"])
    assert "typed wrong" not in str(p["solution"])


def test_ambiguous_repair_requires_checks(assistant, ticket):
    p = assistant.predict(dict(ticket, description="INV-VAL-900 after an update. Unsure whether the earlier fix is installed."))
    assert not p["clarity"]["is_clear"] and p["requires_technical_team"]
    assert "running" in str(p["clarity"]["missing_information"])
    assert "worker" not in str(p["technical_solution"])
    assert not p["citations"] and p["confidence"] < 0.5
    p = assistant.predict(dict(ticket, description="INV-VAL-900. Another stock job is still running."))
    assert "stock-post-worker" in str(p["technical_solution"])
    p = assistant.predict(dict(ticket, description="HR-ATT-206 after retry. Payroll has already been approved."))
    assert p["requires_technical_team"]
    assert "rebuild" not in str(p["technical_solution"]).lower()


def test_unsupported_symptom_and_partial_resolution(assistant, ticket):
    text = "Shelf labels show the barcode of a different item although item lookup is correct."
    p = assistant.predict(dict(ticket, description=text))
    assert not p["citations"] and "large-letter" not in str(p["solution"])
    mixed = "Petty cash voucher preview cuts off the reason. Also inventory reports INV-QQ-761."
    p = assistant.predict(dict(ticket, description=mixed))
    assert "wide voucher" in str(p["solution"])
    assert "unresolved" in p["solution"]["summary"].lower()
    assert p["confidence"] < 0.5


@pytest.mark.parametrize("description", [
    "Some staff received duplicate salary payments this month. The employee's payslip shows the right amount.",
    "The customer's invoice has the wrong billing recipient. The customer's order shows the correct person.",
])
def test_no_unrelated_fix_for_known_topic(assistant, ticket, description):
    p = assistant.predict(dict(ticket, description=description))
    assert not p["citations"]
    assert p["confidence"] < 0.5
    assert "No reliable" in p["solution"]["summary"]


def test_two_distinct_fixes_with_context(assistant, ticket):
    text = ("The quantity on the count page is correct but the font on shelf labels is tiny. "
            "Our buyer also needs the order email sent to the supplier's replacement contact.")
    p = assistant.predict(dict(ticket, description=text))
    assert "large-letter" in str(p["solution"]) and "Order email" in str(p["solution"])
    assert len(p["citations"]) == 2


def test_batch_survives_bad_input(assistant, ticket, tmp_path):
    source = tmp_path / "input.jsonl"
    output = tmp_path / "output.jsonl"
    source.write_text("bad json\n" + json.dumps({"ticket_id": "T-6201"}) + "\n" + json.dumps(ticket))
    predict_file(assistant, source, output)
    results = list(map(json.loads, output.read_text().splitlines()))
    assert [p["ticket_id"] for p in results] == ["unknown", "T-6201", ticket["ticket_id"]]
    assert all(p["visibility"] == "manual" for p in results[:2])
    assert results[-1]["solvable_by_ai"]["value"]


def test_contract_and_grounding(assistant):
    schema = json.loads(Path("data/schema/prediction.schema.json").read_text())
    rows = json.loads(Path("data/tickets/practice_tickets.json").read_text(encoding="utf-8"))
    sources = {doc.id for doc in documents(Path("data/tickets/past_tickets.json"), Path("data/modules"))}
    for row in rows:
        ticket = Ticket(**row["input"])
        p = assistant.predict(row["input"])
        assert p["ticket_id"] == ticket.ticket_id
        assert validate(p, schema) == []
        assert all(c["id"] in sources for c in p["citations"])
        assert p["requires_technical_team"] == (p["technical_solution"] is not None)
        assert p["clarity"]["is_clear"] == (p["clarity"]["suggested_rewrite"] is None)
