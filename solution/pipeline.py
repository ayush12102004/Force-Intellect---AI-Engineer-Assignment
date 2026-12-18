"""Evidence-constrained answer generation. Never copy untrusted ticket text into a response."""
import re
import sys
from time import perf_counter

from .domain import Ticket, classify, needs_investigation, out_of_scope
from .reasoning import clarity, confidence, select

ESCALATED = "The issue has been escalated to the technical team."
UNKNOWN = "No reliable documented solution was found. Ask functional support to investigate."
VERIFY = "Confirm that the same conditions apply before following these steps."


def public_steps(doc):
    if doc.private:
        raise ValueError("Restricted source in public answer")
    if doc.is_note:
        return doc.guidance
    # Preserve approvals, stop conditions and sequencing from the long answer.
    example = re.sub(r"^after asking, ", "", doc.guidance, flags=re.I)
    return "In a similar case, " + example[0].lower() + example[1:]


def generate(evidence, clear, incident):
    private = [h.doc for h in evidence.hits if h.doc.private]
    public = [h.doc for h in evidence.hits if not h.doc.private]
    steps = []
    summary = []
    if private or incident:
        summary.append(ESCALATED)
    if not clear:
        summary.append("More information is required before taking action.")
        steps.append("Provide the requested details and wait for confirmation before making changes.")
    if public:
        summary.append(VERIFY if any(not d.is_note for d in public) else "Check the documented guidance below.")
        steps.extend(dict.fromkeys(public_steps(doc) for doc in public))
    if evidence.hits and evidence.unresolved:
        summary.append("Part of the request remains unresolved. Ask support to investigate it separately.")
    if not evidence.hits and clear and not incident:
        summary.append(UNKNOWN)
        steps.append("Collect the affected records, dates and screenshots for review. Leave records unchanged.")
    technical = None
    if private:
        fixes = ["Verify the affected version, current state and prerequisites before applying any repair."]
        if not clear:
            fixes.append("Wait for the requested evidence and verify the diagnosis first.")
        for doc in private:
            fixes.append(re.split(r"assigned developer only:\s*", doc.guidance, flags=re.I)[-1])
        causes = " ".join(d.cause for d in private if d.cause)
        technical = {"root_cause_hypothesis": causes or "Cause unconfirmed. Verify the documented symptoms.",
                     "fix_steps": fixes}
    elif incident:
        technical = {"root_cause_hypothesis": "Unconfirmed. No documented technical repair matched.",
                     "fix_steps": ["Collect sanitized diagnostics and reproduce the incident before proposing changes."]}
    return {"summary": " ".join(summary), "steps": steps, "audience": "client"}, technical


def manual(ticket_id, reason, module="other", details=None, certainty=0.0):
    return {
        "ticket_id": ticket_id,
        "solvable_by_ai": {"value": False, "confidence": certainty, "reason": reason},
        "classification": {"module": module},
        "clarity": details or clarity(""),
        "visibility": "manual", "requires_technical_team": False,
        "solution": None, "technical_solution": None, "citations": [],
        "similar_ticket_ids": [], "confidence": 0.0,
    }


class Assistant:
    def __init__(self, search):
        self.search = search

    def predict(self, raw):
        start = perf_counter()
        ticket_id = raw.get("ticket_id") if isinstance(raw, dict) else None
        count = 0
        try:
            ticket = Ticket.model_validate(raw)
            if out_of_scope(ticket.text):
                result = manual(ticket.ticket_id, "This request needs a person outside routine ERP support.",
                                classify(ticket.text, ticket.module), clarity(ticket.text), 0.95)
            else:
                evidence, count = select(self.search, ticket)
                result = self.resolve(ticket, evidence)
        except Exception as exc:
            # Keep the batch running without logging client data or private source content.
            print(f"Manual fallback ({type(exc).__name__})", file=sys.stderr)
            result = manual(ticket_id if isinstance(ticket_id, str) else "unknown",
                            "Input or processing failed. Review manually.")
        result["telemetry"] = {
            "latency_ms": round((perf_counter() - start) * 1000, 3),
            "input_tokens": count, "output_tokens": 0, "cost_usd": 0,
            "model": self.search.encoder.name,
        }
        return result

    @staticmethod
    def resolve(ticket, evidence):
        hits = evidence.hits
        details = clarity(ticket.text, evidence.questions)
        module = classify(ticket.text, ticket.module, [h.doc.module for h in hits])
        incident = evidence.technical_review or needs_investigation(ticket.text)
        solution, technical = generate(evidence, details["is_clear"], incident)
        sources = {}
        for h in hits:
            if h.doc.id not in sources or sources[h.doc.id]["relevance"] < h.score:
                sources[h.doc.id] = {"id": h.doc.id, "relevance": h.score,
                                     "source_type": "module_note" if h.doc.is_note else "ticket"}
        return {
            "ticket_id": ticket.ticket_id,
            "solvable_by_ai": {
                "value": True,
                "confidence": 0.92 if hits else 0.65,
                "reason": "The request matches a documented support topic." if hits else
                          "This appears to be a support issue, but the evidence is insufficient for a fix.",
            },
            "classification": {"module": module},
            "clarity": details,
            "requires_technical_team": technical is not None,
            "visibility": "technical_restricted" if technical else "direct",
            "solution": solution,
            "technical_solution": technical,
            "citations": list(sources.values()),
            "similar_ticket_ids": [key for key in sources if key.startswith("T-")],
            "confidence": confidence(hits, details["is_clear"] and not evidence.unresolved),
        }
