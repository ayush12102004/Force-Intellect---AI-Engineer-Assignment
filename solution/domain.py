"""Input contract and shared domain vocabulary. Module selections are weak hints."""
import re
from collections import Counter
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(pattern=r"^T-[0-9]{4,6}$")
    created_at: AwareDatetime
    client_id: str
    priority: Literal["P1", "P2", "P3", "P4"] = "P3"
    module: str | None = None
    subject: str
    description: str
    attachments_text: str | None = None

    @field_validator("created_at", mode="before")
    @classmethod
    def require_timestamp_string(cls, value):
        # Reject Unix numbers and timezone-free timestamps. Pydantic checks calendar validity.
        pattern = r"\d{4}-\d\d-\d\d[Tt]\d\d:\d\d:\d\d(?:\.\d+)?(?:[Zz]|[+-]\d\d:[0-5]\d)"
        if not isinstance(value, str) or not re.fullmatch(pattern, value):
            raise ValueError("Expected a date-time string with a UTC offset")
        return value

    @property
    def text(self):
        return "\n".join(filter(None, (self.subject, self.description, self.attachments_text)))


PREFIX = {"FIN": "finance", "PRC": "procurement", "HR": "hr_payroll",
          "INV": "inventory", "SAL": "sales", "SYS": "other"}
TERMS = {
    "inventory": r"stocks?|inventor\w*|stores?|shel\w+|use[- ]by|expir\w+|batch|serial|warehouse|tool loan|due[- ]back|crates?|pallet|cartons?|counts?|boxes|bins?",
    "hr_payroll": r"hr|payroll|salary|staff|employees?|attendance|pays?lip\w*|slips?|leave|pay|joining|department|time ?sheet|emergency contact|badge",
    "procurement": r"suppliers?|vendors?|procurement|buy\w*|purchas\w*|requisition\w*|quotation request|quote request|approvers?|goods receipt",
    "sales": r"sales|customers?|clients?|orders?|credit|rates?|discount\w*|coupons?|delivery|price list|quotes?|packing",
    "finance": r"financ\w*|accounting|cash ?book|payments?|bank|bills?|invoices?|statement\w*|receipt\w*|balances?|ledger|expenses?|petty cash|voucher\w*|periods?|month close",
    "other": r"portal|sign.in|auditor|vpn|licen[cs]e|scanner|ticket|workshop",
}


def codes(text):
    return set(re.findall(r"\b[A-Z]{2,8}(?:-[A-Z]+)*-\d{2,6}\b", text.upper()))


def request_text(text):
    """Remove references to past or explicitly excluded training from intent matching."""
    return re.sub(
        r"\b(?:not (?:a |an )?|(?:completed|attended|finished) (?:our |the )?)"
        r"(?:training|workshop|webinar|onboarding session)\b", "", text, flags=re.I)


def classify(text, hint=None, evidence=()):
    text = request_text(text)
    if re.search(r"\b(training|workshop|onboarding session|walkthrough|licen[cs]es?|hardware|vpn)\b", text, re.I) and not evidence:
        return "other"
    scores = Counter()
    for module, pattern in TERMS.items():
        matches = set(re.findall(rf"\b(?:{pattern})\b", text.lower()))
        if matches:
            scores[module] = len(matches)
    for code in sorted(codes(text)):
        prefix = code.split("-")[0]
        if prefix in PREFIX:
            scores[PREFIX[prefix]] += 6
    if hint in scores:
        scores[hint] += 0.25
    # Give corroborating evidence more weight than a cross-module mention.
    mentioned = set(scores)
    for module in sorted(set(evidence)):
        scores[module] += 3 if module in mentioned or not mentioned else 1
    return scores.most_common(1)[0][0] if scores else (hint if hint in TERMS else "other")


def out_of_scope(text):
    return bool(re.search(
        r"\b(training(?! (?:page|screen|module|record))|train (?:us|our|me|the)|workshop|webinar|vpn|hardware|keyboard layout|"
        r"onboarding (?:session|course|workshop)|(?:product|team|staff) walkthrough|"
        r"data migration|migration project|new (?:\w+ ){0,2}(?:feature|integration|dashboard|custom report)|"
        r"licen[cs]e (?:renewal|price|cost|quote)|renewal (?:price|quote)|"
        r"(?:build|develop|design|implement|create|add) (?:us )?(?:a )?(?:brand )?(?:new |custom )?"
        r"(?:\w+ ){0,3}(?:screen|report|feature|integration|portal|dashboard|module)|"
        r"(?:integrate|connect) (?:our |a )?(?:webshop|web ?store|shop|website))\b"
        r"|\blicen[cs]es?\b.*\b(cost|pricing|price|quote)\b"
        r"|\b(?:want|would like|need|request)\b.{0,90}\b(?:option|feature|functionality)\b"
        r".{0,80}\b(?:never (?:existed|had|been available)|does not exist|from scratch)\b"
        r"|\b(scanner|printer)\b.*\b(text editor|outside|hardware|offline)\b"
        r"|\b(move|bring|migrate|transfer|import)\b.*\b(old|legacy) (?:system|data|records)\b",
        request_text(text), re.I | re.S))


def needs_investigation(text):
    """Strong incident signals warrant technical review even without a documented fix."""
    incident = re.compile(
        r"\b(deadlock|stack trace|unhandled exception|segmentation fault|"
        r"data (?:breach|leak|corruption)|unauthori[sz]ed access|"
        r"(?:production )?server (?:down|crash\w*|unavailable)|"
        r"(?:http|server error) 50[0234]|database (?:lock|timeout|crash\w*))\b",
        re.I)
    for clause in re.split(r"[.?!;\n]|\bbut\b", text.lower()):
        match = incident.search(clause)
        if not match:
            continue
        if re.search(r"\b(?:help page|documentation|example|manual mentions)\b", clause):
            continue
        if re.search(r"\b(?:no|not|without|never)\b(?:\s+\w+){0,3}\s*$", clause[:match.start()]):
            continue
        if not re.search(r"\b(?:did not occur|never happened|was ruled out)\b", clause[match.end():]):
            return True
    return False
