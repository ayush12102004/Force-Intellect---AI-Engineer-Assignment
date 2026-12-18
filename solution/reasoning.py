"""Explicit decisions about completeness, conflicting retrievals and abstention."""
import re
from dataclasses import dataclass, field

from .domain import codes
from .retrieval import Hit, tokens

# Ask for diagnostic evidence, never personal credentials.
DIAGNOSTICS = [
    (r"training|workshop", ["topic", "number of attendees"]),
    (r"attendance|clock|leave|time ?sheet", ["employee reference and month", "attendance records and upload history", "attendance and payroll approval status"]),
    (r"surplus|excess|receipt|extra goods", ["ordered and received quantities", "quantity the buyer agreed to accept"]),
    (r"supplier|vendor|catalogue", ["supplier file and rejected part", "intended item and purchase unit"]),
    (r"bank.*(?:upload|import)|(?:upload|import).*bank", ["redacted file sample", "saved upload profile"]),
    (r"rate|price", ["customer and item", "order date and price list", "expected price"]),
    (r"payroll|salary|payslip", ["employee reference", "pay period and approval status"]),
    (r"bill|payment|statement", ["document reference", "date, status and filters"]),
    (r"\b(?:inventory|stock|stores?|batch)\b", ["item and store", "dated movement history"]),
    (r"order", ["order reference", "current order status and approval history"]),
]
GAPS = re.compile(
    r"\b(?:don'?t|do not|doesn'?t|cannot|can'?t) (?:have|know|remember|provide|share|recall|find out)\b"
    r"|\b(?:no|without|missing|lack\w*) (?:a |the )?(?:sample|example|details|screenshot|logs|information|context)\b"
    r"|\b(?:not sure (?:which|what|where|if|whether)|still deciding|hasn'?t decided|unsure|details unknown|no idea)\b",
    re.I)
GENERIC = set("system app page software broken error problem issue working work fix wrong urgent "
              "nothing again help check please something failing fails failed today stuck sort "
              "open anything login unable access pls asap crash respond figure number incorrect "
              "result data detail screen".split())
CONFIRMED = re.compile(
    r"\b(?:already (?:appear|show)\w*|is correct|has been approved|"
    r"shows? (?:the )?(?:right|correct|expected)|shows? (?:a )?single)\b", re.I)
STOCK_CONTEXT = {"inventory", "stock", "quantity", "total", "count"}


def vague_stock_request(terms):
    """Detect requests that mention stock without describing a specific symptom."""
    context = terms - {"look", "seem", "off"}
    return bool(context) and context <= STOCK_CONTEXT


def clarity(text, questions=()):
    lower = text.lower().replace("’", "'")
    informative = set(tokens(lower)) - GENERIC
    vague_stock = vague_stock_request(informative)
    sparse = vague_stock or len(informative) < 2 or (len(informative) < 3 and bool(codes(text)))
    missing = list(questions)
    rewrite = None
    if missing or sparse or GAPS.search(lower):
        for pattern, fields in DIAGNOSTICS:
            if re.search(pattern, lower, re.S):
                missing.extend(fields)
                break
        if sparse or not missing:
            missing.extend(["affected screen and action", "expected and actual result"])
            if not codes(text):
                missing.append("exact error message, if any")
        missing = list(dict.fromkeys(missing))
        rewrite = "I was trying to [action]. Instead of [expected result], I saw [symptom]. " + " ".join(
            f"[{field}]." for field in missing)
    return {"is_clear": not missing, "missing_information": missing, "suggested_rewrite": rewrite}


def queries(ticket):
    """Keep the whole ticket for context and search individual clauses for secondary issues."""
    text = ticket.text
    body = ticket.description + "\n" + (ticket.attachments_text or "")
    parts = re.split(r"(?<=[.?!;])\s+|\n+|\s+and\s+", body, flags=re.I)
    clauses = [part for part in parts if len(set(tokens(part)) - GENERIC) >= 2
               and not re.match(r"no\b.*\byet\b", part, re.I) and not GAPS.search(part)
               and not CONFIRMED.search(part)]
    return list(dict.fromkeys([text, *clauses]))[:9]


def disposition(text):
    """Excess receipts require buyer intent. The same error can precede opposite actions."""
    text = text.lower()
    if re.search(r"\b(refus\w*|reject\w*|return\w*|sen[dt] (?:\w+ ){0,3}(?:away|back)|not accept|declin\w*)\b", text):
        return -1
    if re.search(r"\b(accept\w*|keep|retain)\b", text):
        return 1
    return 0


def sufficient(hit, intent):
    if hit.exact:
        return True
    if hit.score >= 0.57 and (len(hit.common) >= 2 or hit.cosine >= 0.72):
        return True
    if len(hit.common) >= 6 and hit.score >= 0.53:
        return True
    if hit.doc.is_note and len(hit.common) >= 2:
        safety_match = "expiry" in hit.common and hit.score >= 0.45
        rejected_extra = "extra" in hit.doc.guidance and intent < 0 and hit.score >= 0.50
        return safety_match or rejected_extra
    return False


@dataclass
class Evidence:
    hits: list[Hit] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    technical_review: bool = False
    unresolved: bool = False


def conflicting_sources(search, text, errors, evidence):
    """Resolve shared codes once per ticket. A later fragment cannot override a conflict."""
    blocked = set()
    for code in sorted(errors):
        sources = [search.docs[i] for i in search.by_code.get(code, ())]
        if len({(doc.cause, doc.private) for doc in sources}) < 2:
            continue
        causes = " ".join(doc.cause.lower() for doc in sources)
        if "password" in causes and "service" in causes:
            question = "whether the portal password changed and whether the login service is running"
            stopped = re.search(r"service (?:is |has |shows )?(?:stopped|down|unavailable)", text)
            changed = re.search(r"(?:changed|switched|reset|old|updated).{0,30}password|password.{0,25}(?:old|changed|reset)", text)
            matches = [d for d in sources if (stopped and "service" in d.cause.lower())
                       or (changed and "password" in d.cause.lower())]
        elif "stock" in causes and "posting" in causes:
            question = "whether another stock job is running and whether the previous repair is installed"
            job = re.search(r"stock (?:posting )?(?:job|task) (?:is |still )*running", text)
            database = re.search(r"database (?:task|lock|session)|blocking session", text)
            matches = [d for d in sources if (job and "posting" in d.cause.lower())
                       or (database and "database" in d.cause.lower())]
        else:
            question = "checks already performed and their results"
            matches = []
        if len({(doc.cause, doc.private) for doc in matches}) != 1:
            evidence.questions.append(question)
            evidence.technical_review |= all(d.private for d in sources)
            blocked.update(d.id for d in sources)
        else:
            blocked.update(d.id for d in sources if d not in matches)
    return blocked


def compatible(doc, text, part):
    """Check the symptom or prerequisite before considering similarity to the action."""
    symptom = doc.text.partition(":")[0].lower()
    # A shared object (invoice, payslip, etc.) is insufficient when the reported
    # failure is specific. Check the symptom, not just words in the resolution.
    if re.search(r"\b(?:duplicate\w*|twice|doubled?)\b", part, re.I):
        if not re.search(r"\b(?:duplicate\w*|twice|doubled?|two|repeat\w*|retry)\b", symptom):
            return False
    if re.search(r"\b(?:wrong|incorrect)\b.{0,25}\brecipient\b", part, re.I):
        if not re.search(r"\b(?:recipient|contact|address|e-?mail)\b", symptom):
            return False
    if doc.is_note and ":" not in doc.text:
        # A general module description alone gives no actionable answer.
        if not re.search(r"\b(?:ask|check|follow|approve|wait|confirm|review|select|use)\b", symptom):
            return False
    if "label" in symptom and "small" in symptom:
        return bool(re.search(r"\b(?:tiny|small|font|letter\w*|enlarge|bigger|larger|readable)\b", text))
    if "packing" in symptom and "copy" in symptom:
        for clause in re.split(r"[.?!;\n]|\bbut\b", text):
            if re.search(r"\b(?:already|correct|appears? only)\b", clause):
                continue
            target = re.search(r"\b(customer|picking|warehouse)(?:'s)? (?:copy|list|slip)\b", clause)
            if target:
                return ("customer" if target[1] == "customer" else "picking") in symptom
        return False
    if "typed wrong" in symptom and re.search(r"\b(?:date|day) (?:is correct|matches|is right)\b", text):
        return False
    if "payment day" in symptom and not re.search(r"\bbank\b", text):
        return False
    if "service" in doc.cause.lower() and "stopped" in doc.cause.lower():
        return not re.search(r"service.{0,20}\b(?:not stopped|running|online|healthy)\b", text)
    return True


def select(search, ticket):
    if vague_stock_request(set(tokens(ticket.text)) - GENERIC):
        return Evidence(), 0
    parts = queries(ticket)
    rows, count = search.search(parts)
    errors = codes(ticket.text)
    unknown = errors - search.known_codes
    intent = disposition(ticket.text)
    text = ticket.text.lower()
    evidence = Evidence(unresolved=bool(unknown))
    blocked = conflicting_sources(search, text, errors, evidence)
    selected = evidence.hits
    approved = re.search(r"\b(?:pay|payroll|pay run) (?:has |already |been |is |was )*approved\b", text)
    for i, (part, row) in enumerate(zip(parts, rows)):
        part_codes = codes(part)
        if part_codes & unknown:
            continue
        if part_codes and all(search.docs[j].id in blocked for code in part_codes
                              for j in search.by_code[code]):
            continue
        candidates = []
        for h in row:
            doc = h.doc
            if doc.id in blocked:
                continue
            if approved and "unapproved" in doc.guidance.lower():
                if h.exact:
                    evidence.technical_review |= doc.private
                    evidence.unresolved = True
                continue
            if doc.errors and part_codes and not h.exact:
                continue
            if "extra" in doc.guidance.lower() or "extra" in doc.cause.lower():
                if doc.module == "procurement" and intent != disposition(doc.guidance):
                    if h.exact and not intent:
                        evidence.questions.append("quantity the buyer agreed to accept")
                    continue
            if sufficient(h, intent) and compatible(doc, text, part):
                candidates.append(h)
        if not candidates:
            if i and re.search(r"^(also|separately|another issue)\b", part, re.I):
                evidence.unresolved = True
            continue
        best = candidates[0]
        if i:
            if any(best.doc == prev.doc for prev in selected):
                continue
            if any(set(best.doc.errors).intersection(prev.doc.errors) for prev in selected):
                continue
            # Secondary fixes must introduce independent evidence, not just repeat a noun.
            new_terms = best.common - set().union(*(prev.common for prev in selected))
            if not best.exact and (len(new_terms) < 2 or
                    (best.score < 0.65 and len(best.common) < 5)):
                continue
        selected.append(best)
    return evidence, count


def confidence(hits, clear):
    """A conservative evidence score, not a calibrated probability."""
    if not hits:
        return 0.05
    weakest = min(h.score for h in hits)
    if not clear:
        return round(min(0.49, weakest * 0.6), 4)
    return round(min(0.98, weakest), 4)
