"""Build a local, pickle-free index. Fuse sparse and dense rankings per issue."""
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .domain import classify, codes, out_of_scope
from .encoder import Encoder
from .security import restricted_guidance

INDEX = Path("index/support.npz")
STOP = set("a an the i my we our their it on in at for from into by of to us as and but or "
           "this these that those there can could should have has is was are were be been will "
           "do does did with what when where why who how please pls help need after before again "
           "here get shows show says still now already only one no not you your me us".split())
ALIASES = {
    "voided": "cancel", "cancelled": "cancel", "canceled": "cancel",
    "cartons": "carton", "boxes": "carton", "box": "carton", "pieces": "piece",
    "payslip": "slip", "payslips": "slip", "pricing": "price", "rate": "price",
    "buying": "purchase", "purchasing": "purchase", "vendor": "supplier",
    "expired": "expiry", "expire": "expiry", "use-by": "expiry",
    "twice": "duplicate", "doubled": "duplicate", "blank": "empty",
    "e-mail": "email", "day": "date", "sent": "send", "invoices": "bill", "right": "correct",
    "leaves": "leave", "shelves": "shelf", "product": "item", "numbers": "number",
    "qty": "quantity", "absent": "attendance", "invoice": "bill",
    "font": "letter", "tiny": "small", "lettering": "letter",
}


def tokens(text):
    words = re.findall(r"[a-z]+(?:-[a-z0-9]+)*", text.lower())
    return [ALIASES.get(w, w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w)
            for w in words if len(w) > 1 and w not in STOP]


@dataclass
class Document:
    id: str
    module: str
    text: str
    guidance: str
    private: bool = False
    cause: str = ""
    errors: tuple = ()

    def __post_init__(self):
        # Applies to both source types, including documents loaded from an older index.
        self.private = self.private or restricted_guidance(self.guidance)

    @property
    def is_note(self):
        return self.id.startswith("MOD-")


def documents(tickets, modules):
    seen = set()
    for row in json.loads(tickets.read_text(encoding="utf-8-sig")):
        key = row["ticket_id"]
        if key in seen:
            raise ValueError(f"Duplicate source {key}")
        seen.add(key)
        cause, answer = row["root_cause"], row["solution"]
        role = row["resolved_by_role"]
        private = role not in ("functional", "support")
        text = " ".join(filter(None, [row["subject"], row["description"], row.get("attachments_text"),
                                      cause, *row.get("error_codes", []), *row.get("config_keys", [])]))
        if out_of_scope(text) or re.search(r"project team|account manager|outside ERP|client's IT team", answer, re.I):
            continue
        module = classify(text + " " + answer, row.get("module"))
        yield Document(key, module, text, answer, private, cause, tuple(row["error_codes"]))

    for path in sorted(modules.glob("*.txt")):
        key = "MOD-" + path.stem.upper()
        restricted_section = False
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.removeprefix("- ").strip()
            if line.endswith(":"):
                restricted_section = restricted_guidance(line)
                continue
            if not line or not re.search(r"[.!?]$", line):
                continue
            yield Document(key, path.stem, line, line, private=restricted_section)


def build(tickets, target=INDEX, modules=Path("data/modules")):
    docs = list(documents(tickets, modules))
    encoder = Encoder(download=True)
    vectors, _ = encoder.encode([d.text for d in docs])
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_suffix(".tmp").open("wb") as f:
        np.savez(f, docs=json.dumps([asdict(d) for d in docs]), vectors=vectors,
                 model=encoder.name, revision=encoder.revision)
    target.with_suffix(".tmp").replace(target)
    return len(docs)


@dataclass
class Hit:
    doc: Document
    score: float
    cosine: float
    common: set
    exact: bool


def reciprocal(scores):
    rank = np.argsort(np.argsort(-scores, kind="stable"), kind="stable")
    return np.where(scores > 0, 10 / (10 + rank), 0)


class Search:
    def __init__(self, source=INDEX):
        self.encoder = Encoder()
        with np.load(source, allow_pickle=False) as data:
            if (data["model"].item(), data["revision"].item()) != (self.encoder.name, self.encoder.revision):
                raise ValueError("Embedding configuration changed. Run index again.")
            self.docs = [Document(**d) for d in json.loads(data["docs"].item())]
            self.vectors = data["vectors"]
        self.words = [tokens(d.text + (" " + d.guidance if not d.private else "")) for d in self.docs]
        self.bm25 = BM25Okapi(self.words)
        self.known_codes = {c for d in self.docs for c in d.errors}
        self.by_code = {code: set() for code in self.known_codes}
        for i, doc in enumerate(self.docs):
            for code in doc.errors:
                self.by_code[code].add(i)

    def search(self, queries):
        embeddings, count = self.encoder.encode(queries)
        dense = embeddings @ self.vectors.T
        return [self.rank(q, row) for q, row in zip(queries, dense)], count

    def rank(self, query, dense):
        words = set(tokens(query))
        sparse = self.bm25.get_scores(sorted(words))
        fused = (reciprocal(dense) + reciprocal(sparse)) / 2
        errors = codes(query)
        hits = []
        # Re-rank a bounded shortlist, always retaining exact code matches.
        limit = min(32, len(self.docs))
        candidates = set(np.argpartition(-fused, limit - 1)[:limit])
        for code in errors:
            candidates.update(self.by_code.get(code, ()))
        for i in sorted(candidates):
            doc = self.docs[i]
            common = words.intersection(self.words[i])
            coverage = len(common) / max(len(words), 1)
            exact = bool(errors.intersection(doc.errors))
            score = (0.5 * max(0, dense[i]) + 0.25 * fused[i] + 0.25 * coverage)
            # In "symptom: action" notes, matching the symptom is stronger evidence
            # than matching incidental words in the recommended action.
            if doc.is_note and ":" in doc.text:
                symptom = doc.text.split(":", 1)[0]
                terms = set(tokens(symptom))
                score += 0.08 * len(terms & words) / max(len(terms), 1)
                if re.search(r"\b(?:page|screen|record)\b.{0,24}\b(?:right|correct|current)\b", query, re.I):
                    if re.search(r"\b(?:page|screen|record)\b.{0,24}\b(?:right|correct|current)\b", symptom, re.I):
                        score += 0.20
                    elif "page" in terms:
                        score -= 0.15
            if exact:
                score = 0.65 + 0.35 * score
            hits.append(Hit(doc, round(min(1.0, float(score)), 4), float(dense[i]), common, exact))
        return sorted(hits, key=lambda h: -h.score)
