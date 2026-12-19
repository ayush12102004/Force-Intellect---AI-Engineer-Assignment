---
candidate_name: "Ayush Kumar Parganiha"
github_repo: "https://github.com/ayush12102004/Force-Intellect---AI-Engineer-Assignment"
llm_models: ["none"]
embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
retrieval: "BM25 and MiniLM embeddings with reciprocal-rank fusion, error-code matching and evidence checks"
storage: ["JSON ticket files and text module notes", "NumPy index at index/support.npz"]
extensions_built: []
avg_cost_usd_per_ticket: 0.0
p95_latency_seconds: 0.027995
---

# Report

## 1. Summary

I built a local ERP support assistant that checks incoming tickets, finds related resolved cases and module guidance, then gives cited steps or asks for missing information. Its strongest part is combining keyword and semantic search with evidence checks and a separate privacy path for developer fixes. In my run on the 20 practice tickets, all four scored quality metrics were 1.0, with an average model cost of $0.

## 2. Architecture

```mermaid
flowchart LR
  KB["Past tickets + module notes"] --> B["index: encode source passages"]
  B --> IX["Local NPZ documents + vectors"]
  T["Ticket JSONL"] --> V{"Input validates?"}
  V -- no --> M["Manual fallback"]
  V -- yes --> O{"Out of scope?"}
  O -- yes --> M
  O -- no --> Q["Whole-ticket + clause queries"]
  IX --> R["Load vectors + build in-memory BM25"]
  Q --> H["Hybrid BM25 + MiniLM + error-code matching"]
  R --> H
  H --> E["Evidence, clarity + conflict checks"]
  E --> A["Template answer + citations + optional private fix"]
  M --> P["Prediction JSONL"]
  A --> P
  P --> D["Role and assignment check"]
```

1. T-20006 enters through the CLI; the ticket schema is validated and its text is assembled for search.
2. The request is in scope, so hybrid retrieval finds `MOD-FINANCE`. In the evaluation run, that was the citation.
3. Clarity checks find enough detail. The module note says to turn on “Show cancelled” for review and warns that cancelled payments are not paid money.
4. The system returns that guidance with its citation. The viewer projection shows the allowed fields; no developer repair is involved here.

I chose an evidence-first flow over answering directly from ticket text so the suggested action stays grounded in the local support material.

## 3. How it decides

- **R1 — Can AI handle it?** `domain.py` uses rules to route requests such as training, new features, hardware and licence quotes to manual handling. Other support issues are attempted even when the knowledge base has no answer; in that case, the response asks for evidence instead of inventing a fix.
- **R2 — Is it clear?** `reasoning.py` checks for sparse descriptions, missing details and uncertainty language, then asks for issue-specific information. It adds questions raised by conflicting evidence and provides a suggested rewrite when the ticket is unclear.
- **R4 — Does it need a developer?** Strong incident signals, such as a database deadlock, or a restricted technical source can trigger technical review. The customer-facing answer is kept separate from `technical_solution`.
- **R5 — Who sees what?** `security.py` returns the developer fix only when the viewer role is `developer` and their non-empty user ID exactly matches `assigned_to`. Other viewers receive a safe summary or escalation status, not the repair steps.

## 4. Finding the right sources

At index time, the system reads resolved tickets and the five module-note files, then stores source documents and MiniLM vectors in a local NumPy archive. At runtime it builds an in-memory BM25 index. A query includes the whole ticket and, where useful, separate issue clauses. BM25 and vector rankings are fused; exact error-code matches are also considered, and a shortlist is reranked using similarity, shared terms and evidence checks.

I chose this hybrid approach over keyword-only search because ticket wording can differ from the documented wording, while exact error codes still provide a strong signal. For T-20002, the run cited T-10038 for serial numbers losing their leading zeroes; for T-20006, it cited `MOD-FINANCE` for cancelled-payment review.

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| BM25 + MiniLM retrieval | Keyword search only | Handles wording variation while retaining exact-code matches | T-20002 cited T-10038 |
| Clarity and evidence checks | Always answer the top hit | Requests missing evidence and warns before applying similar-case steps | T-20001 asks for a redacted file sample and upload profile |
| Clause-level multi-issue search | One query and one source | Lets separate problems receive separate evidence and answers | T-20011 cited T-10032 and `MOD-FINANCE` |
| Role-based private projection | Put every fix in one response | Keeps the repair out of client and unassigned-developer views | T-20003: client sees escalation; assigned developer sees the fix |
| Cautious fallback for unsupported issues | Force a nearest-source answer | Avoids presenting an unrelated match as a solution | T-20018 returned no citation |

## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 1.0 |
| clarity_f1 | 1.0 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 1.0 |
| avg_cost_usd_per_ticket | 0.0 |

The evaluation run covered 20 practice tickets, achieved 100% module-classification accuracy (20/20 tickets), and measured p95 prediction latency at 0.027995 seconds on Windows with Python 3.13.7 using ONNX Runtime's CPUExecutionProvider; timing began after index and model load. I found no mismatches in the four scored quality metrics. Three low-confidence near-misses are worth reviewing:

- **T-20001 (0.49 confidence):** It asks for the missing bank-file sample and upload profile but also gives conditional import steps. I would hold those steps until the sample confirms the cause.
- **T-20005 (0.3889):** It asks for the supplier file and intended item/unit while suggesting a mapping action. I would make the buyer-confirmation condition even harder to miss.
- **T-20015 (0.3998):** It covers attendance and a bank-file date in one ticket. I would keep the two paths more clearly separated until their approval statuses are confirmed.

No extra practice tickets were added.

## 7. Limitations and next steps

The knowledge base is small and its module notes are informal. Retrieval thresholds, clarity rules and confidence scores are heuristic, not calibrated probabilities; a real support issue may have no matching source. I would next add held-out cases for mixed and unclear tickets, check confidence against those outcomes, and get support reviewers to assess whether the cited steps are safe. I treated the portal's module as a hint rather than ground truth, and treated a normal support issue as attemptable even when no documented fix exists, consistent with the data guide.
