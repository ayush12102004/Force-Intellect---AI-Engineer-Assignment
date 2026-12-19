# ERP support assistant

This Python CLI combines BM25 keyword search with local MiniLM sentence embeddings.
It assembles answers from retrieved passages using templates and explicit decision rules.
No API key, generative LLM, hosted database or web server is required.

## Run from the repository root

Use 64-bit Python 3.11–3.13. Tested on Windows with Python 3.13.
Create and activate a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate`.
If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` for the commands below.

```sh
python -m pip install -r requirements.txt
python -m solution index --tickets data/tickets/past_tickets.json
python -m scripts.practice_inputs
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
python -m solution view --predictions predictions.jsonl --ticket-id T-20014 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-20014 --role developer --user dev_17 --assigned-to dev_17
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
```

- The first index build downloads a pinned MiniLM tokenizer and ONNX model from Hugging Face.
  Subsequent runs use the local cache. Rebuild after changing the knowledge base or encoder.
  Optional settings are in [`.env.example`](.env.example). Copy it to `.env` to override the defaults.
  An offline model directory must contain `tokenizer.json` and `onnx/model.onnx` with MiniLM-compatible inputs.
- `scripts.practice_inputs` writes only the 20 ticket inputs to `my_tickets.jsonl`.
  For new data, use one [ticket](data/schema/ticket_input.schema.json) per UTF-8 line.
  The example ID above is in the practice set. Use the actual ticket ID from your file for other inputs.
- `evaluate` runs predictions again. Latency measures per-ticket processing after model and index load,
  including validation, search, decision logic and answer construction. The console shows nearest-rank
  p95, mean, module accuracy and the share within 15 seconds. Token counts cover encoder inputs including
  special tokens. There are no generated model tokens or API charges.

<a name="22-developer-fixes-are-private-r5"></a>

## Developer access

Keep the index and raw prediction files private. They can contain technical repairs. Share the output of `view` with viewers.

The assigned developer is the only viewer who receives `technical_solution`. The CLI checks the developer role and requires a nonempty user ID that matches the ticket assignment. The caller supplies the role, user ID, and assignment. Ticket text cannot grant access.

## Verify

Run after building the index.

```sh
python -m pytest -q
python -m scripts.benchmark
python validation/validate_submission.py --submission submission/ --predictions predictions.jsonl
```

The benchmark compares single-query top results with the first final citation, then checks all
cited source IDs. A matching module ID alone cannot establish that the chosen passage is correct.
The validator checks `submission/report.md`, `submission/metrics.json`, and any predictions file you pass to it.

## Implementation map

| File | Responsibility |
| --- | --- |
| [retrieval.py](solution/retrieval.py) and [encoder.py](solution/encoder.py) | Index historical support cases and module passages, combine rankings and re-rank candidates |
| [domain.py](solution/domain.py) and [reasoning.py](solution/reasoning.py) | Validate input, detect scope, clarity and conflicts, check evidence for individual issues |
| [pipeline.py](solution/pipeline.py) | Compose public and private responses, attach citations, measure each ticket and handle failures |
| [security.py](solution/security.py) | Select the fields allowed for each viewer |
| [evaluation.py](solution/evaluation.py) | Calculate the required metrics |

The scores are heuristic. Unfamiliar terminology, implicit negation and multi-issue requests can still
produce incorrect matches. The knowledge base is trusted and must be reviewed before adding new sources.
Search uses in-memory BM25 and exact vector similarity. Memory use grows with the indexed corpus.
