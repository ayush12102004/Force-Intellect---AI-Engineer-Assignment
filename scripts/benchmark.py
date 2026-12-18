"""Compare the first retrieval result, separately from the final citation set."""
import json
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from solution.domain import Ticket
from solution.pipeline import Assistant
from solution.retrieval import Search, tokens


def main():
    load_dotenv(Path(".env"))
    search = Search()
    assistant = Assistant(search)
    rows = json.loads(Path("data/tickets/practice_tickets.json").read_text(encoding="utf-8"))
    methods = {"BM25": 0, "MiniLM": 0, "Hybrid before checks": 0, "First final citation": 0}
    eligible = covered = cited = correct = expected = abstentions = unsupported = 0
    for row in rows:
        ticket = Ticket(**row["input"])
        gold = set(row["gold"]["relevant_source_ids"])
        output = assistant.predict(row["input"])
        sources = [c["id"] for c in output["citations"]]
        cited += len(sources)
        correct += len(gold.intersection(sources))
        expected += len(gold)
        if not gold:
            if row["gold"]["solvable_by_ai"]:
                unsupported += 1
                abstentions += int(not sources)
            continue
        eligible += 1
        covered += int(gold.issubset(sources))
        sparse = search.bm25.get_scores(sorted(set(tokens(ticket.text))))
        vector, _ = search.encoder.encode([ticket.text])
        dense = search.vectors @ vector[0]
        methods["BM25"] += int(search.docs[np.argmax(sparse)].id in gold)
        methods["MiniLM"] += int(search.docs[np.argmax(dense)].id in gold)
        methods["Hybrid before checks"] += int(search.rank(ticket.text, dense)[0].doc.id in gold)
        methods["First final citation"] += int(bool(sources) and sources[0] in gold)
    for name, hits in methods.items():
        print(f"{name} top-1 hits {hits}/{eligible}")
    print(f"All expected sources retrieved on {covered}/{eligible} eligible tickets")
    print(f"Correct citations {correct}/{cited}, expected sources recovered {correct}/{expected}")
    print(f"No citation on {abstentions}/{unsupported} unsupported support requests")


if __name__ == "__main__":
    main()
