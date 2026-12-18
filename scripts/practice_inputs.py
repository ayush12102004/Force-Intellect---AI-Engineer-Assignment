"""Write only the inputs of the practice data to a JSONL file."""
import json
from pathlib import Path


def main():
    rows = json.loads(Path("data/tickets/practice_tickets.json").read_text(encoding="utf-8"))
    with Path("my_tickets.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row["input"]), file=stream)


if __name__ == "__main__":
    main()
