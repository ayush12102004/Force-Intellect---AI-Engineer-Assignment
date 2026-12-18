"""Command-line interface for the four assessment commands."""
import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from .evaluation import evaluate
from .security import ROLES, view


def parser():
    app = argparse.ArgumentParser(prog="python -m solution")
    commands = app.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Encode past tickets and module notes")
    index.add_argument("--tickets", type=Path, required=True)
    predict = commands.add_parser("predict", help="Read tickets from JSONL and write internal predictions")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    test = commands.add_parser("evaluate", help="Compute the five required metrics")
    test.add_argument("--gold", type=Path, required=True)
    test.add_argument("--out", type=Path, required=True)
    show = commands.add_parser("view", help="Show an authorized projection of a prediction")
    show.add_argument("--predictions", type=Path, required=True)
    show.add_argument("--ticket-id", required=True)
    show.add_argument("--role", required=True, choices=ROLES)
    show.add_argument("--user")
    show.add_argument("--assigned-to")
    return app


def predict_file(assistant, source, output):
    if source.resolve() == output.resolve():
        raise ValueError("Input and output paths must differ")
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8-sig") as src, output.open("w", encoding="utf-8") as dst:
        for line in src:
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                raw = None
            print(json.dumps(assistant.predict(raw)), file=dst)


def run(args):
    if args.command == "view":
        with args.predictions.open(encoding="utf-8-sig") as src:
            for line in src:
                item = json.loads(line)
                if item["ticket_id"] == args.ticket_id:
                    print(json.dumps(view(item, args.role, args.user, args.assigned_to), indent=2))
                    return
        raise ValueError("Ticket not found")

    from .pipeline import Assistant
    from .retrieval import INDEX, Search, build

    if args.command == "index":
        print(f"Indexed {build(args.tickets)} passages in {INDEX}")
        return
    if not INDEX.exists():
        raise ValueError("Run python -m solution index --tickets data/tickets/past_tickets.json first")
    assistant = Assistant(Search())
    if args.command == "predict":
        predict_file(assistant, args.input, args.output)
    else:
        if args.gold.resolve() == args.out.resolve():
            raise ValueError("Gold and output paths must differ")
        evaluate(assistant, args.gold, args.out, os.getenv("CANDIDATE_NAME", "Ayush Kumar Parganiha"))


def main():
    load_dotenv(Path(".env"))
    app = parser()
    try:
        run(app.parse_args())
    except (OSError, ValueError, KeyError) as exc:
        app.error(str(exc))


if __name__ == "__main__":
    main()
