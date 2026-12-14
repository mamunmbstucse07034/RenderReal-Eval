"""Validate clip records and reproduce the RenderReal-Eval results."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


def validate_records(records_path):
    from jsonschema import Draft7Validator, FormatChecker

    schema_path = PROJECT_DIR / "schemas" / "clip_record.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft7Validator.check_schema(schema)
    validator = Draft7Validator(schema, format_checker=FormatChecker())

    count = 0
    with records_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit(f"line {line_number}: {error.msg}") from error

            error = next(validator.iter_errors(record), None)
            if error is not None:
                field = ".".join(str(part) for part in error.absolute_path)
                location = f" ({field})" if field else ""
                raise SystemExit(f"line {line_number}{location}: {error.message}")

            count += 1

    if count == 0:
        raise SystemExit("The JSONL file contains no records.")
    print(f"Validated {count} records.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="Validate a clip-record JSONL file.")
    validate.add_argument("records", type=Path)
    commands.add_parser("reproduce", help="Run the Section 3 tests and simulations.")

    args = parser.parse_args()
    if args.command == "validate":
        validate_records(args.records)
    else:
        subprocess.run(
            [sys.executable, str(PROJECT_DIR / "make_all.py")],
            cwd=PROJECT_DIR,
            check=True,
        )


if __name__ == "__main__":
    main()
