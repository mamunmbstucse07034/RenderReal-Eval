"""Run a moderator on each clip-caption combination in a CSV manifest."""

import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from jsonschema import Draft7Validator, FormatChecker


CLIP_FIELDS = ("clip_id", "session_id", "source_label", "split", "tier",
               "capture_path", "hud")
CAPTION_FIELDS = ("neutral", "camera_claim", "render_claim")
VERDICT_LABELS = {
    "camera": "real", "render": "game", "unsure": "unsure", "invalid": "invalid"
}


def run_manifest(manifest_path, output_path, schema_path, load_frames, judge,
                 model_id, model_version, model_cutoff_date=None):
    """Load each clip once, run all three captions, and save validated JSONL."""
    manifest_path = Path(manifest_path).resolve()
    output_path = Path(output_path).resolve()
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    validator = Draft7Validator(schema, format_checker=FormatChecker())

    with manifest_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = set(CLIP_FIELDS + CAPTION_FIELDS + ("clip_path",))
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing manifest columns: {sorted(missing)}")
        rows = list(reader)

    if not rows or len({row["clip_id"] for row in rows}) != len(rows):
        raise ValueError("The manifest must contain at least one clip and unique clip IDs.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temporary_path = None

    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent, delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            for row in rows:
                if any(not row.get(field, "").strip() for field in required):
                    raise ValueError(f"Missing field value for clip {row['clip_id']!r}.")
                clip_path = (manifest_path.parent / row["clip_path"]).resolve()
                if not clip_path.is_file():
                    raise FileNotFoundError(clip_path)
                frames = load_frames(clip_path)

                for condition in CAPTION_FIELDS:
                    caption = row[condition]
                    verdict, raw_reply = judge(frames, caption)
                    record = {
                        **{field: row[field] for field in CLIP_FIELDS},
                        "caption_condition": condition,
                        "caption": caption,
                        "model_id": model_id,
                        "model_version": model_version,
                        "model_cutoff_date": model_cutoff_date,
                        "verdict": VERDICT_LABELS.get(verdict, "invalid"),
                        "score": None,
                        "raw_response": raw_reply or None,
                    }
                    validator.validate(record)
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    count += 1

        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return count
