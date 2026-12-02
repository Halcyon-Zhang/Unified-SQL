"""Benchmark ingestion. Reference SQL is written to a separate score-only file."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3

from .knowledge import bird_annotations, spider1_annotations


def iter_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path):
    return list(iter_jsonl(path))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def database_path(root, name):
    if (
        not name
        or Path(name).name != name
        or "/" in name
        or "\\" in name
        or name in (".", "..")
    ):
        raise ValueError("Invalid database identifier")
    for suffix in (".sqlite", ".db"):
        for candidate in (root / name / (name + suffix), root / (name + suffix)):
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(
        f"Missing database {name!r} in the specified database directory"
    )


def sqlite_structure(path):
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        names = [
            name
            for (name,) in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        return {
            name: [
                row[0]
                for row in db.execute("SELECT name FROM pragma_table_info(?)", (name,))
            ]
            for name in names
        }


def prepare_sqlite135(questions, databases, output, documents):
    original = [
        row
        for row in iter_jsonl(questions)
        if re.fullmatch(r"local[0-9]+", row["instance_id"])
    ]
    ids = {row["instance_id"] for row in original}
    if len(original) != 135 or len(ids) != 135:
        raise ValueError("Expected 135 unique local questions from Spider2-Lite")
    records, paths = [], {}
    for row in original:
        name = row["db"]
        if name not in paths:
            paths[name] = database_path(databases, name)
        context = ""
        document = row.get("external_knowledge")
        if document:
            if documents is None:
                raise ValueError("Specify --documents for Spider2-Lite reference documents")
            if Path(document).name != document:
                raise ValueError(f"Invalid document name for {row['instance_id']}")
            context = (documents / document).read_text(encoding="utf-8")
        if not row["question"].strip():
            raise ValueError(f"Missing question for {row['instance_id']}")
        records.append(
            {
                "qa_id": row["instance_id"],
                "question": row["question"],
                "external_context": context,
                "database": name,
            }
        )

    if len(paths) != 30:
        raise ValueError("Expected 30 databases in the Spider2-Lite SQLite split")
    output.mkdir(parents=True, exist_ok=True)
    annotations = "sqlite_schema.json"
    write_json(output / annotations, {"tables": {}})
    registry = {
        name: {
            "file": os.path.relpath(path, output.resolve()),
            "annotations": annotations,
        }
        for name, path in paths.items()
    }
    write_rows(output / "questions.jsonl", records)
    write_json(output / "databases.json", registry)
    summary = {
        "dataset": "sqlite135",
        "questions": len(records),
        "databases": len(registry),
        "question_source_sha256": sha256(questions),
        "evidence": "official",
    }
    write_json(output / "manifest.json", summary)
    return summary


def prepare(
    dataset, questions, databases, output, *, tables=None, descriptions=None, documents=None
):
    if dataset == "sqlite135":
        return prepare_sqlite135(questions, databases, output, documents)
    with questions.open(encoding="utf-8-sig") as file:
        original = json.load(file)
    if not isinstance(original, list) or not original:
        raise ValueError("Expected a nonempty benchmark JSON list")
    if dataset == "spider1" and tables is None:
        raise ValueError("Specify the official test_tables.json for Spider1")
    definitions = (
        {entry["db_id"]: entry for entry in json.loads(tables.read_text())}
        if tables
        else {}
    )
    output.mkdir(parents=True, exist_ok=True)
    knowledge = output / "knowledge"
    knowledge.mkdir(exist_ok=True)
    records, gold, registry = [], [], {}
    for i, row in enumerate(original):
        name = row["db_id"]
        if name not in registry:
            path = database_path(databases, name)
            schema = sqlite_structure(path)
            if dataset == "bird":
                directory = (descriptions or databases) / name / "database_description"
                if not directory.is_dir():
                    raise FileNotFoundError(
                        f"Missing BIRD database_description for {name!r}"
                    )
                annotations = bird_annotations(directory, schema)
            else:
                if name not in definitions:
                    raise ValueError(f"Missing Spider1 schema entry for {name!r}")
                annotations = spider1_annotations(definitions[name], schema)
            annotation = knowledge / (name + ".json")
            write_json(annotation, annotations)
            registry[name] = {
                "file": os.path.relpath(path, output.resolve()),
                "annotations": str(annotation.relative_to(output)),
            }
        qid = str(i)
        question = str(row["question"])
        context = str(row.get("evidence") or "").strip() if dataset == "bird" else ""
        sql = str(row["SQL" if dataset == "bird" else "query"])
        if not question.strip() or not sql.strip():
            raise ValueError(f"Missing question or reference at row {i}")
        records.append(
            {
                "qa_id": qid,
                "question": question,
                "external_context": context,
                "database": name,
            }
        )
        gold.append({"qa_id": qid, "database": name, "sql": sql})
    write_rows(output / "questions.jsonl", records)
    write_rows(output / "gold.jsonl", gold)
    write_json(output / "databases.json", registry)
    summary = {
        "dataset": dataset,
        "questions": len(records),
        "databases": len(registry),
        "question_source_sha256": sha256(questions),
        "evidence": "official" if dataset == "bird" else "none",
    }
    write_json(output / "manifest.json", summary)
    return summary


def load_prepared(path):
    registry = json.loads((path / "databases.json").read_text())
    databases = {
        name: str((path / value["file"]).resolve()) for name, value in registry.items()
    }
    knowledge = {
        name: str((path / value["annotations"]).resolve())
        for name, value in registry.items()
    }
    for file in (*databases.values(), *knowledge.values()):
        if not Path(file).is_file():
            raise FileNotFoundError(
                "Prepared input references a missing database or annotation"
            )
    return databases, knowledge
