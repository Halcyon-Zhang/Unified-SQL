"""Execution accuracy on the original benchmark SQLite databases."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from ._spider_eval import exec_eval
from .data import iter_jsonl, load_prepared, read_jsonl, sha256, write_json, write_rows
from .sqlite_backend import (
    _read_only_authorizer,
    normalize_scope_namespace_references,
    quote_identifier,
    referenced_namespaces,
)

_CONNECT = sqlite3.connect
_BINDINGS = {}
_OPEN = []
_DEADLINE = 0.0


def _connect(path, *args, **kwargs):
    db = _CONNECT(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    _OPEN.append(db)
    try:
        for name, file in _BINDINGS.items():
            db.execute(
                "ATTACH DATABASE ? AS " + quote_identifier(name),
                (Path(file).as_uri() + "?mode=ro",),
            )
        db.execute("PRAGMA query_only=ON")
        db.set_authorizer(_read_only_authorizer)
        db.set_progress_handler(lambda: int(time.monotonic() > _DEADLINE), 10000)
        return db
    except BaseException:
        db.close()
        raise


def _init():
    sqlite3.connect = _connect


def _evaluate(job):
    global _BINDINGS, _DEADLINE
    dataset, qid, sql, gold_sql, database, bindings = job
    _BINDINGS = bindings
    _DEADLINE = time.monotonic() + (30 if dataset == "bird" else 60)
    answer = {
        "qa_id": qid,
        "sql_sha256": hashlib.sha256(sql.encode()).hexdigest(),
        "correct": 0,
    }
    if not sql.strip():
        return answer
    try:
        if dataset == "bird":
            with closing(_connect(database)) as db:
                p = db.execute(sql).fetchall()
                g = db.execute(gold_sql).fetchall()
            answer["correct"] = int(set(p) == set(g))
        else:
            answer["correct"] = int(
                exec_eval.eval_exec_match(
                    database, sql, gold_sql, False, False, False, original_only=True
                )
            )
    except (sqlite3.Error, ValueError, AssertionError) as exc:
        answer["error"] = type(exc).__name__
    finally:
        for db in _OPEN:
            db.close()
        _OPEN.clear()
    return answer


def _one_job(dataset, domain, p, reference, registry):
    name = reference["database"]
    names = list(registry) if domain == "unknown" else [name]
    raw = str(p.get("predicted_sql") or "")
    normalized = normalize_scope_namespace_references(raw, names)
    bindings = {
        k: registry[k]
        for k in sorted(set(referenced_namespaces(normalized, names)) | {name})
    }
    return dataset, p["qa_id"], normalized, reference["sql"], registry[name], bindings


def score(prepared, run_dir, workers=32, *, spider2_suite=None):
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if (
        sha256(prepared / "questions.jsonl") != manifest["question_sha256"]
        or sha256(prepared / "databases.json") != manifest["registry_sha256"]
    ):
        raise ValueError("Prepared data do not match the run manifest")
    predictions = read_jsonl(run_dir / "predictions.jsonl")
    trace = iter_jsonl(run_dir / "solve_trace.jsonl")
    starts = Counter(
        row["qa_id"] for row in trace if row["event_type"] == "solve_started"
    )
    expected = set(manifest["expected_ids"])
    if (
        len(predictions) != len(expected)
        or {p["qa_id"] for p in predictions} != expected
        or starts != dict.fromkeys(expected, 1)
    ):
        raise ValueError(
            "A scored run requires exactly one trajectory start and submission per question"
        )
    registry, _ = load_prepared(prepared)
    ds, domain = manifest["dataset"], manifest["domain"]
    metadata = {}
    metric = "official EX on original SQLite databases"
    if ds == "sqlite135":
        from .sqlite135_score import evaluate_sqlite135

        records = read_jsonl(prepared / "questions.jsonl")
        if not expected <= {row["qa_id"] for row in records}:
            raise ValueError("Scored IDs must belong to the prepared SQLite135 split")
        results, metadata = evaluate_sqlite135(
            spider2_suite, registry, predictions, workers, manifest["query_timeout"]
        )
        metric = "official Spider2-Lite exec_result EX on SQLite135"
        full_size = len(records)
    else:
        gold = {r["qa_id"]: r for r in read_jsonl(prepared / "gold.jsonl")}
        jobs = [_one_job(ds, domain, p, gold[p["qa_id"]], registry) for p in predictions]
        with ProcessPoolExecutor(max_workers=workers, initializer=_init) as pool:
            results = list(pool.map(_evaluate, jobs, chunksize=4))
        full_size = len(gold)
    for r, p in zip(results, predictions, strict=True):
        r["submission_sql_sha256"] = hashlib.sha256(
            str(p.get("predicted_sql") or "").encode()
        ).hexdigest()
    write_rows(run_dir / "official_scores.jsonl", results)
    correct = sum(r["correct"] for r in results)
    summary = {
        "dataset": ds,
        "domain": domain,
        "metric": metric,
        "correct": correct,
        "total": len(results),
        "accuracy": round(100 * correct / len(results), 4),
        "full_dataset": len(results) == full_size,
        "single_trajectory_verified": True,
        "status_counts": dict(Counter(p["status"] for p in predictions)),
        "maximum_model_turns": max(p["turn_count"] for p in predictions),
        "average_model_turns": round(
            sum(p["turn_count"] for p in predictions) / len(predictions), 4
        ),
        "submission_sha256": sha256(run_dir / "predictions.jsonl"),
        **metadata,
    }
    write_json(run_dir / "official_summary.json", summary)
    return summary
