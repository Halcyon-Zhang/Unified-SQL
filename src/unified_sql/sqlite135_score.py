"""Execute submissions locally and compare them with the upstream Spider2 scorer."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import pandas as pd

from .data import sha256
from .scope import ScopePolicy
from .sqlite_backend import (
    SQLiteScopeBackend,
    ensure_read_only_sql,
    normalize_scope_namespace_references,
)


def evaluate_sqlite135(suite, databases, predictions, workers, timeout):
    if suite is None:
        raise ValueError("SQLite135 scoring requires --spider2-suite")
    # The upstream evaluator redirects stdout/stderr to a working-directory
    # log on import. Keep those effects in a temporary scoring process.
    request = [str(suite.resolve()), databases, predictions, workers, timeout]
    with TemporaryDirectory(prefix="unified-spider2-eval-") as directory:
        subprocess.run(
            [sys.executable, "-m", __name__],
            input=json.dumps(request),
            text=True,
            cwd=directory,
            check=True,
        )
        return json.loads(
            (Path(directory) / "scores.json").read_text(encoding="utf-8")
        )


def _evaluate_sqlite135(suite, databases, predictions, workers, timeout):
    script = suite / "evaluate.py"
    spec = importlib.util.spec_from_file_location("_spider2_official", script.resolve())
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    standards_path = suite / "gold" / "spider2lite_eval.jsonl"
    standards = evaluator.load_jsonl_to_dict(standards_path)
    gold_dir = suite / "gold" / "exec_result"
    gold_hashes = {}
    for prediction in predictions:
        qid = prediction["qa_id"]
        if qid not in standards:
            raise ValueError(f"Missing Spider2 comparison metadata for {qid}")
        gold_paths, _ = evaluator.resolve_gold_paths(qid, gold_dir)
        if not gold_paths:
            raise ValueError(f"Missing Spider2 reference CSV for {qid}")
        gold_hashes[qid] = {path.name: sha256(path) for path in gold_paths}

    # Known and unknown runs see the same lake; scoring preserves the query's
    # binding without attaching the reference database as a hidden default.
    scope = ScopePolicy(
        scope_id="sqlite135_score",
        mode="cross_db",
        engine="sqlite",
        databases=databases,
        min_databases=1,
        max_databases=min(4, len(databases)),
        min_tables=1,
    )
    backend = SQLiteScopeBackend(scope)

    with TemporaryDirectory(prefix="unified-sqlite135-") as directory:
        def evaluate(prediction):
            qid = prediction["qa_id"]
            raw = str(prediction.get("predicted_sql") or "")
            row = {
                "qa_id": qid,
                "correct": 0,
                "executed": False,
                "sql_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                "reference_sha256": gold_hashes[qid],
            }
            if not raw.strip():
                return row
            path = Path(directory) / f"{qid}.csv"
            try:
                sql = ensure_read_only_sql(
                    normalize_scope_namespace_references(raw, databases)
                )
                with backend.query_connection(sql) as connection, path.open(
                    "w", encoding="utf-8", newline=""
                ) as output:
                    deadline = time.monotonic() + timeout
                    connection.set_progress_handler(
                        lambda: int(time.monotonic() >= deadline), 10_000
                    )
                    try:
                        for index, chunk in enumerate(
                            pd.read_sql_query(sql, connection, chunksize=500)
                        ):
                            chunk.to_csv(output, header=index == 0, index=False)
                    finally:
                        connection.set_progress_handler(None, 0)
            except (pd.errors.DatabaseError, sqlite3.Error, ValueError) as exc:
                row["error"] = str(exc)
                return row
            row["executed"] = True
            result = evaluator.evaluate_single_exec_result_instance(
                qid, standards, directory, gold_dir
            )
            row["correct"] = int(result["score"])
            if result["error_info"]:
                row["error"] = result["error_info"]
            return row

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(evaluate, predictions))
    return results, {
        "evaluator_sha256": sha256(script),
        "comparison_metadata_sha256": sha256(standards_path),
        "executed": sum(row["executed"] for row in results),
    }


if __name__ == "__main__":
    suite, databases, predictions, workers, timeout = json.load(sys.stdin)
    results = _evaluate_sqlite135(Path(suite), databases, predictions, workers, timeout)
    Path("scores.json").write_text(json.dumps(results), encoding="utf-8")
