"""Benchmark runner. Each question receives a single uninterrupted agent dialogue."""

from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
import json
import os
import random
import time

from .agent import solve_fc
from .catalog_index import build_catalog_index
from .data import iter_jsonl, load_prepared, read_jsonl, sha256, write_json
from .scope import ScopePolicy
from .sqlite_backend import SQLiteScopeBackend
from .tools import FUNCTION_TOOLS, DatabaseTools, ToolPools
from .transport import Client, InferenceError


def append_row(stream, row):
    stream.write(
        json.dumps(row, ensure_ascii=False, default=str, separators=(",", ":")) + "\n"
    )


class Trace:
    def __init__(self, stream):
        self.stream = stream

    def append(self, event_type, **values):
        append_row(self.stream, {"event_type": event_type, **values})


@dataclass
class Solver:
    scope: ScopePolicy
    worker: DatabaseTools
    client: Client
    recorder: Trace
    known_database: str | None
    max_turns: int
    finalization_turns: int
    record_thinking: bool
    evidence_review: bool = True

    @property
    def open_domain(self):
        return self.known_database is None

    @property
    def model_name(self):
        return self.client.config.model

    @property
    def db_id(self):
        return self.known_database

    async def solve(self, row):
        question = {
            "qa_id": row["qa_id"],
            "question": row["question"],
            "external_context": row["external_context"],
        }
        return await solve_fc(self, question)


async def doctor(config):
    clients = [Client(endpoint, config) for endpoint in config.endpoints]
    try:
        return await asyncio.gather(*(c.doctor() for c in clients))
    finally:
        await asyncio.gather(*(c.close() for c in clients))


def _open_private(path, stack):
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    return stack.enter_context(
        os.fdopen(descriptor, "a", encoding="utf-8", buffering=1)
    )


def _unfinished(predictions, trace):
    completed = {r["qa_id"] for r in predictions}
    starts, finals = Counter(), {}
    for row in trace:
        if row["event_type"] == "solve_started":
            starts[row["qa_id"]] += 1
        elif row["event_type"] == "final_sql":
            finals[row["qa_id"]] = {k: v for k, v in row.items() if k != "event_type"}
    if any(value != 1 for value in starts.values()):
        raise ValueError("Duplicate trajectory start in the existing trace")
    return {qid: finals.get(qid) for qid in starts if qid not in completed}


def _failed(row, reason):
    return {
        "qa_id": row["qa_id"],
        "question": row["question"],
        "predicted_sql": "",
        "status": "interrupted",
        "reasoning": reason,
        "turn_count": 0,
        "tool_call_count": 0,
        "llm_usage": [],
    }


async def run(config, cells, root, *, limit=None, resume=False):
    root.mkdir(parents=True, exist_ok=True)
    jobs, checkpoints = [], {}
    pools = ToolPools(config.sqlite_workers)
    clients = [Client(endpoint, config) for endpoint in config.endpoints]
    started = time.monotonic()
    with ExitStack() as stack:
        stack.callback(pools.close)
        lock = _open_private(root / "controller.lock", stack)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for dataset, domain, prepared in cells:
                label = f"{dataset}_{domain}"
                output = root / label
                output.mkdir(exist_ok=True, mode=0o700)
                source_manifest = json.loads((prepared / "manifest.json").read_text())
                if dataset != source_manifest["dataset"]:
                    raise ValueError("Dataset does not match prepared benchmark")
                databases, knowledge = load_prepared(prepared)
                catalog = build_catalog_index(
                    databases, output / "catalog.sqlite", knowledge_paths=knowledge
                )
                scope = ScopePolicy(
                    scope_id=f"{label}_lake",
                    mode="cross_db",
                    engine="sqlite",
                    databases=databases,
                    min_databases=1,
                    max_databases=min(4, len(databases)),
                    min_tables=1,
                    metadata={
                        "catalog_index_path": str(catalog),
                        "knowledge_paths": knowledge,
                    },
                )
                service = DatabaseTools(
                    SQLiteScopeBackend(
                        scope,
                        timeout_seconds=config.query_timeout,
                        max_rows=config.retained_rows,
                    ),
                    pools,
                )
                rows = read_jsonl(prepared / "questions.jsonl")
                if limit is not None:
                    rows = random.Random(42).sample(rows, min(limit, len(rows)))
                ids = {row["qa_id"] for row in rows}
                if len(ids) != len(rows):
                    raise ValueError("Prepared questions contain duplicate IDs")
                manifest = {
                    "dataset": dataset,
                    "domain": domain,
                    "question_sha256": sha256(prepared / "questions.jsonl"),
                    "source_question_sha256": source_manifest["question_source_sha256"],
                    "registry_sha256": sha256(prepared / "databases.json"),
                    "expected_ids": [row["qa_id"] for row in rows],
                    "model": config.model,
                    "tools": [x["function"]["name"] for x in FUNCTION_TOOLS],
                    "trajectories_per_question": 1,
                    "exploration_turns": config.exploration_turns,
                    "finalization_turns": config.finalization_turns,
                    "query_timeout": config.query_timeout,
                    "max_output_tokens": config.max_output_tokens,
                    "temperature": config.temperature,
                    "top_p": config.top_p,
                    "top_k": config.top_k,
                    "thinking": True,
                    "concurrency_per_endpoint": config.concurrency_per_endpoint,
                    "endpoints": len(clients),
                    "data_evidence": source_manifest["evidence"],
                }
                p, t, m = (
                    output / "predictions.jsonl",
                    output / "solve_trace.jsonl",
                    output / "manifest.json",
                )
                if m.exists() and (not resume or json.loads(m.read_text()) != manifest):
                    raise ValueError(
                        "Existing run requires --resume and matching inputs and configuration"
                    )
                write_json(m, manifest)
                existing = read_jsonl(p) if p.is_file() else []
                completed = {str(row["qa_id"]) for row in existing}
                if len(completed) != len(existing) or not completed <= ids:
                    raise ValueError("Invalid prediction checkpoint")
                interrupted = (
                    _unfinished(existing, iter_jsonl(t)) if t.is_file() else {}
                )
                if not set(interrupted) <= ids:
                    raise ValueError("Trace checkpoint includes an unexpected question")
                preds = _open_private(p, stack)
                trace = Trace(_open_private(t, stack))
                for row in rows:
                    qid = row["qa_id"]
                    if qid in interrupted:
                        append_row(
                            preds,
                            interrupted[qid]
                            or _failed(row, "Existing trajectory was interrupted"),
                        )
                        completed.add(qid)
                checkpoints[label] = {
                    "done": len(completed),
                    "n": len(rows),
                    "output": output,
                }
                for row in rows:
                    if row["qa_id"] not in completed:
                        jobs.append((label, domain, scope, service, trace, preds, row))
            random.Random(42).shuffle(jobs)
            jobs_by_endpoint = [[] for _ in clients]
            for i, job in enumerate(jobs):
                jobs_by_endpoint[i % len(clients)].append(job)

            def status(state):
                write_json(
                    root / "status.json",
                    {
                        "state": state,
                        "elapsed_seconds": round(time.monotonic() - started, 2),
                        "cells": {
                            label: {k: v for k, v in row.items() if k != "output"}
                            for label, row in checkpoints.items()
                        },
                        "active_http_requests": [c.active for c in clients],
                        "peak_http_requests": [c.peak_active for c in clients],
                    },
                )

            async def heartbeat():
                while True:
                    status("running")
                    await asyncio.sleep(10)

            async def solve_jobs(client, items):
                pending = iter(items)

                async def work():
                    for label, domain, scope, service, trace, preds, row in pending:
                        solver = Solver(
                            scope,
                            service,
                            client,
                            trace,
                            row["database"] if domain == "known" else None,
                            config.exploration_turns,
                            config.finalization_turns,
                            config.record_thinking,
                        )
                        try:
                            result = await solver.solve(row)
                        except InferenceError as exc:
                            trace.append(
                                "inference_error", qa_id=row["qa_id"], error=str(exc)
                            )
                            result = _failed(row, str(exc))
                        append_row(preds, result)
                        checkpoints[label]["done"] += 1

                async with asyncio.TaskGroup() as workers:
                    for _ in range(min(len(items), config.concurrency_per_endpoint)):
                        workers.create_task(work())

            monitor = asyncio.create_task(heartbeat())
            try:
                async with asyncio.TaskGroup() as group:
                    for client, items in zip(clients, jobs_by_endpoint, strict=True):
                        group.create_task(solve_jobs(client, items))
            finally:
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)
            status("complete")
            return {key: (v["done"], v["n"]) for key, v in checkpoints.items()}
        finally:
            await asyncio.gather(*(c.close() for c in clients))
