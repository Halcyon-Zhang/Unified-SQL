"""Command-line interface for setup, model verification, and benchmark runs."""

import argparse
import asyncio
import json
from pathlib import Path

from .config import load_config
from .data import prepare, write_json
from .runner import doctor, run
from .score import score

DATASETS = ("bird", "spider1")
DOMAINS = ("known", "unknown")


def _async(coro):
    try:
        import uvloop
    except ImportError:
        return asyncio.run(coro)
    return uvloop.run(coro)


def _run_args(parser):
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--limit", type=int, help="Deterministic sample size per cell for a smoke run"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--score-workers", type=int, default=32)


def main(argv=None):
    cli = argparse.ArgumentParser(prog="unified-sql", description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Prepare one official benchmark split")
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--databases", type=Path, required=True)
    p.add_argument("--tables", type=Path, help="Spider1 test_tables.json")
    p.add_argument(
        "--descriptions", type=Path, help="Optional BIRD descriptions database root"
    )
    p.add_argument("--output", type=Path, required=True)
    d = sub.add_parser(
        "doctor",
        help="Verify the model and native tool parser on every configured endpoint",
    )
    d.add_argument("--config", type=Path, required=True)
    r = sub.add_parser("run", help="Run one known- or unknown-domain cell")
    _run_args(r)
    r.add_argument("--dataset", choices=DATASETS, required=True)
    r.add_argument("--domain", choices=DOMAINS, required=True)
    r.add_argument("--prepared", type=Path, required=True)
    m = sub.add_parser("matrix", help="Run BIRD and Spider1 in both domains")
    _run_args(m)
    m.add_argument("--bird", type=Path, required=True)
    m.add_argument("--spider1", type=Path, required=True)
    e = sub.add_parser(
        "score", help="Verify single trajectories and compute official EX"
    )
    e.add_argument("--prepared", type=Path, required=True)
    e.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Cell directory, e.g. runs/full/bird_known",
    )
    e.add_argument("--workers", type=int, default=32)
    args = cli.parse_args(argv)
    if args.command == "prepare":
        result = prepare(
            args.dataset,
            args.questions,
            args.databases,
            args.output,
            tables=args.tables,
            descriptions=args.descriptions,
        )
    elif args.command == "doctor":
        result = _async(doctor(load_config(args.config)))
    elif args.command == "score":
        result = score(args.prepared, args.run, args.workers)
    else:
        if args.limit is not None and args.limit < 1:
            cli.error("--limit must be positive")
        cells = (
            [(ds, domain, getattr(args, ds)) for ds in DATASETS for domain in DOMAINS]
            if args.command == "matrix"
            else [(args.dataset, args.domain, args.prepared)]
        )
        result = _async(
            run(
                load_config(args.config),
                cells,
                args.output,
                limit=args.limit,
                resume=args.resume,
            )
        )
        if args.score:
            result = {
                f"{ds}_{domain}": score(
                    prepared, args.output / f"{ds}_{domain}", args.score_workers
                )
                for ds, domain, prepared in cells
            }
            write_json(args.output / "official_matrix.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
