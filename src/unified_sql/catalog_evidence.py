"""Bounded, benchmark-blind database-choice evidence for open-domain FC runs.

The data come ONLY from model-visible catalog tool results.  A similar name
is not evidence of the correct database: we never auto-route, rewrite SQL,
or introduce a new tool. We provide a one-time low-stakes clarification when
multiple database names could plausibly be confused, and log it for analysis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import re
from typing import Any

from .sql_semantics import _lex


def _parts(name: str) -> list[str]:
    # Keep segments for E_Commerce/Brazilian_E_Commerce; do not treat punctuation
    # as enough evidence of a semantic match.
    return [p for p in re.split(r"[^a-z0-9]+", name.casefold()) if p]


def _similar(a: str, b: str) -> bool:
    if a.casefold() == b.casefold():
        return False
    a_parts, b_parts = _parts(a), _parts(b)
    if not a_parts or not b_parts:
        return False
    # 'E_commerce' and 'Brazilian_E_Commerce' are not the same database.  The
    # shorter 2+ token suffix matching is a useful *ambiguity* indicator.
    if min(len(a_parts), len(b_parts)) >= 2:
        smaller, larger = sorted((a_parts, b_parts), key=len)
        if len(''.join(smaller)) >= 7 and larger[-len(smaller):] == smaller:
            return True
    a_norm, b_norm = ''.join(a_parts), ''.join(b_parts)
    return min(len(a_norm), len(b_norm)) >= 7 and SequenceMatcher(None, a_norm, b_norm).ratio() >= .83


def sql_databases(sql: str, candidates: set[str]) -> set[str]:
    """Identify qualified table references in SQL without matching string values.

    A two-part alias.column expression may look like db.table, but it is only
    considered a db if its name already exists in the observed catalog set.
    """
    known = {name.casefold(): name for name in candidates}
    tokens = _lex(sql)
    found: set[str] = set()
    for i in range(len(tokens) - 2):
        name, dot, table = tokens[i:i+3]
        if (name.kind not in ('word', 'identifier') or dot.value != '.' or
            table.kind not in ('word', 'identifier')):
            continue
        text = name.value.strip('"`[]').casefold()
        if text in known:
            found.add(known[text])
    return found


@dataclass
class CatalogEvidence:
    """Collect at most 256 observed DB identifiers for a single question."""
    names: set[str] = field(default_factory=set)
    recent_names: list[str] = field(default_factory=list)
    # Mark schema access (not merely catalog discovery). Not a correctness proof.
    schema_seen: set[str] = field(default_factory=set)
    noticed_pairs: set[tuple[str, str]] = field(default_factory=set)
    max_names: int = 256

    def observe(self, tool: str, args: dict, result: Any) -> dict | None:
        if not isinstance(result, dict) or result.get('error'):
            return None
        found: list[str] = []
        if tool == 'list_databases':
            found = [x for x in result.get('databases', []) if isinstance(x, str)]
        elif tool in ('search_databases', 'search_tables'):
            found = [item.get('namespace') for item in result.get('results', [])
                     if isinstance(item, dict) and isinstance(item.get('namespace'), str)]
        elif tool in ('list_tables', 'describe_table', 'sample_rows'):
            db = result.get('database') or args.get('database')
            found = [db] if isinstance(db, str) else []
            if tool in ('describe_table', 'sample_rows') and isinstance(db, str):
                self.schema_seen.add(db)
        newly: set[str] = set()
        for db in found:
            if db in self.names:
                continue
            if len(self.names) >= self.max_names:
                # Keep a rolling window, not merely the FIRST 256 names in a
                # million-database catalog. Relevant alternatives may appear
                # on much later pages. The inspection set remains independent.
                oldest = self.recent_names.pop(0)
                self.names.remove(oldest)
            self.names.add(db)
            self.recent_names.append(db)
            newly.add(db)
        if tool not in ('list_databases', 'search_databases', 'search_tables') or not newly:
            return None
        pairs: list[tuple[str, str]] = []
        for candidate in sorted(newly):
            for other in sorted(self.names):
                if candidate == other or not _similar(candidate, other):
                    continue
                pair = tuple(sorted((candidate, other)))
                if pair not in self.noticed_pairs:
                    self.noticed_pairs.add(pair)
                    pairs.append(pair)
        if not pairs:
            return None
        # Bound auxiliary bookkeeping as the catalog is paged indefinitely.
        if len(self.noticed_pairs) > 1024:
            self.noticed_pairs.intersection_update({pair for pair in self.noticed_pairs
                                                     if all(name in self.names for name in pair)})
        return {"code": "SIMILAR_DATABASE_NAMES", "pairs": [list(pair) for pair in pairs[:4]],
                "detail": "Similar database names are not interchangeable. Before choosing one for SQL, compare relevant tables/column definitions and task-specific data evidence; do not rely on name similarity alone."}

    def final_audit(self, sql: str) -> dict | None:
        selected = sql_databases(sql, self.names)
        if len(selected) != 1:
            # Cross-database queries and unknown catalogs have different rules.
            return None
        chosen = next(iter(selected))
        alternatives = sorted(other for other in self.names if _similar(other, chosen))[:4]
        if not alternatives:
            return None
        return {"code": "DATABASE_SELECTION_AMBIGUITY", "reviewable": False,
                "chosen_database": chosen, "similar_catalog_databases": alternatives,
                "chosen_schema_inspected": chosen in self.schema_seen,
                "alternative_schemas_inspected": [x for x in alternatives if x in self.schema_seen],
                "detail": "Multiple similarly named databases were visible in the catalog. This is NOT proof that the chosen database is wrong; verify task-relevant table and column evidence. Audit only."}
