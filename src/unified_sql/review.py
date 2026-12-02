"""Evidence-aware checks for the existing FC harness; adds NO model-facing tools.

This is deliberately conservative: it identifies potential contradictions rather
than interpreting benchmark gold outputs or silently rewriting SQL. It records
SQL candidate metadata, selected schema evidence, and a single bounded review.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field as dataclass_field
from typing import Any

from .sql_semantics import sql_semantic_flags, _lex


def normalized_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", str(sql or "").strip().rstrip(";")).lower()


def sql_id(sql: str) -> str:
    return hashlib.sha256(normalized_sql(sql).encode("utf-8")).hexdigest()[:12]


def _scalar_columns(result: dict) -> dict[str, Any]:
    columns = result.get("columns") or []
    rows = result.get("rows") or []
    if not columns or not rows or not isinstance(rows[0], (list, tuple)):
        return {}
    return {str(key).lower(): rows[0][i] for i, key in enumerate(columns) if i < len(rows[0])}


def _query_role(sql: str, columns: list[str]) -> str:
    """Telemetry classification only: NEVER infer that the latest execute_sql is an answer.

    execute_sql may test row counts, investigate IDs, examine distributions, or
    compute a plausible answer. Only final_answer explicitly promotes a query
    into an answer candidate. This role must NOT trigger a review on its own.
    """
    lowered = normalized_sql(sql)
    diagnostic_names = {"both_count", "overlap_count", "distinct_users", "total_rows",
                        "distinct_entities", "total_records", "joined_rows", "before_count",
                        "after_count", "duplicate_count", "dupe_count"}
    if (lowered.startswith(("pragma ", "explain ")) or "sqlite_master" in lowered or
            any(str(c).lower() in diagnostic_names for c in columns)):
        return "diagnostic"
    return "exploration"


def _outer_select_items(sql: str) -> list[str] | None:
    """Small, dependency-free projection inspection. Return None if ambiguous.

    Handles parentheses, SQL comments, and quoted strings/identifiers; only
    splits the *outer* SELECT list. No attempt to understand SQL semantics.
    """
    text = str(sql or "")
    depth, quote, block_comment, line_comment = 0, None, False, False
    select_end, from_start = None, None
    commas = []
    i = 0
    while i < len(text):
        c, nxt = text[i], text[i + 1] if i + 1 < len(text) else ""
        if line_comment:
            if c == "\n": line_comment = False
            i += 1
            continue
        if block_comment:
            if c == "*" and nxt == "/":
                block_comment = False
                i += 2
            else: i += 1
            continue
        if quote:
            closing = "]" if quote == "[" else quote
            if c == closing:
                if nxt == closing:
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if c == "-" and nxt == "-":
            line_comment = True
            i += 2
            continue
        if c == "/" and nxt == "*":
            block_comment = True
            i += 2
            continue
        if c in ("'", '"', '`', '['):
            quote = c
            i += 1
            continue
        if c == "(": depth += 1
        elif c == ")": depth = max(0, depth - 1)
        if depth == 0:
            for token in ("select", "from"):
                if text[i:i+len(token)].lower() == token and \
                    (i == 0 or not (text[i-1].isalnum() or text[i-1] == '_')) and \
                    (i+len(token) == len(text) or not (text[i+len(token)].isalnum() or text[i+len(token)] == '_')):
                    if token == "select" and select_end is None:
                        select_end = i + len(token)
                    elif token == "from" and select_end is not None:
                        from_start = i
                        break
            if from_start is not None: break
            if c == "," and select_end is not None and i >= select_end:
                commas.append(i)
        i += 1
    if select_end is None or from_start is None or quote or block_comment:
        return None
    chunks = []
    start = select_end
    for pos in commas + [from_start]:
        chunk = text[start:pos].strip()
        chunks.append(chunk)
        start = pos + 1
    if chunks:
        chunks[0] = re.sub(r"^(?:distinct|all)\s+", "", chunks[0], flags=re.I)
    if not chunks or any(not x or x == "*" or x.endswith(".*") for x in chunks):
        return None
    return chunks


def _explicit_names_only(question: str) -> bool:
    """Only flag a projection mismatch when output wording is unambiguous.

    Avoid interpreting 'Which director ...?' as a request to return IDs too.
    """
    q = question.lower().strip()
    return bool(re.search(r"\b(?:only|just)\s+(?:the\s+)?(?:names?|titles?)\b", q) or
                re.search(r"\bwhat (?:is|are) the names? of\b", q)) and not bool(
                re.search(r"\b(?:names?|titles?)\s+(?:and|along with|as well as)\s+\w+", q) or
                re.search(r"\band (?:how many|what|which|their|its|his|her|the number|the count|the age|the year)\b", q))


def _simple_table_filter(sql: str) -> tuple[str, str] | None:
    """Recognize only a single-table SELECT with one WHERE, for evidence matching.

    Reject JOIN/GROUP/UNION/nested queries. We compare identical table+filter
    text, not an inferred equivalence of potentially different predicates.
    """
    text = str(sql or "").strip().rstrip(";").strip()
    match = re.fullmatch(r"(?is)select\s+.+?\s+from\s+([a-zA-Z_][\w.]*|\"[^\"]+\"\.\"[^\"]+\")\s+where\s+(.+)", text)
    if not match:
        return None
    where = match.group(2).strip()
    if re.search(r"(?is)\b(join|group\s+by|order\s+by|having|union|intersect|except|limit|select)\b", where):
        return None
    # Textual equality is deliberately strict: no attempt to prove predicate
    # equivalence. SQL with explicit aliases is skipped.
    return match.group(1).strip('\"').lower(), re.sub(r"\s+", "", where).lower()


def _distinct_output_field(sql: str) -> str | None:
    """Simple top-level DISTINCT on a single named field, nothing more."""
    match = re.match(r"(?is)^\s*select\s+distinct\s+([a-zA-Z_]\w*)\s+from\s+", sql)
    return match.group(1).lower() if match and _simple_table_filter(sql) else None


def _year_query_kind(sql: str) -> str | None:
    """Distinguish two explicit treatments of text years; never guess from outcomes."""
    normalized = normalized_sql(sql)
    if re.search(r"\bsubstr\s*\(\s*(?:[a-z_][\w]*\.)?(?:year|release_year)\s*,\s*-4\s*\)", normalized):
        return "parsed_trailing_year"
    if (re.search(r"\b(?:year|release_year)\s+glob\s*['\"]\[0-9", normalized)
            and "substr(" not in normalized):
        return "strict_four_digit"
    return None


def _year_count_result(record: dict) -> tuple[str, int | float, int | float] | None:
    """Return (start year, count, source turn) only for COMPLETE two-column data."""
    if not record.get("rows_complete"):
        return None
    names = [str(x).lower() for x in record.get("columns") or []]
    rows = record.get("preview_rows") or []
    if len(names) != 2 or not rows or len(rows[0]) != 2:
        return None
    if not ("year" in names[0] or names[0] in {"y", "start"}):
        return None
    start, count = rows[0]
    if isinstance(start, bool) or isinstance(count, bool) or not (
        isinstance(start, (int, float)) and isinstance(count, (int, float))
    ):
        return None
    return str(int(start)), count, int(record["turn"])


def _overlap_flags(columns: list[str], rows: list[list], *, source_sql: str = "") -> dict | None:
    """Observe simultaneous binary flags, respecting SQL GROUP BY counts.

    `SELECT is_strong,is_soft,COUNT(*) AS n ... GROUP BY ...` returns one
    *aggregate result row* for (1,1), not necessarily one underlying record.
    Use a weight only when the source SQL actually defines a COUNT alias;
    merely seeing a numeric column called 'n' is insufficient evidence.
    """
    pairs = []
    for index, name in enumerate(columns):
        lowered = str(name).lower()
        if re.fullmatch(r"(?:is|has)_[a-z][a-z0-9_]*", lowered):
            pairs.append((index, lowered))
    if not (2 <= len(pairs) <= 8):
        return None
    if not rows or any(len(row) < len(columns) for row in rows):
        return None
    if any(row[i] not in (0, 1, False, True, None)
           for row in rows for i, _ in pairs):
        return None

    # The output position is the reliable bridge from SQL to result columns.
    # SQLite normally names an unaliased aggregate "COUNT(*)". A prior CTE may
    # also contain COUNT(...), so searching the entire SQL for the word COUNT
    # (or grabbing its first GROUP BY) can falsely weight the *outer* results.
    # Inspect only the final SELECT projection and its own GROUP BY.
    items = _outer_select_items(source_sql)
    tokens = _lex(source_sql)
    grouped_flag_sets = []
    for i in range(len(tokens) - 1):
        token, follow = tokens[i], tokens[i + 1]
        if (token.value != "group" or follow.value != "by" or
                token.depth != follow.depth or token.depth != 0):
            continue
        group_words = []
        for field in tokens[i + 2:]:
            if field.depth < token.depth or (field.depth == token.depth and
                field.kind == "word" and field.value in
                {"having", "order", "limit", "union", "intersect", "except", "window"}):
                break
            if field.depth == token.depth and field.kind == "word":
                group_words.append(field.value)
        # SQLite also allows GROUP BY 1,2 (positions in the outer SELECT).
        # Resolve those numbers only against simple projected identifiers;
        # arbitrary GROUP BY expressions do not establish flag grouping.
        if items is not None:
            for field in tokens[i + 2:]:
                if field.depth < token.depth or (field.depth == token.depth and
                    field.kind == "word" and field.value in
                    {"having", "order", "limit", "union", "intersect", "except", "window"}):
                    break
                if field.depth != token.depth or field.kind != "number" or not field.value.isdigit():
                    continue
                index = int(field.value) - 1
                if not (0 <= index < len(items)):
                    continue
                projected = re.fullmatch(r"(?is)\s*(?:(?:[a-z_]\w*|\"[^\"]+\")\s*\.\s*)?"
                                         r"([a-z_]\w*)\s*", items[index])
                if projected:
                    group_words.append(projected.group(1).lower())
        grouped_flag_sets.append(set(group_words))

    weight_index = None
    weight_alias = None
    weight_basis = None
    if (items is not None and len(items) == len(columns) and
            any(all(name in names for _, name in pairs) for names in grouped_flag_sets)):
        for i, expression in enumerate(items):
            # Only a standalone COUNT projection is a frequency. Do not infer
            # from arbitrary integer columns called n, counts in earlier CTEs,
            # arithmetic COUNT(*)+1, or SUM(...). Nested functions fail closed.
            count_match = re.fullmatch(
                r"(?is)\s*count\s*\(\s*(distinct\s+)?([^()]*)\s*\)"
                r"(?:\s+(?:as\s+)?([a-z_][\w]*|\"[^\"]+\"|`[^`]+`))?\s*",
                expression,
            )
            if not count_match or not count_match.group(2).strip():
                continue
            alias = count_match.group(3)
            if alias and columns[i].casefold() != alias.strip('"`').casefold():
                continue
            # When unaliased, match SQLite's actual output label (allowing
            # spaces/case changes); projection position alone is insufficient
            # when a gateway rewrites result columns.
            if not alias and re.sub(r"\s+", "", str(columns[i])).casefold() != re.sub(
                    r"\s+", "", expression).casefold():
                continue
            candidate = [row[i] for row in rows]
            if all(type(v) is int and v >= 0 for v in candidate):
                weight_index = i
                weight_alias = str(columns[i])
                weight_basis = "count_distinct" if count_match.group(1) else "count_rows"
                break

    overlaps = []
    for first in range(len(pairs)):
        for second in range(first + 1, len(pairs)):
            ia, a = pairs[first]
            ib, b = pairs[second]
            matches = [row for row in rows if row[ia] == 1 and row[ib] == 1]
            if not matches:
                continue
            matching_rows = len(matches)
            count = sum(row[weight_index] for row in matches) if weight_index is not None else matching_rows
            overlaps.append({
                "flags": [a, b],
                "observed_count": count,
                "matching_result_rows": matching_rows,
                "count_basis": weight_basis or "result_rows",
                **({"count_column": weight_alias} if weight_alias else {}),
            })
    return {"pairs": overlaps, "rows_scanned": len(rows)} if overlaps else None


@dataclass
class ReviewLedger:
    question: str
    # Only data generated during the current solve; no gold SQL or evaluator output.
    schemas: dict[str, set[str]] = dataclass_field(default_factory=dict)
    sql_executions: list[dict] = dataclass_field(default_factory=list)
    numeric_observations: list[dict] = dataclass_field(default_factory=list)
    # Summarized, directly observed co-occurrences; no rows/benchmark labels stored.
    overlapping_flag_observations: list[dict] = dataclass_field(default_factory=list)
    final_submissions: list[dict] = dataclass_field(default_factory=list)
    reviewed_ids: set[str] = dataclass_field(default_factory=set)
    review_count: int = 0
    semantic_audits: dict[str, list[dict]] = dataclass_field(default_factory=dict)

    @property
    def candidates(self) -> list[dict]:
        """Compatibility alias for older analysis code; not answer candidates.

        Each entry here is a execute_sql execution. See final_submissions for SQL
        that the model actually proposed with final_answer.
        """
        return self.sql_executions

    def observe(self, tool: str, args: dict, result: Any, turn: int) -> dict | None:
        if not isinstance(result, dict) or result.get("error"):
            return None
        if tool == "describe_table":
            db, table = str(args.get("database", "")), str(args.get("table", ""))
            # Schemas can be paged, so accumulate across calls.
            key = f"{db}.{table}"
            s = self.schemas.setdefault(key, set())
            for col in result.get("columns") or []:
                if isinstance(col, (list, tuple)) and col:
                    s.add(str(col[0]).lower())
                elif isinstance(col, dict) and col.get("name"):
                    s.add(str(col["name"]).lower())
            return {"type": "schema", "table": key, "known_columns": len(s)}
        if tool != "execute_sql":
            return None
        sql = str(args.get("sql") or "")
        if not sql.strip():
            return None
        record = {
            "sql_id": sql_id(sql), "turn": turn,
            "sql": sql,
            "columns": list(result.get("columns") or []),
            "row_count": result.get("row_count"),
            "truncated": bool(result.get("truncated") or result.get("preview_clipped_for_context")),
            "role": _query_role(sql, list(result.get("columns") or [])),
            "is_final_candidate": any(item["sql_id"] == sql_id(sql) for item in self.final_submissions),
            # Bounded, private evidence for verifying whether DISTINCT discards
            # observed rows. Never send these rows in semantic audit events.
            "preview_rows": [list(row) for row in (result.get("rows") or [])[:30]
                             if isinstance(row, (list, tuple))],
            "rows_complete": (not result.get("truncated") and
                              not result.get("preview_clipped_for_context") and
                              result.get("row_count_complete", True) and
                              (result.get("row_count") is None or
                               result.get("row_count") == len(result.get("rows") or []))),
        }
        self.sql_executions.append(record)
        if len(self.sql_executions) > 64:
            self.sql_executions = self.sql_executions[-64:]
        scalars = _scalar_columns(result)
        interesting = {key: val for key, val in scalars.items()
                       if (key.startswith("both_") or "overlap" in key or key in
                           {"distinct_users", "total_rows", "distinct_entities", "total_records"})
                       and isinstance(val, (int, float))}
        if interesting:
            self.numeric_observations.append({"turn": turn, "sql_id": record["sql_id"], "values": interesting})
            self.numeric_observations = self.numeric_observations[-16:]
        # Examine the actual returned rows, not just the 30 model-visible rows.
        # E.g. overlapping classifications may occur after row 30. This scan
        # records only aggregate counts and never treats overlap as an error.
        all_rows = [row for row in (result.get("rows") or []) if isinstance(row, (tuple, list))]
        observed_overlap = _overlap_flags([str(x) for x in record["columns"]], all_rows, source_sql=sql)
        if observed_overlap:
            self.overlapping_flag_observations.append({
                "source_turn": turn, "source_sql_id": record["sql_id"],
                "complete": record["rows_complete"], **observed_overlap,
            })
            self.overlapping_flag_observations = self.overlapping_flag_observations[-16:]
        return {k: record[k] for k in ("sql_id", "turn", "columns", "row_count", "truncated", "role", "is_final_candidate")}

    def propose_final(self, sql: str, turn: int) -> dict:
        """Only an explicit final_answer promotes SQL to answer candidate.

        A later diagnostic execute_sql is never taken as a revision. A proposal
        can be revised and submitted again without treating old probes as
        superior candidates.
        """
        ident = sql_id(sql)
        for record in reversed(self.sql_executions):
            if record["sql_id"] == ident:
                record["is_final_candidate"] = True
                break
        projection = _outer_select_items(sql)
        matched = next((c for c in reversed(self.sql_executions) if c["sql_id"] == ident), None)
        entry = {"sql_id": ident, "turn": turn,
                 "seen_in_execute_sql": matched is not None,
                 "projection": projection,
                 "executed_output_columns": list(matched["columns"]) if matched else None,
                 "select_distinct": bool(re.search(r"(?is)\bselect\s+distinct\b", sql))}
        self.final_submissions.append(entry)
        self.final_submissions = self.final_submissions[-16:]
        # Refresh on submission: a diagnostic query may have supplied stronger
        # evidence since the last time this SQL was considered.
        self.semantic_audits.pop(ident, None)
        self.semantic_audits[ident] = self.audit_risks(sql)
        return {"sql_id": ident, "turn": turn, "seen_in_execute_sql": entry["seen_in_execute_sql"],
                "projection_count": len(projection) if projection else None,
                "executed_output_columns": entry["executed_output_columns"],
                "select_distinct": entry["select_distinct"],
                "semantic_audit_codes": [x["code"] for x in self.semantic_audits[ident]],
                "semantic_reviewable_codes": [x["code"] for x in self.semantic_audits[ident] if x["reviewable"]]}

    def _distinct_source_evidence(self, sql: str) -> dict | None:
        """Strong duplicate evidence from an actual earlier non-DISTINCT query.

        This can establish that DISTINCT changes *rows* but not whether removing
        those rows is desirable. Only look at complete, same-table, same-filter
        single-table queries; NEVER infer joins, schema aliases, or gold results.
        """
        field = _distinct_output_field(sql)
        if not field:
            return None
        if re.search(r"\b(distinct|unique|different|types|kinds|varieties|deduplicat\w*)\b", self.question.lower()):
            return None
        target = _simple_table_filter(sql)
        for record in reversed(self.sql_executions):
            if (not record.get("rows_complete") or
                _simple_table_filter(record["sql"]) != target or
                re.search(r"(?is)^\s*select\s+distinct\b", record["sql"])):
                continue
            columns = [str(c).lower() for c in record.get("columns") or []]
            if field not in columns:
                continue
            col_i = columns.index(field)
            grouped: dict[str, set[str]] = {}
            for row in record.get("preview_rows") or []:
                if col_i >= len(row):
                    continue
                key = json.dumps(row[col_i], ensure_ascii=False, sort_keys=True, default=str)
                grouped.setdefault(key, set()).add(
                    json.dumps(row, ensure_ascii=False, sort_keys=True, default=str))
            repeated = [records for records in grouped.values() if len(records) >= 2]
            if repeated:
                return {"source_turn": record["turn"],
                        "source_sql_id": record["sql_id"],
                        "repeated_values": len(repeated),
                        "observed_rows": len(record.get("preview_rows") or [])}
        return None

    def audit_risks(self, sql: str) -> list[dict]:
        """Full semantic diagnostics for *traces*; most are audit-only hints.

        No gold/reference SQL is consulted; audit-only signals MUST NOT be fed to
        the model via FINAL_REVIEW_REQUIRED. A repeated final proposal uses the
        same deterministic flags.
        """
        ident = sql_id(sql)
        if ident in self.semantic_audits:
            return self.semantic_audits[ident]
        # risks() can also be called directly without propose_final in tests.
        findings = sql_semantic_flags(self.question, sql)
        projection = _outer_select_items(sql)
        if projection is not None and len(projection) > 1 and _explicit_names_only(self.question):
            findings.append({"code": "POSSIBLE_OUTPUT_SHAPE", "reviewable": False,
                             "detail": "A keyword-only interpretation suggests name/title output, but this may "
                                       "miss additional fields requested in the question. Audit only."})
        # A large record-to-user cardinality change is a semantic decision,
        # not intrinsically an error. Preserve it for analysis, but do not
        # force a live model to change from row-level to entity-level counts.
        total_unique = {}
        for observed in self.numeric_observations:
            total_unique.update(observed["values"])
        total = total_unique.get("total_rows")
        unique = total_unique.get("distinct_users")
        if (re.search(r"(?i)\bgroup\s+by\s+(?:\w+\.)?user_id\b", sql)
                and isinstance(total, (int, float))
                and isinstance(unique, (int, float)) and unique > 0 and total > 2 * unique):
            findings.append({"code": "POSSIBLE_CARDINALITY_CHANGE", "reviewable": False,
                             "detail": f"Earlier data showed {total} rows but {unique} unique user IDs. "
                                       "The final query groups by user_id. Decide whether the "
                                       "task counts rows or distinct entities. Audit only."})
        # A date without an explicit time anchor is often genuinely ambiguous.
        # In particular an automatic "do not use now" warning previously
        # appeared to induce regressions. Log it, do not steer the model.
        if re.search(r"(?is)\b(?:current_date|current_timestamp|now\s*\(|strftime\s*\([^)]*['\"]now['\"])", sql):
            findings.append({"code": "RUNTIME_DATE_USED", "reviewable": False,
                             "detail": "The query uses execution-time date; check the task's intended time anchor. Audit only."})
        if (re.search(r"(?is)\bunion\s+all\b", sql)
                and re.search(r"(?is)\bmax\s*\(", sql)):
            # A particularly useful risk signal: each UNION ALL branch has
            # SUM(...) AS partial_measure, but a downstream stage takes
            # MAX(partial_measure) without first SUM(partial_measure) again.
            # In a team-season-home/away setting this loses half the season.
            # Not always incorrect, hence audit-only.
            aliases = set(re.findall(r"(?is)\bsum\s*\([^)]*\)\s+as\s+([a-z_][\w]*)", sql))
            unreconciled = sorted(a for a in aliases if
                re.search(r"(?is)\bmax\s*\(\s*" + re.escape(a) + r"\s*\)", sql) and
                not re.search(r"(?is)\bsum\s*\(\s*" + re.escape(a) + r"\s*\)", sql))
            if unreconciled:
                findings.append({"code": "POSSIBLE_PARTIAL_AGGREGATION", "reviewable": False,
                                 "detail": "The query combines rows with UNION ALL and later takes MAX "
                                           "of a partial measure. If the task asks for totals across "
                                           "components, first SUM components at the complete entity/time "
                                           "unit, then apply MAX. Audit only.",
                                 "partial_aliases": unreconciled})
        if (re.search(r"(?i)\b(?:not\s+(?:yet\s+)?shipped|never\s+shipped|unshipped)\b", self.question)
                and re.search(r"(?i)\bdelivered\b", sql)
                and not re.search(r"(?i)\b(?:shipment|shipped|shipments)\b", sql)):
            findings.append({"code": "EVENT_ABSENCE_VS_STATUS", "reviewable": False,
                             "detail": "Not shipped is about the absence of a shipment, not simply the "
                                       "absence of successful delivery. Check the event definition. Audit only."})
        duplicate_evidence = self._distinct_source_evidence(sql)
        if duplicate_evidence:
            findings.append({"code": "DISTINCT_COLLAPSES_VERIFIED_ROWS", "reviewable": True,
                             "detail": "A complete earlier query on the same table and WHERE returned multiple "
                                       "different source rows with equal output values. DISTINCT collapses them. "
                                       "Verify whether the task wants every row or distinct values; neither is automatic.",
                             "evidence": duplicate_evidence})
        return findings


    def _contrasting_year_counts(self) -> dict | None:
        """Comparison exists only after TWO successful, comparable SQL outputs.

        Does not assume the larger result is the correct answer. In particular,
        the SQL's ordering must be explicit (ORDER BY), so first-row results
        are a meaningful compared candidate rather than an arbitrary row.
        """
        alternatives = {}
        for record in self.sql_executions:
            kind = _year_query_kind(record["sql"])
            if kind and "order by" in normalized_sql(record["sql"]):
                row = _year_count_result(record)
                if row:
                    alternatives[kind] = row
        strict, parsed = alternatives.get("strict_four_digit"), alternatives.get("parsed_trailing_year")
        if not strict or not parsed or strict[0] != parsed[0] or strict[1] == parsed[1]:
            return None
        return {"start_year": strict[0], "strict_count": strict[1],
                "parsed_count": parsed[1], "difference": parsed[1] - strict[1],
                "strict_source_turn": strict[2], "parsed_source_turn": parsed[2]}

    def _observed_year_cast_risk(self, final_sql: str) -> dict | None:
        """Grounded warning only when earlier tool output showed year variants.

        Some movie data encodes release years as e.g. "III 2015". A direct
        CAST(year AS INT), or a pure-four-digit filter, discards those rows.
        This detects the observed risk; it never assumes cleaning is mandatory.
        """
        lowered = final_sql.lower()
        if not re.search(r"\b(?:year|release_year)\b", lowered):
            return None
        if not (re.search(r"(?is)\bcast\s*\(\s*(?:\w+\.)?(?:year|release_year)\s+as\s+int", lowered)
                or re.search(r"(?is)(?:year|release_year)\s+glob\s*['\"]\[0-9", lowered)):
            return None
        if re.search(r"(?is)\bsubstr\s*\(\s*(?:\w+\.)?(?:year|release_year)\s*,\s*-4", lowered):
            return None
        for record in reversed(self.sql_executions):
            column_names = [str(c).lower() for c in record.get("columns") or []]
            for field in ("year", "release_year"):
                if field not in column_names:
                    continue
                col = column_names.index(field)
                examples = [row[col] for row in record.get("preview_rows") or []
                            if col < len(row) and isinstance(row[col], str)
                            and re.fullmatch(r"\s*[IVXLCDM]+\s+\d{4}\s*", row[col], re.I)]
                if examples:
                    evidence = self._contrasting_year_counts()
                    detail = ("An earlier SQL result contained a nonnumeric prefix in a year column "
                              f"(e.g. {examples[0]!r}). Direct integer conversion or a pure-digit "
                              "filter may discard those records. Decide whether the values represent "
                              "valid years using the question and actual data, not a guessed SQL someone else might write.")
                    if evidence:
                        detail += (f" Two earlier COMPLETE query results for start year "
                                   f"{evidence['start_year']} differ: strict-four-digit "
                                   f"{evidence['strict_count']} vs trailing-year "
                                   f"{evidence['parsed_count']} (difference "
                                   f"{evidence['difference']}). This is a measured result difference, "
                                   "NOT proof of which interpretation is correct.")
                    return {"code": "LOSSY_YEAR_CAST_WITH_OBSERVED_VARIANTS",
                            "detail": detail, "evidence_turn": record["turn"],
                            **({"comparison": evidence} if evidence else {})}
        return None

    def risks(self, final_sql: str) -> list[dict]:
        """Conservative risk flags: prompts for reconsideration, never edits SQL."""
        sql = normalized_sql(final_sql)
        risks = []
        # Never require ID columns simply because they exist in a schema.
        # GROUP BY / JOIN identity keys and user-visible SELECT columns differ.
        # Spider1 local0125 had a correct name-only SQL, and an old warning
        # induced the model to add an unwanted Director_ID column.
        # Never interrupt a live model using keyword-only output-shape guesses.
        # "What is the name and location" (Spider1 local1203) was misread as
        # name-only; keep that low-confidence signal for offline audit instead.
        q = self.question.lower()
        if re.search(r"\b(now\s*\(|current_date\b|current_timestamp\b|strftime\s*\([^)]*['\"]now['\"])", sql):
            # Only an explicitly stated *historical as-of date* makes runtime
            # "now" an evidence-backed conflict. Missing time anchors are
            # ambiguous and are recorded in audit, never forced on the model.
            anchor = re.search(r"\b(?:as of|on|at the end of|by the end of)\s+"
                               r"((?:19|20)\d{2}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?)\b", q)
            if anchor:
                risks.append({"code": "EXPLICIT_TIME_ANCHOR_CONFLICT", "detail":
                              f"The question explicitly uses date {anchor.group(1)}, but SQL uses "
                              "the current execution date. Check the required time reference."})
        # Do not warn on chronology alone. A later execute_sql may be a diagnostic
        # probe rather than a corrected answer. Likewise, TRIM/RTRIM in an
        # exploration query does not establish normalization as the right rule.
        # In particular, CANDIDATE_REVERSION / NORMALIZATION_REVERTED were
        # shown to be false positives on Spider1 local0197 and others.
        for obs in self.numeric_observations:
            overlap = {k: v for k, v in obs["values"].items() if k.startswith("both_") or "overlap" in k}
            if any(isinstance(v, (int, float)) and v > 0 for v in overlap.values()):
                if "union all" in sql or ("is_strong" in sql and "is_soft" in sql):
                    risks.append({"code": "OVERLAPPING_CATEGORIES", "detail":
                                  f"An earlier query found overlapping classifications ({overlap}). "
                                  "Decide whether the requested categories are exclusive or multi-label. "
                                  "Overlap is observed, but neither counting rule is automatically correct."})
                    break
        # Do not rely on the model to name a probe `both_count`: earlier
        # tabular query results can show co-occurring binary flags directly.
        if not any(r["code"] == "OVERLAPPING_CATEGORIES" for r in risks):
            for obs in reversed(self.overlapping_flag_observations):
                for pair in obs["pairs"]:
                    a, b = pair["flags"]
                    if (a in sql and b in sql and
                        ("union all" in sql or "sum(" in sql or "count(" in sql)
                        and not re.search(r"(?is)\bcase\s+when\s+" + re.escape(a)
                                          + r"\b.*?\bwhen\s+" + re.escape(b) + r"\b", sql)):
                        qualifier = "exactly" if obs["complete"] else "at least"
                        if pair.get("count_basis") in ("count_rows", "count_distinct"):
                            count_label = ("COUNT(DISTINCT ...)" if pair["count_basis"] == "count_distinct"
                                           else "COUNT(*) or COUNT(column)")
                            statement = (f"An earlier grouped query returned {qualifier} "
                                         f"{pair['matching_result_rows']} group row(s) with both flags = 1, "
                                         f"representing {qualifier} {pair['observed_count']} "
                                         f"according to its {count_label} column "
                                         f"{pair['count_column']!r}. Do not mistake one grouped result row "
                                         "for one underlying entity. ")
                        else:
                            statement = (f"An earlier query showed {qualifier} "
                                         f"{pair['matching_result_rows']} returned result row(s) with "
                                         "both flags = 1, but it did NOT establish how many "
                                         "underlying entities those rows represent. ")
                        risks.append({"code": "OBSERVED_MULTILABEL_OVERLAP", "detail":
                                      statement + f"(source turn {obs['source_turn']}). Your query separately "
                                      "counts these flags. Verify from the question whether an entity "
                                      "may belong to both statuses or requires exclusive priority. "
                                      "The overlap itself does not establish either policy.",
                                      "evidence": {"source_turn": obs["source_turn"],
                                                   "source_sql_id": obs["source_sql_id"],
                                                   "flags": pair["flags"],
                                                   "overlap_rows": pair["observed_count"],
                                                   "matching_result_rows": pair["matching_result_rows"],
                                                   "count_basis": pair["count_basis"],
                                                   **({"count_column": pair["count_column"]}
                                                      if pair.get("count_column") else {}),
                                                   "complete": obs["complete"]}})
                        break
                if any(r["code"] == "OBSERVED_MULTILABEL_OVERLAP" for r in risks):
                    break
        observed_year_risk = self._observed_year_cast_risk(final_sql)
        if observed_year_risk is not None:
            risks.append(observed_year_risk)
        # SQL-intrinsic contradiction and explicitly required 'both' semantics
        # are reviewable. More ambiguous DISTINCT/set/exclusion diagnostics are
        # stored for offline audit only, never forced on a running model.
        risks.extend({"code": flag["code"], "detail": flag["detail"]}
                     for flag in self.audit_risks(final_sql) if flag["reviewable"])
        # Avoid flooding the model with multiple redundant flags.
        return risks[:3]

    def should_review(self, sql: str, *, finishing: bool, turn: int, last_turn: int, max_reviews: int = 1) -> list[dict]:
        ident = sql_id(sql)
        if (self.review_count >= max_reviews or ident in self.reviewed_ids or turn >= last_turn):
            return []
        risks = self.risks(sql)
        if not risks:
            return []
        self.reviewed_ids.add(ident)
        self.review_count += 1
        return risks

    def audit_summary(self) -> dict:
        return {"observed_tables": len(self.schemas), "sql_executions": len(self.sql_executions),
                "candidate_queries": len(self.final_submissions),
                "diagnostic_queries": sum(c["role"] == "diagnostic" for c in self.sql_executions),
                "numeric_evidence": len(self.numeric_observations),
                "overlap_evidence": len(self.overlapping_flag_observations),
                "reviews_triggered": self.review_count,
                "semantic_audits": sum(bool(v) for v in self.semantic_audits.values()),
                "semantic_audit_only_flags": sum(not flag["reviewable"] for value in self.semantic_audits.values() for flag in value)}
