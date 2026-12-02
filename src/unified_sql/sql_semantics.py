"""Conservative, read-only SQL semantics diagnostics for final-answer review.

No gold answers, no data-dependent guessed constraints, no new model tools.
Only a provable same-row contradiction is promoted to a review by default.
Other signals are recorded for offline audit and prompt improvement; they must
not mutate SQL or block a final answer. Unsupported syntax fails *open*.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    depth: int


def _lex(sql: str) -> list[_Token]:
    """Tokenize enough SQL to inspect predicates without reading quoted text/comments.

    A tokenizer is NOT a full SQL parser. Future dialects may use syntax this
    analyzer does not understand, in which case it deliberately returns no flag.
    """
    result: list[_Token] = []
    i, depth, n = 0, 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch.isspace():
            i += 1
            continue
        if sql.startswith('--', i):
            end = sql.find('\n', i + 2)
            i = n if end == -1 else end + 1
            continue
        if sql.startswith('/*', i):
            end = sql.find('*/', i + 2)
            if end < 0:
                return []
            i = end + 2
            continue
        if ch in ("'", '"', '`', '['):
            closing = ']' if ch == '[' else ch
            j = i + 1
            while j < n:
                if sql[j] == closing:
                    if j + 1 < n and sql[j + 1] == closing:
                        j += 2
                        continue
                    break
                # MySQL supports escaped quotes; be conservative with unknown escapes.
                if sql[j] == '\\' and j + 1 < n:
                    j += 2
                    continue
                j += 1
            if j >= n:
                return []
            result.append(_Token('literal' if ch == "'" else 'identifier', sql[i:j + 1], depth))
            i = j + 1
            continue
        if ch == '(':
            result.append(_Token('(', ch, depth))
            depth += 1
            i += 1
            continue
        if ch == ')':
            depth -= 1
            if depth < 0:
                return []
            result.append(_Token(')', ch, depth))
            i += 1
            continue
        if ch.isalpha() or ch == '_':
            j = i + 1
            while j < n and (sql[j].isalnum() or sql[j] in ('_', '$')):
                j += 1
            result.append(_Token('word', sql[i:j].lower(), depth))
            i = j
            continue
        if ch.isdigit():
            j = i + 1
            while j < n and (sql[j].isdigit() or sql[j] == '.'):
                j += 1
            result.append(_Token('number', sql[i:j], depth))
            i = j
            continue
        if sql[i:i + 2] in ('!=', '<>', '>=', '<=', '=='):
            result.append(_Token('op', sql[i:i + 2], depth))
            i += 2
            continue
        result.append(_Token('op', ch, depth))
        i += 1
    return result if depth == 0 else []


def _outer_where(tokens: list[_Token]) -> list[_Token]:
    """Return WHERE of the outermost SELECT only, not nested subqueries.

    Multiple top-level SELECTs (UNION/EXCEPT/INTERSECT) are ignored because
    treating their predicates as a single WHERE could give false alarms.
    """
    selects = [i for i, t in enumerate(tokens) if t.depth == 0 and t.value == 'select' and t.kind == 'word']
    if len(selects) != 1:
        return []
    start_select = selects[0]
    for t in tokens[start_select + 1:]:
        if t.depth == 0 and t.value in {'union', 'intersect', 'except'} and t.kind == 'word':
            return []
    where_idx = next((i for i in range(start_select + 1, len(tokens)) if
                      tokens[i].depth == 0 and tokens[i].kind == 'word' and tokens[i].value == 'where'), None)
    if where_idx is None:
        return []
    for end in range(where_idx + 1, len(tokens)):
        t = tokens[end]
        if t.depth == 0 and t.kind == 'word' and t.value in {
            'group', 'having', 'order', 'limit', 'offset', 'window', 'qualify', 'returning'
        }:
            return tokens[where_idx + 1:end]
    return tokens[where_idx + 1:]


def _unwrap(tokens: list[_Token]) -> list[_Token]:
    """Remove a pair of parentheses enclosing the *entire* expression."""
    while len(tokens) >= 2 and tokens[0].kind == '(' and tokens[-1].kind == ')':
        # Outer parentheses must enclose ALL tokens, not e.g. (a) AND (b).
        base = tokens[0].depth
        if any(t.kind == ')' and t.depth == base for t in tokens[:-1]):
            break
        tokens = tokens[1:-1]
    return tokens


def _split_and(tokens: list[_Token]) -> list[list[_Token]]:
    tokens = _unwrap(tokens)
    if not tokens:
        return []
    # OR (including OR within a nested group) makes boolean inference trickier;
    # skip rather than infer a false contradiction between OR branches.
    if any(t.kind == 'word' and t.value == 'or' for t in tokens):
        return []
    base = min(t.depth for t in tokens)
    parts, start = [], 0
    for i, t in enumerate(tokens):
        if t.kind == 'word' and t.value == 'and' and t.depth == base:
            parts.extend(_split_and(tokens[start:i]) or [tokens[start:i]])
            start = i + 1
    if parts:
        parts.extend(_split_and(tokens[start:]) or [tokens[start:]])
        return parts
    return [tokens]


def _atom(part: list[_Token]) -> tuple[str, str, str] | None:
    """Recognize only `<column> (=|!=|<>) <literal>`, no subqueries/functions."""
    part = _unwrap(part)
    if len(part) not in (3, 5):
        return None
    if len(part) == 3:
        col, op, val = part
        lhs = [col]
    else:
        lhs = part[:3]
        op, val = part[3:]
        if lhs[1].value != '.':
            return None
    if any(t.kind not in ('word', 'identifier') for t in lhs[::2]):
        return None
    if op.value not in ('=', '==', '!=', '<>') or op.kind != 'op':
        return None
    if val.kind not in ('literal', 'number'):
        return None
    # No guessing about NULL, COLLATE or dialect-specific comparisons.
    column = '.'.join(t.value.strip('`"[]').lower() for t in lhs[::2])
    if val.kind == 'literal':
        # The SQL token is single-quoted (double-quoted SQL identifiers excluded).
        value = val.value[1:-1].replace("''", "'")
        value = 'str:' + value
    else:
        try:
            from decimal import Decimal
            value = 'num:' + str(Decimal(val.value).normalize())
        except Exception:
            return None
    return column, op.value, value


def _simple_predicates(tokens: list[_Token]) -> list[tuple[str, str, str]]:
    return [a for part in _split_and(tokens) if (a := _atom(part)) is not None]


def _has_outer_select_distinct(tokens: list[_Token]) -> bool:
    for i, t in enumerate(tokens):
        if t.depth == 0 and t.kind == 'word' and t.value == 'select':
            return i + 1 < len(tokens) and tokens[i + 1].depth == 0 and tokens[i + 1].value == 'distinct'
    return False



def sql_grain_stages(sql: str) -> list[dict]:
    """Extract conservative group-grain breadcrumbs for audit (NOT proof of an error).

    Only direct top-level CTE SELECTs and the outer SELECT are tracked. This
    reports the actual GROUP BY keys and whether UNION ALL is present; it does
    not guess row counts or reinterpret a task's business meaning. Complex
    expressions are marked as opaque rather than hallucinating key columns.
    """
    tokens = _lex(sql)
    if not tokens:
        return []

    def groups(lo: int, hi: int, depth: int) -> list[list[str]]:
        result = []
        for i in range(lo, hi - 1):
            if not (tokens[i].value == 'group' and tokens[i+1].value == 'by'
                    and tokens[i].depth == tokens[i+1].depth == depth):
                continue
            end = hi
            for j in range(i + 2, hi):
                t = tokens[j]
                if t.depth < depth or (t.depth == depth and t.kind == 'word' and t.value in
                                      {'having', 'order', 'limit', 'union', 'intersect', 'except', 'window', 'qualify'}):
                    end = j
                    break
            # Each comma-delimited grouping expression contributes one key.
            segments, start = [], i + 2
            for j in range(start, end):
                if tokens[j].depth == depth and tokens[j].value == ',':
                    segments.append(tokens[start:j])
                    start = j + 1
            segments.append(tokens[start:end])
            keys = []
            for segment in segments:
                # b.customer_id -> customer_id; unrecognized function -> <expression>.
                identifiers = [t.value.strip('"`[]') for t in segment
                               if t.depth == depth and t.kind in {'word', 'identifier'}]
                has_function = any(t.kind == '(' for t in segment)
                keys.append(identifiers[-1] if identifiers and not has_function else '<expression>')
            if keys and all(keys):
                result.append(keys[:12])
        return result

    stages = []
    for i in range(1, len(tokens) - 1):
        if (tokens[i].kind == 'word' and tokens[i].value == 'as' and tokens[i].depth == 0
                and tokens[i+1].kind == '(' and tokens[i].kind == tokens[i-1].kind):
            name = tokens[i-1].value
            if name in {'cast', 'end', 'select'}:
                continue
            j = i + 2
            while j < len(tokens) and not (tokens[j].kind == ')' and tokens[j].depth == 0):
                j += 1
            if j == len(tokens):
                continue
            by = groups(i+2, j, 1)
            union_all = any(tokens[k].depth == 1 and tokens[k].value == 'union' and
                            k+1 < j and tokens[k+1].depth == 1 and tokens[k+1].value == 'all'
                            for k in range(i+2, j))
            if by:
                stages.append({'stage': name, 'group_by': by[:6], 'union_all': union_all})
            if len(stages) >= 12:
                return stages
    outer = groups(0, len(tokens), 0)
    if outer:
        stages.append({'stage': 'final_query', 'group_by': outer[:6], 'union_all': False})
    return stages[:12]


def _grouping_grain_audits(question: str, tokens: list[_Token]) -> list[dict]:
    """Audit-only CTE grain mismatch: compare an explicitly named summary to GROUP BY.

    `city_tot AS (... GROUP BY cust_id)` is worth checking when the question
    explicitly filters whole cities. Do not infer a gold answer or rewrite SQL.
    Complex/dialect-specific CTE syntax is ignored.
    """
    q = question.lower()
    entities = {
        "city": r"\b(?:city|cities)\b",
        "state": r"\b(?:state|states)\b",
        "team": r"\b(?:team|teams)\b",
        "year": r"\b(?:year|years|annual)\b",
    }
    risks = []
    for i in range(len(tokens) - 2):
        head, kw, opening = tokens[i:i + 3]
        if not (head.depth == kw.depth == opening.depth == 0 and
                head.kind == "word" and kw.value == "as" and opening.kind == "("):
            continue
        entity = next((name for name, pattern in entities.items()
                       if head.value.startswith(name + "_") and re.search(pattern, q)), None)
        if entity is None:
            continue
        body = []
        for tok in tokens[i + 3:]:
            if tok.kind == ")" and tok.depth == 0:
                break
            body.append(tok)
        else:
            continue
        group_at = next((k for k in range(len(body) - 1)
                         if body[k].depth == body[k + 1].depth == 1 and
                         body[k].value == "group" and body[k + 1].value == "by"), None)
        if group_at is None:
            continue
        fields = []
        for tok in body[group_at + 2:]:
            if tok.depth == 1 and tok.value in {"having", "order", "limit", "union"}:
                break
            if tok.depth == 1 and tok.kind == "word":
                fields.append(tok.value)
        if fields and not any(entity in col for col in fields):
            risks.append({"code": "POSSIBLE_SUMMARY_GRAIN_MISMATCH", "reviewable": False,
                          "detail": (f"Summary CTE {head.value} groups by {', '.join(fields[:8])}, "
                                     f"without an explicit {entity} key. The question discusses "
                                     f"{entity}-level criteria. Check whether filtering is done "
                                     "after aggregating all members of each required group. Audit only."),
                          "cte_name": head.value, "group_by_words": fields[:8]})
            break
    return risks


def _required_grid_audit(question: str, sql: str) -> list[dict]:
    """Audit missing combinations in ALL-period / ALL-category tasks.

    MIN/AVG over observed rows ignores absent combinations. The check remains
    audit-only because the query may have made the grid dense elsewhere.
    """
    q = question.lower()
    if not (re.search(r"\b(?:all|each|every)\b", q) and
            re.search(r"\b(?:time points?|intervals?|periods?|years?|categories|groups)\b", q) and
            re.search(r"(?is)\bhaving\b[\s\S]*?\bmin\s*\(\s*case\s+when\b", sql)):
        return []
    return [{"code": "POSSIBLE_MISSING_REQUIRED_COMBINATIONS", "reviewable": False,
             "detail": "MIN(CASE...) only examines groups that survived filtering. "
                       "If ALL requested categories/time offsets must be present, "
                       "check the full entity × category × offset grid and treat missing "
                       "combinations explicitly. This is an audit hint, not a proven error."}]

def sql_semantic_flags(question: str, sql: str) -> list[dict]:
    """Return grounded risk hints, with reviewable True ONLY for strong evidence.

    Warnings here do not establish a correct gold SQL. Low-confidence results
    are for trace audit, not automatic model steering.
    """
    tokens = _lex(sql)
    if not tokens:
        return []
    where = _outer_where(tokens)
    atoms = _simple_predicates(where) if where else []
    q = question.lower()
    risks: list[dict] = []
    equals: dict[str, set[str]] = {}
    not_equals: dict[str, set[str]] = {}
    for column, op, value in atoms:
        (equals if op in ('=', '==') else not_equals).setdefault(column, set()).add(value)
    for column, values in equals.items():
        # Common case-insensitive collations can consider 'Rocks' and 'rocks'
        # equal. Mixed number/string literals may compare equally after SQL
        # affinity conversion; neither is a proven contradiction.
        unique_values = set(values)
        if len(unique_values) >= 2 and len({v.split(':', 1)[0] for v in unique_values}) == 1 and (
            next(iter(unique_values)).startswith('num:') or
            len({v.casefold() for v in unique_values}) >= 2
        ):
            risks.append({
                'code': 'CONTRADICTORY_SAME_ROW_EQUALITIES',
                'reviewable': True,
                'detail': (
                    f"The same row is required to satisfy conflicting equalities on {column} "
                    f"({len(values)} different literal values under AND). A single scalar field "
                    "cannot equal both values at once. If the question asks for an entity with "
                    "different matching records, use row/group-level existence or set intersection."
                ),
            })
            break
    for column, positives in equals.items():
        negatives = not_equals.get(column, set())
        if negatives and all(n not in positives for n in negatives) and (
            re.search(r'\b(?:but\s+not|without|except|neither|no\s+\w+)\b', q)
        ):
            risks.append({
                'code': 'ROW_FILTER_VS_GROUP_EXCLUSION',
                'reviewable': False,
                'detail': (
                    f"SQL checks {column} = one value and {column} != another within a single row. "
                    "The inequality adds no group-level exclusion when the values differ. "
                    "If the question excludes an entity whenever ANY related row has the unwanted "
                    "value, consider NOT EXISTS/EXCEPT at the entity level."
                ),
            })
            break
    # Conservative cross-record 'both' warning: some ORs are legitimate when
    # records are merely being selected, so ambiguous cases stay audit-only.
    if where:
        values = [t.value for t in where if t.depth == 0 and t.kind == 'word']
        if 'or' in values:
            if re.search(r'\bboth\b', q) and not re.search(r'\b(?:either|or)\b', q):
                risks.append({
                    'code': 'BOTH_CONDITIONS_JOINED_BY_OR', 'reviewable': False,
                    'detail': "The question explicitly says 'both' but the outer WHERE uses OR. "
                              "Check whether both conditions must hold for each returned entity "
                              "(potentially in separate records), instead of either condition."
                })
            elif (re.search(r'\bbefore\b.*\band\b.*\bafter\b', q) or
                  re.search(r'\band those\b', q)) and not re.search(r'\b(?:either|or)\b', q):
                risks.append({
                    'code': 'POSSIBLE_GROUP_INTERSECTION', 'reviewable': False,
                    'detail': "Question may require entities matching both conditions across "
                              "different records, while SQL uses OR. Compare intersection "
                              "(EXISTS/INTERSECT/GROUP BY) versus union semantics."
                })
    risks.extend(_grouping_grain_audits(question, tokens))
    risks.extend(_required_grid_audit(question, sql))
    # COUNT(DISTINCT ...) measures distinct values, not occurrences.  This is
    # a meaningful grain choice, but the question can legitimately call for it
    # even without an explicit keyword. Log only; never reject/modify SQL.
    if (re.search(r"(?is)\bcount\s*\(\s*distinct\s+", sql) and
            not re.search(r"\b(?:distinct|unique|different|types|kinds|varieties|deduplicat\w*)\b", q)):
        risks.append({
            'code': 'COUNT_DISTINCT_GRAIN_CHOICE', 'reviewable': False,
            'detail': 'COUNT(DISTINCT ...) counts different values rather than source occurrences. '
                      'Check the requested unit (transactions, products, people, or categories) '
                      'and whether joins duplicate that unit. Audit only.'
        })
    if _has_outer_select_distinct(tokens) and not re.search(
        r'\b(?:distinct|unique|different|types|kinds|varieties|deduplicat\w*)\b', q
    ):
        risks.append({
            'code': 'DISTINCT_CHANGES_DUPLICATES', 'reviewable': False,
            'detail': "The outer SELECT has DISTINCT, which removes identical output rows. "
                      "Check whether the question asks for one output per source record/entity "
                      "rather than distinct output values. DISTINCT is not automatically wrong."
        })
    return risks
