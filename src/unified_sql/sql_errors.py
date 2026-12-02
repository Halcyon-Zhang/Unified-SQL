"""Structured hints for SQLITE tool errors; never guesses/corrects an answer."""

from __future__ import annotations


def classify_sql_error(message: str, *, sql: str = "") -> dict:
    text = str(message or "")
    low = text.lower()
    code, hint = (
        "SQL_EXECUTION_ERROR",
        "Inspect the SQLite error and simplify or correct the query.",
    )
    if "interrupted" in low or "timed out" in low or "timeout" in low:
        code, hint = (
            "SQL_TIMEOUT",
            (
                "The query was interrupted or exceeded the execution budget. "
                "Do not resubmit it unchanged: reduce JOIN cardinality, "
                "filter earlier, or break the computation into steps."
            ),
        )
    elif "large lake queries must qualify" in low:
        code, hint = (
            "SQL_SCOPE_REQUIRED",
            (
                "Qualify each referenced table as database.table. "
                "A pure constant SELECT does not require a database."
            ),
        )
    elif "no such function" in low or "unknown function" in low:
        code, hint = (
            "SQL_DIALECT_FUNCTION",
            (
                "This engine uses SQLite functions. "
                "Replace PostgreSQL/MySQL-only functions with "
                "supported SQLite expressions without changing the math."
            ),
        )
        if "least" in low:
            hint += " SQLite's scalar min(a,b,...) can replace LEAST for non-NULL values; inspect NULL behavior."
        elif "greatest" in low:
            hint += " SQLite's scalar max(a,b,...) can replace GREATEST for non-NULL values; inspect NULL behavior."
        elif "strpos" in low:
            hint += (
                " SQLite uses instr(haystack, needle), with the same argument order."
            )
    elif "syntax error" in low or "unrecognized token" in low:
        code, hint = (
            "SQL_SYNTAX_ERROR",
            "Use SQLite syntax; for PostgreSQL `value::float8`, use CAST(value AS REAL).",
        )
    elif "no such column" in low or "ambiguous column" in low:
        code, hint = (
            "SQL_COLUMN_ERROR",
            "Read the exact column names with describe_table and qualify ambiguous columns.",
        )
    elif "no such table" in low:
        code, hint = (
            "SQL_TABLE_ERROR",
            "Confirm the database/table with list_tables or describe_table.",
        )
    elif (
        "not authorized" in low
        or "not readonly" in low
        or "read-only" in low
        or "disallowed statement" in low
    ):
        code, hint = (
            "SQL_READ_ONLY_REJECTED",
            "Only a single authorized read-only query is allowed.",
        )
    return {
        "error_type": code,
        "message": text,
        "recovery_hint": hint,
        "same_query_retry_recommended": False,
    }
