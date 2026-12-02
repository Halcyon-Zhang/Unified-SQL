"""The paper's tool interface. SQLite access uses a server-selected scope."""

from __future__ import annotations

import asyncio
import base64
import bisect
from concurrent.futures import ThreadPoolExecutor
import functools
import hashlib
import json
import sqlite3

from .knowledge import table_knowledge


def _object(**properties):
    return {
        "type": "object",
        "properties": {
            name: {"type": kind, "description": text, **spec}
            for name, (kind, text, _, spec) in properties.items()
        },
        "required": [
            name for name, (_, _, required, _) in properties.items() if required
        ],
        "additionalProperties": False,
    }


def _arg(kind, text, *, required=False, **spec):
    return kind, text, required, spec


def _function(name, description, **params):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": _object(**params),
        },
    }


_DB = _arg(
    "string",
    "SQL database identifier from the visible catalog or supplied scope.",
    required=True,
)
_TABLE = _arg("string", "Original SQL table name.", required=True)
_PAGE = _arg(
    "integer", "Maximum items per page, 1–100 (default 50).", minimum=1, maximum=100
)
_CURSOR = _arg("string", "Exact next_cursor from the previous page. Omit for page one.")
_SEARCH = {
    "query": _arg(
        "string", "Short entity, table, column or topic phrase.", required=True
    ),
    "queries": _arg(
        "array",
        "Optional alternative short search phrases for rank fusion.",
        maxItems=11,
        items={"type": "string"},
    ),
    "page_size": _arg(
        "integer", "Maximum hits per page, 1–30 (default 10).", minimum=1, maximum=30
    ),
    "offset": _arg(
        "integer", "Pass the returned next_offset to request the next page.", minimum=0
    ),
}
_SQL = _arg(
    "string",
    "One read-only SELECT or WITH query. Qualify physical tables as database.table.",
    required=True,
)

FUNCTION_TOOLS = [
    _function(
        "list_databases",
        "Page through every authorized database name; catalog search is independent.",
        page_size=_PAGE,
        cursor=_CURSOR,
    ),
    _function(
        "search_databases",
        "Find likely databases. The ranked evidence cards include matched tables and columns. "
        "Search matches are a shortlist. Browse with list_databases if needed.",
        **_SEARCH,
    ),
    _function(
        "list_tables",
        "Page through SQL table names in one database. Returns total_tables and continuation. "
        "Use describe_table to inspect columns. Human-readable aliases are supplied as annotations.",
        database=_DB,
        page_size=_PAGE,
        cursor=_CURSOR,
    ),
    _function(
        "search_tables",
        "Find relevant tables with matched column names. Optionally restrict to one database. "
        "For comprehensive browsing use list_tables.",
        database=_arg("string", "Optional authorized database filter."),
        **_SEARCH,
    ),
    _function(
        "describe_table",
        "Inspect paginated SQLite column names, types, keys and available descriptions. "
        "Use the original SQL names. Follow next_cursor for wider tables.",
        database=_DB,
        table=_TABLE,
        page_size=_arg(
            "integer", "Maximum columns, 1–200 (default 100).", minimum=1, maximum=200
        ),
        cursor=_CURSOR,
    ),
    _function(
        "sample_rows",
        "Preview example records to inspect actual values and formats. Use execute_sql for "
        "finding, filtering, counting and aggregating.",
        database=_DB,
        table=_TABLE,
        limit=_arg("integer", "Sample rows, 1–20 (default 5).", minimum=1, maximum=20),
    ),
    _function(
        "execute_sql",
        "Execute one read-only SQL query within the authorized scope. Inspect its preview, "
        "columns and completion flags to verify or repair your solution.",
        sql=_SQL,
    ),
    _function(
        "submit_sql",
        "Submit the final executable SELECT or WITH. A supported conflict may request one "
        "review before acceptance.",
        sql=_SQL,
        reasoning=_arg(
            "string",
            "Short explanation of verification or why the candidate is retained.",
        ),
    ),
]


def _page_size(size, maximum):
    if not 1 <= int(size) <= maximum:
        raise ValueError(f"page_size must be between 1 and {maximum}")
    return int(size)


def _cursor(cursor, context, *, encode=False):
    key = hashlib.sha256(context.encode()).hexdigest()
    if encode:
        raw = json.dumps(
            {"context": key, "after": cursor}, separators=(",", ":")
        ).encode()
        return base64.urlsafe_b64encode(raw).decode().rstrip("=")
    if not cursor:
        return ""
    try:
        data = json.loads(
            base64.urlsafe_b64decode(cursor.encode() + b"=" * (-len(cursor) % 4))
        )
        if data.get("context") != key or not isinstance(data.get("after"), str):
            raise ValueError
        return data["after"]
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid page cursor. Omit cursor to restart paging.") from exc


def _next_page(names, more, context):
    return {
        "has_more": more,
        "next_cursor": _cursor(str(names[-1]), context, encode=True)
        if more and names
        else None,
    }


class ToolPools:
    def __init__(self, workers=64):
        self.sql = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sql")
        self.metadata = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="catalog"
        )

    def close(self):
        self.sql.shutdown()
        self.metadata.shutdown()


class DatabaseTools:
    """Expose only configured read-only operations for this question's scope."""

    def __init__(self, backend, pools):
        self.backend = backend
        self.scope = backend.scope
        self.pools = pools
        self.operations = {
            tool["function"]["name"]: getattr(self, tool["function"]["name"])
            for tool in FUNCTION_TOOLS[:-1]
        }

    async def execute_tool(self, name, args):
        params = dict(args)
        scope_id = params.pop("scope_id", self.scope.scope_id)
        if scope_id != self.scope.scope_id or name not in self.operations:
            return {"code": 1, "message": "Tool or scope is not available"}
        pool = self.pools.sql if name == "execute_sql" else self.pools.metadata
        try:
            result = await asyncio.get_running_loop().run_in_executor(
                pool, functools.partial(self.operations[name], **params)
            )
            return {"code": 0, "data": {"result": result}}
        except (ValueError, TypeError, sqlite3.Error, OverflowError) as exc:
            message = str(exc)
            for path in self.scope.databases.values():
                message = message.replace(path, "<database>")
            return {"code": 1, "message": message}

    def list_databases(self, page_size=50, cursor=None):
        names = sorted(self.scope.databases)
        context = f"{self.scope.scope_id}:dbs"
        start = bisect.bisect_right(names, _cursor(cursor, context)) if cursor else 0
        page = names[start : start + _page_size(page_size, 100)]
        return {
            "total_databases": len(names),
            "databases": page,
            **_next_page(page, start + len(page) < len(names), context),
        }

    def list_tables(self, database, page_size=50, cursor=None):
        context = f"{self.scope.scope_id}:tables:{database}"
        names, more, total = self.backend.list_table_names_page(
            database, _page_size(page_size, 100), _cursor(cursor, context)
        )
        aliases = {}
        for name in names:
            _, meta = table_knowledge(self.scope.metadata, database, name)
            if meta.get("display_name"):
                aliases[name] = meta["display_name"]
        return {
            "database": database,
            "total_tables": total,
            "returned_count": len(names),
            "tables": names,
            **(
                {"display_names": aliases, "display_names_are_sql_identifiers": False}
                if aliases
                else {}
            ),
            **_next_page(names, more, context),
        }

    def describe_table(self, database, table, page_size=100, cursor=None):
        structure = self.backend.get_schema(database, [table])[0]
        fields = structure.columns
        context = f"{self.scope.scope_id}:columns:{database}:{table}"
        start = int(_cursor(cursor, context)) + 1 if cursor else 0
        if cursor and not 0 <= start < len(fields):
            raise ValueError("Expired column cursor")
        subset = fields[start : start + _page_size(page_size, 200)]
        stop = start + len(subset)
        keys = self.backend.get_foreign_keys(database, [table])
        _, meta = table_knowledge(self.scope.metadata, database, table)
        annotations = [
            {"column": col.name, **meta["columns"][col.name]}
            for col in subset
            if meta.get("columns", {}).get(col.name)
        ]
        return {
            "database": database,
            "table": table,
            "column_count": len(fields),
            "columns": [[col.name, col.data_type] for col in subset],
            "primary_key": [col.name for col in fields if col.primary_key],
            "foreign_keys": [
                [k["from_column"], k["to_table"], k["to_column"]] for k in keys
            ],
            "not_null": [col.name for col in subset if col.not_null],
            "column_range": [start, stop],
            "complete": stop >= len(fields),
            **_next_page([stop - 1], stop < len(fields), context),
            **(
                {"table_display_name": meta["display_name"]}
                if meta.get("display_name")
                else {}
            ),
            **({"column_annotations": annotations} if annotations else {}),
            **(
                {"annotated_primary_key": meta["annotated_primary_key"]}
                if meta.get("annotated_primary_key")
                else {}
            ),
            **(
                {
                    "annotated_foreign_keys": meta["annotated_foreign_keys"],
                    "annotated_foreign_keys_are_declared_constraints": False,
                }
                if meta.get("annotated_foreign_keys")
                else {}
            ),
        }

    def sample_rows(self, database, table, limit=5):
        result = self.backend.sample_rows(database, table, min(20, max(1, int(limit))))
        return {
            "database": database,
            "table": table,
            "columns": result.get("columns", []),
            "rows": result.get("rows", []),
            "preview_only": True,
        }

    def _search(self, query, queries, page_size, offset, *, level, database=None):
        if queries is not None and not isinstance(queries, list):
            raise ValueError("queries must be a list of short phrases")
        alternatives = [str(q)[:256] for q in (queries or [])[:11]]
        return self.backend.search_catalog(
            str(query)[:256],
            _page_size(page_size, 30),
            namespace=database,
            search_queries=alternatives,
            level=level,
            offset=max(0, int(offset)),
        )

    def search_databases(self, query, queries=None, page_size=10, offset=0):
        return self._search(query, queries, page_size, offset, level="database")

    def search_tables(self, query, database=None, queries=None, page_size=10, offset=0):
        return self._search(
            query, queries, page_size, offset, level="table", database=database
        )

    def execute_sql(self, sql):
        return self.backend.execute(sql, count_rows=False)
