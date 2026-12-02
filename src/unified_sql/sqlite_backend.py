from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
import hashlib
import json
import unicodedata
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from .scope import ColumnRef, ScopePolicy, TableRef
from .catalog_index import cjk_bigrams


# Concurrent sqlite3.connect and Connection.close on one file deadlock in the
# unix VFS: findReusableFd waits on the inode mutex while unixClose or WAL
# close holds it and waits for a lock an opener already owns.
# SQLITE_CONFIG_MULTITHREAD removes the process-wide library mutex and does
# not break this cycle. The query timeout never runs, because connect() has
# not returned yet. Serialize open and close per file. Queries stay outside
# the lock, so reads of different databases still run in parallel.
_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.Lock] = {}
_TLS = threading.local()
_DB_CACHE_MEMO: dict[str, str] = {}
# One connection per thread is enough for the query in hand. A large cache
# across hundreds of worker threads keeps tens of thousands of SQLite fds
# open and the HTTP server stops accepting new tool calls.
_DATA_CONN_LIMIT = 2


def resolved_db_path(raw: str) -> str:
    """Prefer a local replica under TEXT2SQL_DB_CACHE_DIR when the file exists."""
    original = str(Path(raw).expanduser().resolve())
    cached = _DB_CACHE_MEMO.get(original)
    if cached:
        return cached
    root = os.environ.get("TEXT2SQL_DB_CACHE_DIR", "").strip()
    chosen = original
    if root and not original.startswith(root.rstrip("/") + "/") and not original.startswith("/dockerdata/"):
        digest = hashlib.sha256(original.encode()).hexdigest()[:16]
        candidate = str(Path(root) / f"{digest}_{Path(original).name}")
        if Path(candidate).is_file():
            chosen = candidate
    _DB_CACHE_MEMO[original] = chosen
    return chosen


def _lock_key(target: str) -> str:
    return target.split("?", 1)[0].replace("file:", "")


def _lock_for(target: str) -> threading.Lock:
    key = _lock_key(target)
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
        return lock


@contextmanager
def _locks_for(paths: Sequence[str]) -> Iterator[None]:
    locks = [_lock_for(path) for path in sorted(set(paths))]
    for lock in locks:
        lock.acquire()
    try:
        yield
    finally:
        for lock in reversed(locks):
            lock.release()


@contextmanager
def _sqlite_connect(target: str, *, uri: bool) -> Iterator[sqlite3.Connection]:
    with _locks_for([target]):
        conn = sqlite3.connect(target, uri=uri, check_same_thread=False)
    try:
        yield conn
    finally:
        with _locks_for([target]):
            conn.close()


def _catalog_index_conn(path: Path) -> sqlite3.Connection:
    """Reuse a per-thread immutable handle; the FTS index is never written after build."""
    resolved = str(path.resolve())
    cache = getattr(_TLS, "catalog_conns", None)
    if cache is None:
        cache = {}
        _TLS.catalog_conns = cache
    conn = cache.get(resolved)
    if conn is None:
        with _locks_for([resolved]):
            conn = sqlite3.connect(
                f"file:{resolved}?mode=ro&immutable=1",
                uri=True,
                check_same_thread=False,
            )
        conn.execute("PRAGMA query_only=ON")
        cache[resolved] = conn
    return conn


READ_ONLY_PREFIXES = ("SELECT", "WITH", "PRAGMA", "EXPLAIN")
# Use SQLite's parser/authorizer, not keyword regexes: REPLACE(x,...) is a
# read-only string function; words such as DROP can appear inside literals.
_ALLOWED_READ_PRAGMAS = frozenset({
    "table_info", "table_xinfo", "foreign_key_list", "index_list", "index_info",
    "index_xinfo", "database_list", "table_list", "compile_options", "encoding",
    "user_version", "schema_version", "page_count", "freelist_count",
})
# These safe metadata PRAGMAs accept a table/index name in the second argument.
_PRAGMAS_WITH_LOOKUP_ARG = frozenset({
    "table_info", "table_xinfo", "foreign_key_list", "index_list", "index_info", "index_xinfo",
})


def _mask_sql_literals_and_comments(sql: str) -> str:
    """Blank SQL quotes and comments, preserving positions of code semicolons.

    This is only for basic statement framing. SQLite's own parser and the
    connection authorizer determine whether a query is actually read-only.
    """
    out = list(sql)
    i, n = 0, len(sql)
    while i < n:
        if sql.startswith("--", i):
            end = sql.find("\n", i)
            end = n if end < 0 else end
            for k in range(i, end): out[k] = " "
            i = end
            continue
        if sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            if end < 0:
                raise ValueError("unterminated SQL comment")
            for k in range(i, end + 2): out[k] = " "
            i = end + 2
            continue
        if sql[i] in ("'", '"', '`', '['):
            closing = ']' if sql[i] == '[' else sql[i]
            start = i
            i += 1
            closed = False
            while i < n:
                if sql[i] == closing:
                    if i + 1 < n and sql[i + 1] == closing:
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise ValueError("unterminated SQL literal or identifier")
            for k in range(start, i): out[k] = " "
            continue
        i += 1
    return "".join(out)


def _read_only_authorizer(action: int, arg1: Any, arg2: Any, db: Any, source: Any) -> int:
    """Allow only SELECT queries and a small safe subset of introspection PRAGMAs.

    Registered after the trusted runner mounts authorized DBs and switches
    query_only on, so user SQL cannot ATTACH/DETACH or alter access policy.
    """
    if action == sqlite3.SQLITE_PRAGMA:
        pragma = str(arg1 or '').lower()
        return (sqlite3.SQLITE_OK if pragma in _ALLOWED_READ_PRAGMAS and
                (arg2 is None or pragma in _PRAGMAS_WITH_LOOKUP_ARG)
                else sqlite3.SQLITE_DENY)
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
    if hasattr(sqlite3, "SQLITE_RECURSIVE"):
        allowed.add(sqlite3.SQLITE_RECURSIVE)
    if action == sqlite3.SQLITE_FUNCTION and str(arg2 or arg1 or '').lower() == "load_extension":
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def quote_identifier(identifier: str) -> str:
    return '"' + str(identifier).replace('"', '""') + '"'


def normalize_scope_namespace_references(query: str, namespaces: Sequence[str]) -> str:
    """Quote unsafe scope namespaces without rewriting strings or identifiers.

    SQLite requires an attached database alias such as ``sqlite-sakila`` to be
    quoted. LLMs commonly emit the otherwise natural
    ``sqlite-sakila.payment`` form. This small lexer repairs only exact scope
    namespaces outside SQL string/identifier quotes; it is not a general SQL
    rewriter and cannot expand the set of databases available to a query.
    """
    unsafe = sorted(
        {
            str(namespace)
            for namespace in namespaces
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", str(namespace))
        },
        key=len,
        reverse=True,
    )
    if not unsafe:
        unsafe = [str(namespace) for namespace in namespaces]

    # TACO and a few open-data exporters emit the whole physical reference as
    # one quoted identifier: "namespace.table". SQLite ATTACH exposes it as
    # two identifiers, so canonicalize that spelling before the lexer below.
    # Table names in this corpus do not contain double quotes; the escaped form
    # is still accepted for completeness.
    sql_input = str(query)
    for namespace in sorted(unsafe, key=len, reverse=True):
        pattern = re.compile(r'"' + re.escape(namespace) + r'\.((?:""|[^"])*)"')
        def split_qualified(match: re.Match[str], current: str = namespace) -> str:
            table = match.group(1).replace('""', '"')
            return quote_identifier(current) + "." + quote_identifier(table)
        sql_input = pattern.sub(split_qualified, sql_input)

    sql = sql_input
    out: List[str] = []
    index = 0
    quote: Optional[str] = None
    closing = {"[": "]", "'": "'", '"': '"', "`": "`"}
    while index < len(sql):
        char = sql[index]
        if quote is not None:
            out.append(char)
            if char == closing[quote]:
                # SQL escapes quote characters by doubling them.
                if index + 1 < len(sql) and sql[index + 1] == char and quote != "[":
                    out.append(sql[index + 1])
                    index += 2
                    continue
                quote = None
            index += 1
            continue
        if char in closing:
            quote = char
            out.append(char)
            index += 1
            continue

        matched = False
        for namespace in unsafe:
            end = index + len(namespace)
            before_ok = index == 0 or not (sql[index - 1].isalnum() or sql[index - 1] in "_$")
            after = sql[end:]
            if (
                before_ok
                and sql[index:end].lower() == namespace.lower()
                and re.match(r"\s*\.", after)
            ):
                out.append(quote_identifier(namespace))
                index = end
                matched = True
                break
        if not matched:
            out.append(char)
            index += 1
    return "".join(out)


def ensure_read_only_sql(query: str) -> str:
    sql = str(query or '').strip()
    code = _mask_sql_literals_and_comments(sql)
    if not re.match(r"\s*(?:SELECT|WITH|PRAGMA|EXPLAIN)\b", code, re.IGNORECASE):
        raise ValueError("only read-only SELECT/WITH/PRAGMA/EXPLAIN SQL is allowed")
    # Ignore semicolons inside quoted strings/identifiers/comments; a trailing
    # terminator is allowed, but scripts containing more SQL are not.
    separators = [idx for idx, char in enumerate(code) if char == ';']
    if len(separators) > 1 or (separators and code[separators[0] + 1:].strip()):
        raise ValueError("multiple SQL statements are not allowed")
    return sql.rstrip(';').strip()


def referenced_namespaces(sql: str, namespaces: Sequence[str]) -> List[str]:
    """Find qualified database names, ignoring text literals and SQL comments."""
    visible = []
    index = 0
    while index < len(sql):
        if sql[index] == "'":
            index += 1
            while index < len(sql):
                if sql[index] == "'":
                    index += 1
                    if index < len(sql) and sql[index] == "'":
                        index += 1
                        continue
                    break
                index += 1
            visible.append(" ")
        elif sql.startswith("--", index):
            end = sql.find("\n", index)
            index = len(sql) if end < 0 else end
            visible.append(" ")
        elif sql.startswith("/*", index):
            end = sql.find("*/", index + 2)
            index = len(sql) if end < 0 else end + 2
            visible.append(" ")
        else:
            visible.append(sql[index])
            index += 1
    searchable = "".join(visible)
    found = []
    for namespace in namespaces:
        quoted = re.escape(quote_identifier(namespace))
        plain = re.escape(namespace)
        if re.search(rf"(?<![\w])(?:{quoted}|{plain})\s*\.", searchable, re.IGNORECASE):
            found.append(namespace)
    return found


class SQLiteScopeBackend:
    """Execute one SQL statement over one or more attached SQLite databases."""

    def __init__(self, scope: ScopePolicy, *, timeout_seconds: float = 30.0, max_rows: int = 100):
        scope.validate()
        self.scope = scope
        self.timeout_seconds = max(0.01, float(timeout_seconds))
        self.max_rows = max(1, int(max_rows))

    def _run_bounded(self, conn: sqlite3.Connection, fn):
        """Stop work after timeout_seconds of wall time.

        The SQLite progress handler only runs between VM instructions, so a
        read blocked on disk never notices the deadline. interrupt() is safe
        to call from another thread and unblocks that wait.
        """
        finished = threading.Event()

        def _watch() -> None:
            if not finished.wait(self.timeout_seconds):
                try:
                    conn.interrupt()
                except Exception:
                    pass

        watcher = threading.Thread(target=_watch, name="sqlite-query-timeout", daemon=True)
        watcher.start()
        try:
            return fn()
        finally:
            finished.set()

    def _attach_budget(self, namespaces: Optional[Sequence[str]] = None) -> List[str]:
        """Attach only the databases needed by this operation."""
        if namespaces is not None:
            unknown = [name for name in namespaces if name not in self.scope.databases]
            if unknown:
                raise ValueError(f"namespace not in scope: {unknown[0]}")
        chosen = list(dict.fromkeys(namespaces if namespaces is not None else self.scope.databases))
        # SQLite normally permits only ten attached databases. The single-file
        # path also attaches its namespace, so it has the same one-slot budget.
        if len(chosen) > 10:
            raise ValueError("query references more than 10 databases; split the query")
        return chosen

    def _open_scope_connection(self, chosen: Sequence[str], paths: Sequence[str]) -> sqlite3.Connection:
        with _locks_for(paths):
            if len(chosen) == 1:
                namespace = chosen[0]
                path = paths[0]
                conn = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True, check_same_thread=False)
                try:
                    # Keep the database available as ``main`` for ordinary Spider/BIRD
                    # SQL, and also expose its stable scope namespace.  This makes the
                    # execution contract uniform: qualified names work in both single-
                    # and cross-database modes, while existing unqualified SQL remains
                    # fully compatible.
                    conn.execute(f"ATTACH DATABASE ? AS {quote_identifier(namespace)}", (path,))
                    conn.execute("PRAGMA query_only=ON")
                except Exception:
                    conn.close()
                    raise
            else:
                conn = sqlite3.connect(":memory:", check_same_thread=False)
                try:
                    for namespace, path in zip(chosen, paths):
                        # URI filenames in ATTACH are not supported by every Python-
                        # bundled SQLite version.  Attach the resolved path and turn
                        # on connection-wide query_only before exposing the handle.
                        conn.execute(f"ATTACH DATABASE ? AS {quote_identifier(namespace)}", (path,))
                    conn.execute("PRAGMA query_only=ON")
                except Exception:
                    conn.close()
                    raise
        conn.set_authorizer(_read_only_authorizer)
        try:
            conn.execute("PRAGMA mmap_size=268435456")
            conn.execute("PRAGMA temp_store=MEMORY")
        except sqlite3.Error:
            pass
        return conn

    @contextmanager
    def connection(self, namespaces: Optional[Sequence[str]] = None) -> Iterator[sqlite3.Connection]:
        chosen = self._attach_budget(namespaces)
        paths = [
            resolved_db_path(self.scope.databases[namespace])
            for namespace in chosen
        ]
        key: Tuple[Tuple[str, str], ...] = tuple(zip(chosen, paths))
        cache: OrderedDict = getattr(_TLS, "data_conns", None)
        if cache is None:
            cache = OrderedDict()
            _TLS.data_conns = cache
        conn = cache.get(key)
        if conn is not None:
            cache.move_to_end(key)
            yield conn
            return
        conn = self._open_scope_connection(chosen, paths)
        cache[key] = conn
        cache.move_to_end(key)
        while len(cache) > _DATA_CONN_LIMIT:
            old_key, old_conn = cache.popitem(last=False)
            old_paths = [path for _namespace, path in old_key]
            with _locks_for(old_paths):
                try:
                    old_conn.close()
                except Exception:
                    pass
        yield conn

    def list_databases(self) -> List[Dict[str, Any]]:
        return [
            {"namespace": namespace, "path": path, "engine": "sqlite"}
            for namespace, path in self.scope.databases.items()
        ]

    def list_tables(self, namespace: Optional[str] = None) -> List[TableRef]:
        namespaces = [namespace] if namespace else list(self.scope.databases)
        unknown = [name for name in namespaces if name not in self.scope.databases]
        if unknown:
            raise ValueError(f"namespace not in scope: {unknown[0]}")
        tables: List[TableRef] = []
        for current in namespaces:
            with self.connection([current]) as conn:
                schema = "main"
                rows = conn.execute(
                    f"SELECT name FROM {schema}.sqlite_master "
                    "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
                tables.extend(TableRef(namespace=current, name=str(row[0])) for row in rows)
        return tables

    def list_table_names_page(self, namespace: str, page_size: int = 50,
                              after: str = "") -> tuple[list[str], bool]:
        """True SQL-side keyset pagination; never enumerate the full table catalog."""
        if namespace not in self.scope.databases:
            raise ValueError(f"namespace not in scope: {namespace}")
        size = max(1, min(int(page_size), 100))
        with self.connection([namespace]) as conn:
            # Count table metadata, not table rows. This is inexpensive even when
            # the underlying business tables contain millions of records.
            total_tables = int(conn.execute(
                "SELECT COUNT(*) FROM main.sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchone()[0])
            rows = conn.execute(
                "SELECT name FROM main.sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name > ? "
                "ORDER BY name LIMIT ?", (str(after), size + 1)
            ).fetchall()
        return [str(row[0]) for row in rows[:size]], len(rows) > size, total_tables

    def search_catalog(self, query: str, limit: int = 10, *, namespace: Optional[str] = None,
                       search_queries: Optional[Sequence[str]] = None,
                       level: str = "table", offset: Optional[int] = None) -> Dict[str, Any]:
        """Search a bounded catalog shortlist, optionally within a selected database.

        Multiple short queries use reciprocal-rank fusion. This keeps one broad
        phrase from monopolizing the result list and lets the agent ask for
        several likely entity/column names in a single tool call.
        """
        if level not in ("table", "database"):
            raise ValueError("level must be table or database")
        if namespace is not None and namespace not in self.scope.databases:
            raise ValueError(f"namespace not in scope: {namespace}")
        if namespace is not None and level == "database":
            raise ValueError("namespace filter is only valid for table search")
        queries = list(dict.fromkeys([str(query or "").strip(), *(
            str(item).strip() for item in (search_queries or []))]))
        queries = [item for item in queries if item][:12]
        if not queries:
            raise ValueError("search query needs at least one meaningful term")
        def query_terms(text: str) -> list[str]:
            terms = [part.casefold() for part in re.findall(
                r"[\w]+", unicodedata.normalize("NFKC", text)) if len(part) > 1]
            terms += cjk_bigrams(text)
            return list(dict.fromkeys(terms + [term[:-1] for term in terms
                                                if term.endswith("s") and len(term) > 4]))
        terms = query_terms(queries[0])
        if not any(query_terms(item) for item in queries):
            raise ValueError("search query needs at least one meaningful term")
        safe_limit = max(1, min(int(limit), 30))
        start = max(0, int(offset or 0))
        # Use a stable retrieval window for every page, so RRF ranks cannot
        # change between pages as additional per-query candidates enter.
        # Omitting offset retains the legacy top-30 candidate window.
        retrieval_window = 300 if offset is not None else 30
        index_path = Path(str(self.scope.metadata.get("catalog_index_path") or ""))
        if index_path.is_file():
            index = _catalog_index_conn(index_path)
            scores: Dict[str, float] = {}
            records: Dict[str, tuple] = {}
            query_hits: Dict[str, list] = {}
            total = 0
            for qi, item in enumerate(queries):
                item_terms = query_terms(item)
                if not item_terms:
                    continue
                fts_query = " OR ".join('"' + term.replace('"', '""') + '"*'
                                        for term in item_terms[:16])
                if level == "database":
                    rows = index.execute(
                        "SELECT d.namespace, d.table_count, bm25(catalog_db_fts, 5.0, 2.0, 0.3) AS rank "
                        "FROM catalog_db_fts JOIN catalog_db_details d ON d.id=catalog_db_fts.rowid "
                        "WHERE catalog_db_fts MATCH ? ORDER BY rank, d.namespace LIMIT ?", (fts_query, retrieval_window),
                    ).fetchall()
                else:
                    where = " AND d.namespace=?" if namespace is not None else ""
                    rows = index.execute(
                        "SELECT d.columns_json, bm25(catalog_fts, 2.0, 5.0, 1.0) AS rank "
                        "FROM catalog_fts JOIN catalog_details d ON d.id=catalog_fts.rowid "
                        "WHERE catalog_fts MATCH ?" + where + " ORDER BY rank, d.id LIMIT ?",
                        (fts_query, namespace, retrieval_window) if namespace is not None else (fts_query, retrieval_window),
                    ).fetchall()
                total += len(rows)
                for rank, row in enumerate(rows):
                    key = str(row[0]) if level == "database" else str(row[0])
                    scores[key] = scores.get(key, 0.0) + (1.0 if qi == 0 else 1.5) / (10 + rank)
                    records[key] = row
                    query_hits.setdefault(key, []).append({"query": item, "rank": rank + 1})
            rrf_ranked = sorted(scores, key=lambda key: (-scores[key], key))
            # Keep the ranking score as the routing decision.  Query
            # coverage is exposed below as evidence, but reserving a slot
            # for every phrase can push a high-confidence database/table
            # out of top-k when the phrase set contains synonyms or broad
            # terms.  The agent can use matched_queries and the evidence
            # card to decide whether to issue a second, narrower search.
            ranked_full = rrf_ranked
            ranked = ranked_full[start:start + safe_limit]
            results = []
            for key in ranked:
                record = records[key]
                if level == "database":
                    namespace = record[0]
                    representative_tables = []
                    # A database name and table count are too weak a routing
                    # signal at lake scale. Add a tiny evidence card made of
                    # top table/column matches; this is still catalog metadata,
                    # not a schema dump or a data read.
                    seen_table_keys = set()
                    for item in queries:
                        item_terms = query_terms(item)
                        if not item_terms:
                            continue
                        item_fts = " OR ".join('"' + term.replace('"', '""') + '"*'
                                               for term in item_terms[:16])
                        table_rows = index.execute(
                            "SELECT d.columns_json, bm25(catalog_fts, 2.0, 5.0, 1.0) AS rank "
                            "FROM catalog_fts JOIN catalog_details d ON d.id=catalog_fts.rowid "
                            "WHERE catalog_fts MATCH ? AND d.namespace=? ORDER BY rank LIMIT 4",
                            (item_fts, namespace),
                        ).fetchall()
                        for table_row in table_rows:
                            current_namespace, table_name, columns = json.loads(table_row[0])
                            table_key = (current_namespace, table_name)
                            if table_key in seen_table_keys:
                                continue
                            seen_table_keys.add(table_key)
                            representative_tables.append({
                                "table": table_name,
                                "matched_columns": [col for col in columns
                                                     if any(term in col.casefold() for term in item_terms)][:8],
                                "matched_query": item,
                                "rank": round(float(table_row[1] or 0), 5),
                            })
                            if len(representative_tables) >= 8:
                                break
                        if len(representative_tables) >= 8:
                            break
                    results.append({"namespace": record[0], "table_count": record[1],
                                    "score": round(scores[key], 5),
                                    "matched_queries": query_hits.get(key, []),
                                    "query_coverage": len(query_hits.get(key, [])),
                                    "best_query_rank": min((h["rank"] for h in query_hits.get(key, [])), default=None),
                                    "representative_tables": representative_tables})
                else:
                    current_namespace, table_name, columns = json.loads(record[0])
                    matched_queries = query_hits.get(key, [])
                    all_terms = {term for item in queries for term in query_terms(item)}
                    results.append({
                        "namespace": current_namespace,
                        "table": table_name,
                        "matched_columns": [col for col in columns if any(term in col.casefold() for term in all_terms)][:8],
                        "column_count": len(columns),
                        "score": round(scores[key], 5),
                        "matched_queries": matched_queries,
                        "query_coverage": len(matched_queries),
                        "best_query_rank": min((h["rank"] for h in matched_queries), default=None),
                    })
            return {"scope_id": self.scope.scope_id, "query": query,
                    "indexed": True, "level": level, "namespace_filter": namespace,
                    "offset": start, "has_more": start + safe_limit < len(scores),
                    "next_offset": start + safe_limit if start + safe_limit < len(scores) else None,
                    "candidate_window_per_query": retrieval_window,
                    "catalog_exhausted": False,
                    "total_matches": len(scores), "results": results}
        if level == "database" or search_queries:
            raise ValueError("database and multi-query search require a catalog index")
        matches = []
        scanned = 0
        for namespace in self.scope.databases:
            with self.connection([namespace]) as conn:
                names = conn.execute(
                    "SELECT name FROM main.sqlite_master WHERE type='table' "
                    "AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
                for (table_name,) in names:
                    scanned += 1
                    try:
                        columns = [str(row[1]) for row in conn.execute(
                            f"PRAGMA main.table_info({quote_identifier(table_name)})"
                        )]
                    except sqlite3.DatabaseError:
                        # A broken view/virtual table definition in one source
                        # must not take down discovery for the entire lake.
                        columns = []
                    db_text = namespace.casefold().replace("_", " ")
                    table_text = str(table_name).casefold().replace("_", " ")
                    column_text = " ".join(columns).casefold().replace("_", " ")
                    score = sum(2 if term in db_text else 0 for term in terms)
                    score += sum(5 if term in table_text else 0 for term in terms)
                    score += sum(1 if term in column_text else 0 for term in terms)
                    if score:
                        matches.append((score, namespace, str(table_name), columns))
        matches.sort(key=lambda item: (-item[0], item[1], item[2]))
        return {
            "scope_id": self.scope.scope_id,
            "query": query,
            "scanned_tables": scanned,
            "total_matches": len(matches),
            "offset": start, "has_more": start + safe_limit < len(matches),
            "results": [
                {"namespace": ns, "table": table,
                 "matched_columns": [col for col in columns if any(term in col.casefold() for term in terms)][:8],
                 "column_count": len(columns), "score": score}
                for score, ns, table, columns in matches[start:start + safe_limit]
            ],
        }

    def get_schema(self, namespace: str, table_names: Optional[Sequence[str]] = None) -> List[TableRef]:
        if namespace not in self.scope.databases:
            raise ValueError(f"namespace not in scope: {namespace}")
        selected = set(table_names or [])
        result: List[TableRef] = []
        with self.connection([namespace]) as conn:
            if selected:
                # Query only requested tables: a lake with a million unrelated tables
                # must not enumerate all of them to inspect one selected table.
                placeholders = ",".join("?" for _ in selected)
                existing = conn.execute(
                    f"SELECT name FROM main.sqlite_master WHERE type IN ('table','view') "
                    f"AND name IN ({placeholders})", tuple(sorted(selected))
                ).fetchall()
                found = {str(row[0]) for row in existing}
                missing = selected - found
                if missing:
                    raise ValueError(f"table not found in {namespace}: {sorted(missing)[0]}")
                available = [TableRef(namespace=namespace, name=name) for name in sorted(found)]
            else:
                rows = conn.execute(
                    "SELECT name FROM main.sqlite_master "
                    "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
                available = [TableRef(namespace=namespace, name=str(row[0])) for row in rows]
            for table in available:
                quoted_table = quote_identifier(table.name)
                rows = conn.execute(f"PRAGMA main.table_info({quoted_table})").fetchall()
                columns = tuple(
                    ColumnRef(
                        name=str(row[1]),
                        data_type=str(row[2] or ""),
                        not_null=bool(row[3]),
                        primary_key=bool(row[5]),
                    )
                    for row in rows
                )
                result.append(TableRef(namespace=namespace, name=table.name, columns=columns))
        return result

    def get_foreign_keys(
        self, namespace: str, table_names: Optional[Sequence[str]] = None
    ) -> List[Dict[str, str]]:
        """Return declared SQLite foreign keys in a compact canonical form."""
        if namespace not in self.scope.databases:
            raise ValueError(f"namespace not in scope: {namespace}")
        selected = set(table_names or [])
        result: List[Dict[str, str]] = []
        with self.connection([namespace]) as conn:
            if selected:
                placeholders = ",".join("?" for _ in selected)
                found = {str(row[0]) for row in conn.execute(
                    f"SELECT name FROM main.sqlite_master WHERE type IN ('table','view') "
                    f"AND name IN ({placeholders})", tuple(sorted(selected))
                ).fetchall()}
                missing = selected - found
                if missing:
                    raise ValueError(f"table not found in {namespace}: {sorted(missing)[0]}")
                available = [TableRef(namespace=namespace, name=name) for name in sorted(found)]
            else:
                rows = conn.execute(
                    "SELECT name FROM main.sqlite_master "
                    "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
                available = [TableRef(namespace=namespace, name=str(row[0])) for row in rows]
            for table in available:
                rows = conn.execute(
                    f"PRAGMA main.foreign_key_list({quote_identifier(table.name)})"
                ).fetchall()
                result.extend(
                    {
                        "from_table": table.name,
                        "from_column": str(row[3]),
                        "to_table": str(row[2]),
                        "to_column": str(row[4]),
                    }
                    for row in rows
                )
        return result

    def sample_rows(self, namespace: str, table_name: str, limit: int = 5) -> Dict[str, Any]:
        safe_limit = max(1, min(int(limit), 20))
        self.get_schema(namespace, [table_name])
        prefix = f"{quote_identifier(namespace)}." if len(self.scope.databases) > 1 else ""
        return self.execute(f"SELECT * FROM {prefix}{quote_identifier(table_name)} LIMIT {safe_limit}")

    def query_connection(self, sql: str):
        """Resolve the same SQLite bindings for interactive and offline execution."""
        # All names remain available to discovery; only referenced files are
        # attached for this query, so a 30+ database lake works on stock SQLite.
        referenced = referenced_namespaces(sql, list(self.scope.databases))
        # Constant/CTE calculations (SELECT 1, SELECT strftime(...)) do not
        # refer to business tables and should work even in a huge lake. With
        # no referenced namespace mount an EMPTY database: ordinary bare table
        # references fail closed, rather than silently binding a random DB.
        no_namespace_in_large_lake = not referenced and len(self.scope.databases) > 10
        if no_namespace_in_large_lake and re.search(r"(?i)\bsqlite_(?:master|schema)\b", sql):
            raise ValueError("large lake queries must qualify system tables as namespace.sqlite_master")
        return self.connection([] if no_namespace_in_large_lake else (referenced or None))

    def execute(self, query: str, *, count_rows: bool = True) -> Dict[str, Any]:
        sql = ensure_read_only_sql(
            normalize_scope_namespace_references(query, self.scope.databases)
        )
        deadline = time.monotonic() + self.timeout_seconds
        try:
            with self.query_connection(sql) as conn:
                def _query():
                    conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 10_000)
                    cursor = conn.cursor()
                    try:
                        cursor.execute(sql)
                        fetched = cursor.fetchmany(self.max_rows + 1)
                        columns = [item[0] for item in cursor.description] if cursor.description else []
                    finally:
                        cursor.close()
                    truncated = len(fetched) > self.max_rows
                    preview = fetched[: self.max_rows]
                    total = len(fetched)
                    count_complete = True
                    if truncated:
                        count_complete = False
                        total = len(preview)
                        if count_rows:
                            counter = conn.cursor()
                            try:
                                counter.execute(f"SELECT COUNT(*) FROM ({sql})")
                                total = int(counter.fetchone()[0])
                                count_complete = True
                            except Exception:
                                pass
                            finally:
                                counter.close()
                    return columns, preview, total, truncated, count_complete

                columns, preview, total, truncated, count_complete = self._run_bounded(conn, _query)
        except sqlite3.OperationalError as exc:
            if (
                "no such table" in str(exc).lower()
                and len(self.scope.databases) > 10
                and not referenced_namespaces(sql, list(self.scope.databases))
            ):
                raise ValueError("large lake queries must qualify business tables as namespace.table") from exc
            raise
        return {
            "scope_id": self.scope.scope_id,
            "columns": columns,
            "rows": preview,
            "row_count": total,
            "truncated": truncated,
            "row_count_complete": count_complete,
        }
