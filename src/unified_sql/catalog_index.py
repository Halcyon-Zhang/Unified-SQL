"""Build a read-only FTS catalog for an open-domain SQLite lake."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Dict, Optional

from .knowledge import load_knowledge


def cjk_bigrams(text: str) -> list[str]:
    return [run[index:index + 2]
            for run in re.findall(r"[\u3400-\u9fff]+", text)
            for index in range(len(run) - 1)]


def searchable_text(text: str) -> str:
    return text.replace("_", " ") + " " + " ".join(cjk_bigrams(text))


def build_catalog_index(databases: Dict[str, str], destination: Path, *,
                        knowledge_paths: Optional[Dict[str, str]] = None) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    knowledge_paths = knowledge_paths or {}
    fingerprint = "catalog-v4:" + json.dumps({
        "databases": [(name, str(Path(path).resolve()), Path(path).stat().st_size, Path(path).stat().st_mtime_ns)
                      for name, path in sorted(databases.items())],
        "knowledge": [(name, str(Path(path).resolve()), Path(path).stat().st_size, Path(path).stat().st_mtime_ns)
                      for name, path in sorted(knowledge_paths.items())],
    }, ensure_ascii=False)
    if destination.is_file():
        try:
            with sqlite3.connect(str(destination)) as index:
                if index.execute("SELECT value FROM catalog_meta WHERE key='fingerprint'").fetchone() == (fingerprint,):
                    return destination
        except sqlite3.DatabaseError:
            pass
    temporary = destination.with_suffix(".building.sqlite")
    if temporary.exists():
        temporary.unlink()
    try:
        with sqlite3.connect(str(temporary)) as index:
            index.execute("CREATE TABLE catalog_meta(key TEXT PRIMARY KEY, value TEXT)")
            index.execute("CREATE VIRTUAL TABLE catalog_fts USING fts5(namespace, table_name, column_names)")
            index.execute("CREATE VIRTUAL TABLE catalog_db_fts USING fts5(namespace, table_names, column_names)")
            index.execute("CREATE TABLE catalog_details(id INTEGER PRIMARY KEY, namespace TEXT NOT NULL, columns_json TEXT NOT NULL)")
            index.execute("CREATE INDEX catalog_details_namespace ON catalog_details(namespace)")
            index.execute("CREATE TABLE catalog_db_details(id INTEGER PRIMARY KEY, namespace TEXT NOT NULL, table_count INTEGER NOT NULL)")
            for namespace, path in sorted(databases.items()):
                annotations = (load_knowledge(str(knowledge_paths[namespace])).get("tables", {})
                               if namespace in knowledge_paths else {})
                with sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True) as source:
                    names = source.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' "
                        "AND name NOT LIKE 'sqlite_%' ORDER BY name"
                    ).fetchall()
                    all_tables = []
                    all_columns = []
                    for (table_name,) in names:
                        try:
                            columns = [str(row[0]) for row in source.execute(
                                "SELECT name FROM pragma_table_info(?)", (table_name,)
                            )]
                        except sqlite3.DatabaseError:
                            columns = []
                        annotated = annotations.get(str(table_name), {})
                        searchable_alias = str(annotated.get("display_name", ""))
                        searchable_columns = []
                        for col in columns:
                            info = annotated.get("columns", {}).get(col, {})
                            searchable_columns.append(searchable_text(col))
                            for key in ("display_name", "description", "value_description", "data_format"):
                                if info.get(key):
                                    searchable_columns.append(searchable_text(str(info[key])))
                        cursor = index.execute(
                            "INSERT INTO catalog_fts(namespace, table_name, column_names) VALUES(?,?,?)",
                            (searchable_text(namespace), searchable_text(str(table_name)) + " " + searchable_text(searchable_alias),
                             " ".join(searchable_columns)),
                        )
                        index.execute(
                            "INSERT INTO catalog_details(id, namespace, columns_json) VALUES(?,?,?)",
                            (cursor.lastrowid, namespace,
                             json.dumps([namespace, str(table_name), columns], ensure_ascii=False)),
                        )
                        all_tables.append(searchable_text(str(table_name)) + " " + searchable_text(searchable_alias))
                        all_columns.extend(searchable_columns)
                    cursor = index.execute(
                        "INSERT INTO catalog_db_fts(namespace, table_names, column_names) VALUES(?,?,?)",
                        (searchable_text(namespace), " ".join(all_tables), " ".join(all_columns)),
                    )
                    index.execute(
                        "INSERT INTO catalog_db_details(id, namespace, table_count) VALUES(?,?,?)",
                        (cursor.lastrowid, namespace, len(names)),
                    )
            index.execute("INSERT INTO catalog_meta VALUES('fingerprint', ?)", (fingerprint,))
        os.replace(str(temporary), str(destination))
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination
