"""Trusted benchmark annotations for the shared SQLite Text2SQL tools.

BIRD database_description CSV and Spider 1.0 tables.json are DATA, not instructions.
They are only read from paths configured by the benchmark preparation step;
LLM arguments cannot choose a file or fetch another dataset's annotations.
"""
from __future__ import annotations

import csv
import io
import json
from functools import lru_cache
from pathlib import Path
from typing import Any


def _key(s: Any) -> str:
    return str(s or "").strip().casefold()


def _clean(record: dict) -> dict:
    return {str(k or "").strip().lower().replace(" ", "_"): str(v or "").strip()
            for k, v in record.items() if k is not None}


def _field(row: dict, *names: str) -> str:
    return next((row[name] for name in names if row.get(name)), "")


def _read_description(path: Path) -> str:
    """BIRD description CSVs are mostly UTF-8; a few use Windows-1252 punctuation."""
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def bird_annotations(description_dir: Path, real_tables: dict[str, list[str]]) -> dict:
    """Build table/column keyed metadata; never infer a column match across tables.

    real_tables maps the SQLite table's original name to its original column names.
    A BIRD CSV typically has column_name, column_description and value_description;
    some releases add data_format, column_type and/or an unhelpful value_description.
    """
    description_dir = Path(description_dir)
    output: dict[str, Any] = {"dataset": "bird", "tables": {}}
    table_lookup = {_key(t): t for t in real_tables}
    for csv_path in sorted(description_dir.glob("*.csv")):
        table_name = table_lookup.get(_key(csv_path.stem))
        if table_name is None:
            # Ignore documentation for non-existent tables rather than invent SQL names.
            continue
        columns = {_key(c): c for c in real_tables[table_name]}
        annotated: dict[str, Any] = {}
        reader = csv.DictReader(io.StringIO(_read_description(csv_path), newline=""))
        if not reader.fieldnames:
            continue
        for raw in reader:
            row = _clean(raw)
            original = columns.get(_key(_field(
                row, "original_column_name", "column_name", "column", "name",
            )))
            if original is None:
                continue
            entry = {}
            description = _field(row, "column_description", "description", "meaning")
            values = _field(row, "value_description", "value_meaning", "value_examples")
            data_format = _field(row, "data_format", "format")
            if description:
                entry["description"] = description
            if values and _key(values) != "not useful":
                entry["value_description"] = values
            if data_format:
                entry["data_format"] = data_format
            if entry:
                # A repeated row for a column should not silently wipe valid knowledge.
                annotated.setdefault(original, {}).update(entry)
        if annotated:
            output["tables"][table_name] = {"columns": annotated}
    return output


def spider1_annotations(spider_database: dict, real_tables: dict[str, list[str]]) -> dict:
    """Map normalized display names to *existing* SQL identifiers only.

    Spider's foreign_keys are column indices in tables.json, not SQLite declarations;
    return them as dataset_annotations, clearly separate from actual DB constraints.
    """
    original_tables = spider_database["table_names_original"]
    nice_tables = spider_database["table_names"]
    original_columns = spider_database["column_names_original"]
    nice_columns = spider_database["column_names"]
    result: dict[str, Any] = {"dataset": "spider1", "tables": {}}
    lookup = {_key(name): name for name in real_tables}
    index_to_column: dict[int, tuple[str, str]] = {}
    for idx, (table_idx, raw_column) in enumerate(original_columns):
        if table_idx == -1 or table_idx >= len(original_tables) or table_idx < 0:
            continue
        table = lookup.get(_key(original_tables[table_idx]))
        if table is None:
            continue
        column_lookup = {_key(c): c for c in real_tables[table]}
        col = column_lookup.get(_key(raw_column))
        if col is not None:
            index_to_column[idx] = (table, col)
    for table_idx, orig in enumerate(original_tables):
        table = lookup.get(_key(orig))
        if table is None:
            continue
        alias = nice_tables[table_idx] if table_idx < len(nice_tables) else ""
        entry: dict = {"columns": {}}
        if alias and _key(alias) != _key(table):
            entry["display_name"] = alias
        result["tables"][table] = entry
    for idx, (table, sql_column) in index_to_column.items():
        if idx >= len(nice_columns):
            continue
        display = nice_columns[idx][1]
        if display and _key(display) != _key(sql_column):
            result["tables"][table]["columns"][sql_column] = {"display_name": display}
    # Spider official schema annotations: do not pretend they are declared SQLite FKs.
    fks: dict[str, list[list[str]]] = {}
    for pair in spider_database.get("foreign_keys", []):
        if not isinstance(pair, list) or len(pair) != 2:
            continue
        left, right = index_to_column.get(pair[0]), index_to_column.get(pair[1])
        if left and right:
            fks.setdefault(left[0], []).append([left[1], right[0], right[1]])
    for table, edges in fks.items():
        result["tables"][table]["annotated_foreign_keys"] = edges
    pk: dict[str, list[str]] = {}
    pks = spider_database.get("primary_keys", [])
    for index in pks if isinstance(pks, list) else [pks]:
        item = index_to_column.get(index) if isinstance(index, int) else None
        if item:
            pk.setdefault(item[0], []).append(item[1])
    for table, names in pk.items():
        result["tables"][table]["annotated_primary_key"] = names
    return result


@lru_cache(maxsize=256)
def _load_knowledge_version(path: str, modified_ns: int, size: int) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or not isinstance(data.get("tables"), dict):
        raise ValueError("Invalid benchmark annotation file")
    return data


def load_knowledge(path: str) -> dict:
    """Cache metadata, but refresh after the trusted annotation file changes."""
    stat = Path(path).stat()
    return _load_knowledge_version(str(Path(path).resolve()), stat.st_mtime_ns, stat.st_size)


def table_knowledge(metadata: dict, namespace: str, table: str) -> tuple[str, dict]:
    """Return (dataset, table_annotation), only for the bound database."""
    paths = metadata.get("knowledge_paths") or {}
    if not isinstance(paths, dict) or not paths.get(namespace):
        return "", {}
    data = load_knowledge(str(paths[namespace]))
    for actual, entry in data["tables"].items():
        if _key(actual) == _key(table):
            return str(data.get("dataset", "")), dict(entry)
    return str(data.get("dataset", "")), {}
