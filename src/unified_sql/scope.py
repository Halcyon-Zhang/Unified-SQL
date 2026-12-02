from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional


ScopeMode = Literal["single_db_multi_table", "cross_db", "mixed"]
_PATH_EXISTS: dict[str, bool] = {}


def _path_is_file(path: Path) -> bool:
    key = str(path)
    cached = _PATH_EXISTS.get(key)
    if cached is not None:
        return cached
    exists = path.is_file()
    _PATH_EXISTS[key] = exists
    return exists


@dataclass(frozen=True)
class ColumnRef:
    name: str
    data_type: str = ""
    not_null: bool = False
    primary_key: bool = False
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TableRef:
    namespace: str
    name: str
    columns: tuple[ColumnRef, ...] = ()
    description: str = ""
    row_count: Optional[int] = None
    engine: str = "sqlite"

    @property
    def qualified_name(self) -> str:
        return f"{self.namespace}.{self.name}"

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["qualified_name"] = self.qualified_name
        payload["columns"] = [column.to_dict() for column in self.columns]
        return payload


@dataclass
class Catalog:
    dataset: str
    engine: str
    databases: Dict[str, str]
    tables: List[TableRef] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "engine": self.engine,
            "databases": dict(self.databases),
            "tables": [table.to_dict() for table in self.tables],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Catalog":
        tables = []
        for raw_table in payload.get("tables", []) or []:
            columns = tuple(ColumnRef(**raw) for raw in raw_table.get("columns", []) or [])
            tables.append(
                TableRef(
                    namespace=str(raw_table["namespace"]),
                    name=str(raw_table["name"]),
                    columns=columns,
                    description=str(raw_table.get("description", "")),
                    row_count=raw_table.get("row_count"),
                    engine=str(raw_table.get("engine", payload.get("engine", "sqlite"))),
                )
            )
        return cls(
            dataset=str(payload.get("dataset", "unknown")),
            engine=str(payload.get("engine", "sqlite")),
            databases={str(k): str(v) for k, v in dict(payload.get("databases", {})).items()},
            tables=tables,
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass
class ScopePolicy:
    scope_id: str
    mode: ScopeMode
    engine: str
    databases: Dict[str, str]
    min_databases: int = 1
    max_databases: int = 1
    min_tables: int = 3
    max_tables: Optional[int] = None
    require_fully_qualified_names: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.engine not in ("sqlite", "bigquery"):
            raise ValueError(f"No scope backend can execute engine={self.engine!r}")
        if not self.scope_id:
            raise ValueError("scope_id is required")
        if not self.databases:
            raise ValueError("scope must contain at least one database")
        if self.mode == "single_db_multi_table" and len(self.databases) != 1:
            raise ValueError("single_db_multi_table scope must contain exactly one database")
        # cross_db is the execution mode for every scope. A multi-table question
        # whose tables live in one file is a cross_db scope with that one database.
        if self.min_databases < 1 or self.max_databases < self.min_databases:
            raise ValueError("invalid database-count bounds")
        if self.min_tables < 1:
            raise ValueError("min_tables must be positive")
        for namespace, raw_path in self.databases.items():
            if not namespace:
                raise ValueError("database namespace cannot be empty")
            if self.engine == "bigquery":
                # BigQuery databases are 'project.dataset' references, not files.
                if len(str(raw_path).split(".")) != 2:
                    raise ValueError(
                        f"bigquery database must be 'project.dataset': {raw_path}"
                    )
                continue
            path = Path(raw_path).expanduser()
            if not _path_is_file(path):
                raise ValueError(f"database file does not exist: {path}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ScopePolicy":
        databases = payload.get("databases", {})
        if isinstance(databases, list):
            databases = {str(item["namespace"]): str(item["path"]) for item in databases}
        policy = cls(
            scope_id=str(payload["scope_id"]),
            mode=str(payload.get("mode", "single_db_multi_table")),  # type: ignore[arg-type]
            engine=str(payload.get("engine", "sqlite")),
            databases={str(k): str(v) for k, v in dict(databases).items()},
            min_databases=int(payload.get("min_databases", 1)),
            max_databases=int(payload.get("max_databases", len(databases) or 1)),
            min_tables=int(payload.get("min_tables", 3)),
            max_tables=(int(payload["max_tables"]) if payload.get("max_tables") is not None else None),
            require_fully_qualified_names=bool(payload.get("require_fully_qualified_names", False)),
            metadata=dict(payload.get("metadata", {})),
        )
        policy.validate()
        return policy


def scopes_from_config(raw: Any) -> Dict[str, ScopePolicy]:
    if isinstance(raw, Mapping):
        items: Iterable[Mapping[str, Any]] = (
            dict(value, scope_id=value.get("scope_id", key))
            for key, value in raw.items()
            if isinstance(value, Mapping)
        )
    elif isinstance(raw, list):
        items = (item for item in raw if isinstance(item, Mapping))
    else:
        items = ()
    scopes = [ScopePolicy.from_dict(item) for item in items]
    return {scope.scope_id: scope for scope in scopes}
