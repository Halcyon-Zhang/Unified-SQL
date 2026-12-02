import asyncio
import copy
import json
import sqlite3
from types import SimpleNamespace

import pytest

from unified_sql.catalog_index import build_catalog_index
from unified_sql.runner import Solver
from unified_sql.scope import ScopePolicy
from unified_sql.sqlite_backend import SQLiteScopeBackend
from unified_sql.tools import DatabaseTools, FUNCTION_TOOLS, ToolPools


@pytest.fixture
def service(tmp_path):
    files = {}
    for db, table in (("sales", "orders"), ("films", "movies")):
        path = tmp_path / f"{db}.sqlite"
        with sqlite3.connect(path) as connection:
            connection.execute(
                f"CREATE TABLE {table}(id INTEGER PRIMARY KEY, title TEXT)"
            )
            connection.executemany(
                f"INSERT INTO {table} VALUES(?,?)",
                [(i, f"value {i}") for i in range(55)],
            )
        files[db] = str(path)
    index = build_catalog_index(files, tmp_path / "catalog.sqlite")
    scope = ScopePolicy(
        scope_id="test",
        mode="cross_db",
        engine="sqlite",
        databases=files,
        min_databases=1,
        max_databases=2,
        min_tables=1,
        metadata={"catalog_index_path": str(index)},
    )
    pools = ToolPools(2)
    tools = DatabaseTools(
        SQLiteScopeBackend(scope, timeout_seconds=2, max_rows=100), pools
    )
    try:
        yield tools
    finally:
        pools.close()


def test_public_names_and_search_levels(service):
    names = {
        x["function"]["name"]: x["function"]["parameters"]["properties"]
        for x in FUNCTION_TOOLS
    }
    assert set(names) == {
        "list_databases",
        "search_databases",
        "list_tables",
        "search_tables",
        "describe_table",
        "sample_rows",
        "execute_sql",
        "submit_sql",
    }
    assert (
        "level" not in names["search_databases"]
        and "level" not in names["search_tables"]
    )
    assert "database" not in names["search_databases"]
    db_hits = service.search_databases("orders")
    table_hits = service.search_tables("title", database="films")
    assert db_hits["level"] == "database"
    assert db_hits["results"][0]["representative_tables"][0]["table"] == "orders"
    assert table_hits["level"] == "table"
    assert {r["table"] for r in table_hits["results"]} == {"movies"}


def test_pagination_and_read_only_scope(service):
    first = service.list_databases(page_size=1)
    second = service.list_databases(page_size=1, cursor=first["next_cursor"])
    assert first["databases"] + second["databases"] == ["films", "sales"]
    head = service.describe_table("sales", "orders", page_size=1)
    tail = service.describe_table(
        "sales", "orders", page_size=1, cursor=head["next_cursor"]
    )
    assert head["has_more"] and tail["complete"]
    assert len(service.sample_rows("sales", "orders", 50)["rows"]) == 20
    with pytest.raises(ValueError):
        service.list_tables("outside")
    result = asyncio.run(
        service.execute_tool("execute_sql", {"sql": "DELETE FROM sales.orders"})
    )
    assert result["code"] != 0
    assert service.execute_sql("SELECT count(*) FROM sales.orders")["rows"][0][0] == 55


class Recorder:
    def __init__(self):
        self.events = []

    def append(self, event_type, **values):
        self.events.append({"event_type": event_type, **values})


class Client:
    def __init__(self, actions):
        self.config = SimpleNamespace(model="qwen3.5-9b")
        self.actions = iter(actions)
        self.requests = []

    async def complete(self, messages, tools):
        self.requests.append(
            (copy.deepcopy(messages), [x["function"]["name"] for x in tools])
        )
        name, args = next(self.actions)
        call = {
            "id": str(len(self.requests)),
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message={"role": "assistant", "tool_calls": [call]},
                    finish_reason="tool_calls",
                )
            ],
            usage={},
            model=self.config.model,
            id="test",
        )


def test_agent_keeps_execution_evidence_and_submits_one_answer(service):
    sql = "SELECT id FROM sales.orders ORDER BY id"
    client = Client([("execute_sql", {"sql": sql}), ("submit_sql", {"sql": sql})])
    recorder = Recorder()
    solver = Solver(service.scope, service, client, recorder, None, 2, 1, False)
    result = asyncio.run(
        solver.solve(
            {
                "qa_id": "0",
                "database": "films",
                "question": "List the order ids.",
                "external_context": "",
                "gold_sql": "PRIVATE_REFERENCE",
            }
        )
    )
    assert result["predicted_sql"] == sql and result["status"] == "submit_sql"
    assert [e["event_type"] for e in recorder.events].count("solve_started") == 1
    system_and_task = client.requests[0][0]
    assert (
        "PRIVATE_REFERENCE" not in repr(system_and_task)
        and "films" not in system_and_task[-1]["content"]
    )
    public = json.loads(client.requests[1][0][-1]["content"])
    retained = next(
        r["result"]["data"]["result"]
        for r in recorder.events
        if r["event_type"] == "tool_raw_result"
    )
    assert len(public["rows"]) == 30 and len(retained["rows"]) == 55


def test_finalization_only_offers_submit_and_no_probe_fallback(service):
    client = Client(
        [("execute_sql", {"sql": "SELECT 1"}), ("execute_sql", {"sql": "SELECT 2"})]
    )
    solver = Solver(service.scope, service, client, Recorder(), "sales", 1, 1, False)
    result = asyncio.run(
        solver.solve(
            {"qa_id": "1", "question": "Count the orders.", "external_context": ""}
        )
    )
    assert client.requests[-1][1] == ["submit_sql"]
    assert result["predicted_sql"] == "" and result["status"] == "no_submit_sql"
