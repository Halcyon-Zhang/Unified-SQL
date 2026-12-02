# Unified-SQL: A Unified Agentic Framework for Open-Domain Text-to-SQL

Official repository for **Unified-SQL**, a unified, training-free agentic framework for open- and closed-domain Text-to-SQL across heterogeneous database engines and benchmarks.

**Authors:** Huanyao Zhang<sup>1</sup>, Jiaoyang Chen<sup>2</sup>, Boyan Li<sup>3</sup>, Bowen Zhou<sup>1</sup>, Yuqian Han<sup>1</sup>, Jiepeng Zhou<sup>3</sup>, Runhao Zhao<sup>4</sup>, Wentao Zhang<sup>1</sup>, Bin Cui<sup>1</sup>  
<sup>1</sup>Peking University &nbsp;|&nbsp; <sup>2</sup>Harbin Institute of Technology, Shenzhen &nbsp;|&nbsp; <sup>3</sup>HKUST (Guangzhou) &nbsp;|&nbsp; <sup>4</sup>National University of Defense Technology

---

## Overview

Existing Text-to-SQL methods typically assume a **closed-domain** setting where each question's target database is known in advance, leading to fragmented pipelines tailored to individual engines, schemas, or benchmarks. **Unified-SQL** formulates closed-domain Text-to-SQL as a scope-restricted special case of the open domain ($S = \{D^*\}$ vs. $S = \mathcal{C}$) and folds database/table discovery, schema and value inspection, read-only SQL execution, and evidence-grounded submission into **one adaptive, training-free feedback loop**.

<p align="center">
  <img src="assets/overview.png" alt="Unified-SQL Framework Overview" width="96%"/>
</p>

This release provides the core **Unified-SQL** framework implementing the paper's eight-function native tool-calling interface on SQLite for **BIRD dev**, **Spider 1.0 test**, and **Spider 2.0-Lite SQLite135** across both known-database (closed-domain) and unknown-database (open-domain) settings.

### Eight-Tool Interface

All tools are read-only, return bounded outputs regardless of collection size, and share a uniform interface:

| Level | Tool | Bounded Output |
| :--- | :--- | :--- |
| **Database** | `list_databases` | Paginated authorized database names (full coverage) |
| **Database** | `search_databases` | Ranked databases and compact evidence cards |
| **Table** | `list_tables` | Paginated table names and total table count |
| **Table** | `search_tables` | Ranked tables and matched columns, with an optional database filter |
| **Column** | `describe_table` | Paginated columns, SQL types, keys, and available annotations |
| **Value** | `sample_rows` | Up to 20 example records |
| **Execute** | `execute_sql` | Read-only execution result with up to 30 preview rows and completeness flags; tool response retained in $\mathcal{E}$ |
| **Submit** | `submit_sql` | Accepted SQL, execution error hint, or at most one bounded request to review an evidenced conflict |

The catalog supports alternate phrases through reciprocal-rank fusion. The agent retains bounded execution evidence separately from its model-visible previews, can request at most one evidence-grounded review before the last turn, and restricts finalization exclusively to `submit_sql`. An exhausted trajectory produces an empty submission rather than falling back to an exploratory probe.

---

## Quick Start

### 1. Install

Use Linux, Python 3.12, SQLite with FTS5, and [uv](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[fast,test,sqlite135]'
.venv/bin/python -m pytest -q
```

### 2. Start or connect a model

Use an OpenAI-compatible endpoint serving the base Qwen3.5-9B checkpoint with thinking and native tool calling. The configuration expects the served model name `qwen3.5-9b` and a `/v1` API prefix. Run this in the vLLM serving environment.

```sh
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3.5-9B \
  --port 8000 --served-model-name qwen3.5-9b \
  --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 262144 \
  --gpu-memory-utilization 0.88 --max-num-seqs 64 --max-num-batched-tokens 16384 \
  --generation-config vllm --enable-prefix-caching --enable-auto-tool-choice \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder
```

Set `UNIFIED_SQL_ENDPOINTS` to connect to an existing deployment. Use a comma-separated list to distribute full trajectories across replicas. An authenticating server can use the `UNIFIED_SQL_API_KEY` environment variable.

```sh
export UNIFIED_SQL_ENDPOINTS="${UNIFIED_SQL_ENDPOINTS:-http://127.0.0.1:8000/v1}"
.venv/bin/unified-sql doctor --config configs/qwen35-9b.toml
```

The benchmark client defaults to 500 concurrent requests per endpoint. The serving engine independently controls its active inference batch and queues additional requests. Adjust the service scheduler for the available GPU memory and context budget.

### 3. Prepare the benchmark splits

| Benchmark | Questions per domain | Source files |
| --- | ---: | --- |
| [BIRD dev](https://bird-bench.github.io/) | 1,534 | `dev.json`, the dev SQLite databases and their descriptions |
| [Spider 1.0 test](https://yale-lily.github.io/spider) | 2,147 | `test.json`, `test_tables.json`, and the original test SQLite databases |
| [Spider 2.0-Lite SQLite135](https://github.com/xlang-ai/Spider2/blob/cafb867313aab4e674652054198f383cf4018943/spider2-lite/README.md) | 135 | `spider2-lite.jsonl`, the local SQLite database archive, `resource/documents`, and `evaluation_suite` |

Use Spider2 revision `cafb867313aab4e674652054198f383cf4018943` and extract the SQLite database archive linked in its setup guide. Set the three source paths below to the directories on your machine. The database path overrides are optional.

```sh
export BIRD_DATA=/path/to/bird-dev
export SPIDER_DATA=/path/to/spider
export SPIDER2_LITE=/path/to/Spider2/spider2-lite
export BIRD_DATABASES="${BIRD_DATABASES:-$BIRD_DATA/dev_databases}"
export SPIDER_DATABASES="${SPIDER_DATABASES:-$SPIDER_DATA/test_database}"
export SPIDER2_DATABASES="${SPIDER2_DATABASES:-$SPIDER2_LITE/resource/databases/spider2-localdb}"

.venv/bin/unified-sql prepare --dataset bird \
  --questions "$BIRD_DATA/dev.json" --databases "$BIRD_DATABASES" \
  --descriptions "$BIRD_DATA/dev_databases" --output data/bird

.venv/bin/unified-sql prepare --dataset spider1 \
  --questions "$SPIDER_DATA/test.json" --databases "$SPIDER_DATABASES" \
  --tables "$SPIDER_DATA/test_tables.json" --output data/spider1

.venv/bin/unified-sql prepare --dataset sqlite135 \
  --questions "$SPIDER2_LITE/spider2-lite.jsonl" --databases "$SPIDER2_DATABASES" \
  --documents "$SPIDER2_LITE/resource/documents" --output data/sqlite135
```

Both domains use the same catalog per benchmark, including all 30 databases for SQLite135. The known-domain prompt includes the target database name. In the unknown domain the model discovers the target through tools. The runner uses one continuous dialogue per question, with BIRD evidence and Spider 2.0-Lite task documents when supplied. Reference SQL and reference CSVs are inputs to scoring.

### 4. Run and score

Run a smoke test with eight questions per benchmark and domain. Omit `--limit` for a full run. Each selected benchmark runs in both domains. To run only SQLite135, keep the `--sqlite135` dataset flag and use `configs/qwen35-9b-sqlite135.toml`.

```sh
.venv/bin/unified-sql matrix --config configs/qwen35-9b.toml \
  --bird data/bird --spider1 data/spider1 --sqlite135 data/sqlite135 \
  --output runs/smoke --limit 8 --score --spider2-suite "$SPIDER2_LITE/evaluation_suite"

.venv/bin/unified-sql matrix --config configs/qwen35-9b.toml \
  --bird data/bird --spider1 data/spider1 --sqlite135 data/sqlite135 \
  --output runs/full --score --spider2-suite "$SPIDER2_LITE/evaluation_suite"
```

To run a single domain and score it separately, use `run` and `score`. This example selects two SQLite135 questions.

```sh
.venv/bin/unified-sql run --config configs/qwen35-9b-sqlite135.toml \
  --dataset sqlite135 --domain unknown --prepared data/sqlite135 \
  --output runs/sqlite135-open --limit 2

.venv/bin/unified-sql score --prepared data/sqlite135 \
  --run runs/sqlite135-open/sqlite135_unknown --spider2-suite "$SPIDER2_LITE/evaluation_suite"
```

Add `--resume` with the original run settings to continue unstarted questions. A started trajectory interrupted before submission becomes an empty submission on resume. A submission already recorded in the trace can be recovered.

Each scored cell writes `predictions.jsonl`, `solve_trace.jsonl`, `official_scores.jsonl`, and `official_summary.json`. The scorer verifies one trajectory start and one prediction record per question. A scored matrix also writes `official_matrix.json` at its output root. The `full_dataset` field is true for complete cells.

BIRD EX compares result sets. Spider 1.0 EX uses the official execution comparator on the original test SQLite files. SQLite135 uses the official `exec_result` comparator with its reference CSVs and per-question settings. Generated SQLite135 CSVs are temporary. Empty submissions and execution failures count as incorrect. [Spider 1.0 evaluator](https://github.com/taoyds/test-suite-sql-eval/tree/e97acc546ecbee8fa27fa8dbf025ef61493a876c) · [Spider 2.0-Lite evaluator](https://github.com/xlang-ai/Spider2/blob/cafb867313aab4e674652054198f383cf4018943/spider2-lite/evaluation_suite/README.md)

Benchmark traces can contain database rows and SQL. Model endpoints and credentials are supplied at runtime. Prepared data, run artifacts, and local environments are excluded by Git ignore rules.

---

## Main Results (Open-Domain Spider 2.0-Lite)

Execution accuracy (EX, %) with target databases and schemas withheld across 14 public baselines and three shared backbones (selected representative baselines shown below):

| Method | Qwen3.5-9B (SQLite / BQ / Avg) | Qwen3.5-27B (SQLite / BQ / Avg) | DeepSeek-V4.1-Flash (SQLite / BQ / Avg) |
| :--- | :---: | :---: | :---: |
| DeepEye-SQL | 20.0 / 0.0 / 10.0 | 20.0 / 0.0 / 10.0 | 57.0 / 26.8 / 41.9 |
| Spider-Agent-TC | 14.8 / 14.6 / 14.7 | 31.1 / 29.8 / 30.4 | 35.6 / 30.2 / 32.9 |
| FlexSQL | 0.0 / 3.9 / 2.0 | 16.3 / 17.1 / 16.7 | <u>64.4</u> / 28.3 / 46.4 |
| AutoLink | 17.8 / <u>17.1</u> / <u>17.4</u> | 45.2 / <u>40.5</u> / <u>42.8</u> | 54.1 / 48.3 / 51.2 |
| HarnessSQL | 11.9 / 2.0 / 6.9 | <u>45.9</u> / 4.9 / 25.4 | 54.8 / <u>50.2</u> / 52.5 |
| ReFoRCE | <u>23.0</u> / 10.2 / 16.6 | 34.1 / 18.0 / 26.1 | 60.7 / 46.8 / <u>53.8</u> |
| **Unified-SQL (Ours)** | **33.3 / 23.9 / 28.6** | **57.0 / 42.4 / 49.7** | **69.6 / 57.6 / 63.6** |

- **Accuracy:** Ranks first in every split and aggregate column, outperforming the strongest baseline by **+6.9 to +11.2 points** in average EX.
- **Efficiency (BigQuery, DeepSeek-V4.1-Flash):** Achieves the highest EX (**57.6%**) with the lowest token usage per correct answer (**0.36M** tokens) and competitive total cost (**$0.21** per correct answer).
- **Open vs. Closed Domain:** Withholding the target database on Spider 2.0-Lite SQLite causes no accuracy drop across all three backbones, shifting open-domain difficulty into modest additional exploration.

---

## Release Status

- [x] Core **Unified-SQL** framework (native tool-calling loop, eight-tool interface, FTS5/RRF catalog search, evidence-backed review, finalization phase, and SQLite read-only authorizer backend)
- [x] BIRD dev and Spider 1.0 test preparation, execution, and official evaluation CLI (`unified-sql`)
- [x] Contract test suite (`tests/test_contract.py`)
- [x] Spider 2.0-Lite SQLite135 preparation, dual-domain runs, and official execution scoring
- [ ] Spider 2.0-Lite BigQuery backend adapter and reproduction configs *(upcoming)*

---

## Citation

If you find this work useful, please cite:

```bibtex
@misc{zhang2026unifiedsql,
  title        = {{Unified-SQL: A Unified Agentic Framework for Open-Domain Text-to-SQL}},
  author       = {Huanyao Zhang and Jiaoyang Chen and Boyan Li and Bowen Zhou and Yuqian Han and Jiepeng Zhou and Runhao Zhao and Wentao Zhang and Bin Cui},
  year         = {2026},
  howpublished = {\url{https://github.com/Halcyon-Zhang/Unified-SQL}}
}
```
