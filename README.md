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

This release provides the core **Unified-SQL** framework implementing the paper's eight-function native tool-calling interface on SQLite for **BIRD dev** and **Spider 1.0 test** across both known-database (closed-domain) and unknown-database (open-domain) settings.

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

Requires Linux, Python 3.11+ (tested on Python 3.12), SQLite with FTS5, and [uv](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.12 .venv
uv pip install -e '.[fast,test]'
.venv/bin/python -m pytest -q
```

### 2. Start or Connect a Model

Use an OpenAI-compatible endpoint serving the base `Qwen/Qwen3.5-9B` checkpoint with thinking and native tool calling enabled. The provided config (`configs/qwen35-9b.toml`) expects the served model name `qwen3.5-9b` and a `/v1` API prefix. Run the following in your vLLM serving environment:

```sh
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3.5-9B \
  --port 8000 --served-model-name qwen3.5-9b \
  --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 262144 \
  --gpu-memory-utilization 0.88 --max-num-seqs 64 --max-num-batched-tokens 16384 \
  --generation-config vllm --enable-prefix-caching --enable-auto-tool-choice \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder
```

Optionally override endpoints (use a comma-separated list to distribute full trajectories across replicas; set `UNIFIED_SQL_API_KEY` if your server requires authentication) and verify connectivity:

```sh
export UNIFIED_SQL_ENDPOINTS=http://127.0.0.1:8000/v1
.venv/bin/unified-sql doctor --config configs/qwen35-9b.toml
```

The benchmark client defaults to 500 concurrent requests per endpoint, while the serving engine independently controls its active inference batch and queues additional requests. Adjust the serving scheduler to fit your available GPU memory and context budget.

### 3. Prepare the Benchmark Splits

Download [BIRD dev](https://bird-bench.github.io/) (1,534 questions + official database descriptions) and [Spider 1.0 test](https://yale-lily.github.io/spider) (2,147 questions, `test_tables.json`, and original test SQLite databases). Preparation writes model-facing questions and offline references to separate files:

```sh
export BIRD_DATA=/path/to/bird-dev
export SPIDER_DATA=/path/to/spider
export BIRD_DATABASES="${BIRD_DATABASES:-$BIRD_DATA/dev_databases}"
export SPIDER_DATABASES="${SPIDER_DATABASES:-$SPIDER_DATA/test_database}"

.venv/bin/unified-sql prepare --dataset bird \
  --questions "$BIRD_DATA/dev.json" --databases "$BIRD_DATABASES" \
  --descriptions "$BIRD_DATA/dev_databases" --output data/bird

.venv/bin/unified-sql prepare --dataset spider1 \
  --questions "$SPIDER_DATA/test.json" --databases "$SPIDER_DATABASES" \
  --tables "$SPIDER_DATA/test_tables.json" --output data/spider1
```

In closed-domain (`known`) runs, the model receives the assigned database name; in open-domain (`unknown`) runs, the model receives the collection scope and discovers the target. Both settings use the authorized SQLite catalog, matching the paper's SQLite evaluation protocol. BIRD supplies official task evidence, and benchmark references are read only by the offline scorer.

### 4. Run and Score

Start with a deterministic 8-question smoke test per cell, then run the full evaluation matrix:

```sh
.venv/bin/unified-sql matrix --config configs/qwen35-9b.toml \
  --bird data/bird --spider1 data/spider1 --output runs/smoke --limit 8 --score

.venv/bin/unified-sql matrix --config configs/qwen35-9b.toml \
  --bird data/bird --spider1 data/spider1 --output runs/full --score
```

To run and score a single cell (pass `--limit` for a quick check, or omit it for the full split):

```sh
.venv/bin/unified-sql run --config configs/qwen35-9b.toml \
  --dataset spider1 --domain unknown --prepared data/spider1 --output runs/spider-open --limit 2

.venv/bin/unified-sql score --prepared data/spider1 \
  --run runs/spider-open/spider1_unknown
```

- **Resuming:** Pass `--resume` with the original run settings to continue unstarted questions. A started trajectory interrupted before submission becomes an empty submission on resume; an already recorded submission in the trace is recovered.
- **Outputs:** Each cell writes `predictions.jsonl`, `solve_trace.jsonl`, `official_scores.jsonl`, and `official_summary.json` (and `matrix` additionally writes `official_matrix.json`).
- **Evaluation:** BIRD EX compares result sets; Spider EX uses the vendored official execution comparator ([test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval/tree/e97acc546ecbee8fa27fa8dbf025ef61493a876c)) on the original test SQLite files. See [THIRD_PARTY.md](THIRD_PARTY.md) for license details.
- **Data hygiene:** Benchmark traces can contain database rows and SQL. Model endpoints and credentials are supplied at runtime; prepared data, run artifacts, and local environments are excluded via `.gitignore`.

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
- [ ] Spider 2.0-Lite (SQLite & BigQuery) backend adapter and reproduction configs *(upcoming)*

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
