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

### Key Designs

1. **Layered, Bounded-Output Discovery:** Pairs full-text catalog search (with compact evidence cards) and paginated browsing across databases, tables, columns, and sample rows, plus lightweight notices for similarly named databases, enabling scalable and complete discovery under bounded context.
2. **Evidence-Backed Execution and Submission:** Separates compact model-visible execution previews from retained backend responses in an evidence record $\mathcal{E}$, supporting at-most-once, high-precision conflict review and a reserved finalization phase within the total turn budget $T$.
3. **Safe, Environment-Agnostic Abstraction:** Decouples the exploration loop from database backends, benchmark formats, and model providers through a uniform eight-tool interface and a benchmark-blind data-access layer with engine-enforced read-only, billed-byte, and timeout boundaries across **SQLite** and **BigQuery**.

---

## Eight-Tool Interface

All tools are read-only, return bounded outputs regardless of collection size, and share an identical interface across SQLite and BigQuery:

| Level | Tool | Bounded Output |
| :--- | :--- | :--- |
| **Database** | `list_databases` | Paginated DB names (full coverage) |
| **Database** | `search_databases` | Ranked DBs with evidence cards |
| **Table** | `list_tables` | Paginated table names + total count |
| **Table** | `search_tables` | Ranked tables with matched columns |
| **Column** | `describe_table` | Paginated columns, types, keys, and descriptions |
| **Value** | `sample_rows` | Bounded sample rows ($\le 20$ rows) |
| **Execute** | `execute_sql` | Compact preview ($\le 30$ rows); tool response retained in $\mathcal{E}$ |
| **Submit** | `submit_sql` | Acceptance, error recovery hint, or at most one conflict review |

---

## Supported Benchmarks & Settings

Unified-SQL runs with **one shared configuration** across both open-domain ($S = \mathcal{C}$) and closed-domain ($S = \{D^*\}$) settings:

- **Spider 2.0-Lite (SQLite):** 135 questions over 30 local databases (413 tables)
- **Spider 2.0-Lite (BigQuery):** 205 questions over 70 benchmark databases spanning 114 Google Cloud public datasets (3,603 tables)
- **BIRD (dev):** 1,534 questions over 11 databases (with official evidence as task context)
- **Spider 1.0 (test):** 2,147 questions over 40 databases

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

We are organizing and cleaning the codebase for public release:

- [x] Framework overview, tool interface specification, and main benchmark results
- [ ] Core **Unified-SQL** framework (exploration loop, eight-tool interface, evidence-backed review, SQLite & BigQuery adapters) *(uploading shortly)*
- [ ] Benchmark preparation and evaluation scripts (Spider 2.0-Lite, BIRD, Spider 1.0)
- [ ] Reproduction instructions and configuration files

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
