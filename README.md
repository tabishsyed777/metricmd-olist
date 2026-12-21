# MetricMD · Olist KPI investigations

**Did performance fall within customer segments, or did the order mix change?** MetricMD separates these effects and ranks explanations for the observed movement. Use the dashboard to inspect supporting evidence and the benchmark to compare rankings against seeded causes.

The incidents are simulated on historical orders. The scores describe recovery of these injected changes.

## System overview

Autonomous KPI root-cause analysis on top of the Olist e-commerce dataset.
An alert on a KPI movement is investigated by deterministic engines
(anomaly detection, data-quality triage, decomposition) and a LangGraph of
agents (triage, hypothesis, causal sanity, explainer). The explainer returns a
ranked list of typed causes with estimated contribution, confidence and
evidence links.

```
Olist CSVs ──► DuckDB fact_orders ──► metric layer (YAML + SQL)
                                           │
                     seeded incident injector (ground truth)
                                           │
                 ┌─────────────────────────┴──────────────────────────┐
                 │  anomaly detector   STL + robust z (window scan)  │
                 │  data-quality       freshness/rows/nulls/keys     │
                 │  decomposition      segment · rate/mix · Shapley  │
                 │  agents             LangGraph (no LLM required)   │
                 └─────────────────────────┬──────────────────────────┘
                                           │
                     ranked causes (Pydantic) ──► API / dashboard / task adapter
```

## Quick start

```bash
make setup         # Python 3.11+ from the repository root
make data          # builds the Olist warehouse from data/raw CSVs
make incidents     # generates 60 seeded incidents + context store
make eval          # prints top-1/top-3 accuracy vs the baseline
make dashboard     # assembles dashboard JSON
make serve         # http://127.0.0.1:8000
```

`make eval` is the definition of done. It prints top-1 and top-3 cause
accuracy for MetricMD and for the "largest contributing segment only"
baseline, with 95% bootstrap confidence intervals.

## Dataset

The real Olist Brazilian e-commerce dataset is used. After import, `data/raw/` contains the
public Kaggle CSVs (customers, orders, items, payments, products, category
translation). If they are absent, `metricmd.olist` downloads the public archive
automatically. The warehouse fact has one row per order with the dominant
product category and dominant payment type, and the delivery facts needed for
the late-delivery KPI.

Metrics are defined in `config/metrics/*.yaml`: SQL, grain, allowed dimensions
and dimension hierarchies. The metric layer validates dimension names and binds
all values as DuckDB parameters.

## The incident injector

`metricmd.injector` applies seeded transformations to the base fact table and
records the ground truth (window, cause, magnitude, measured effect on the KPI).
`metricmd.incidents` generates 60 incidents (12 of each type) and writes
`data/artifacts/incidents.yaml` plus a business context store with releases,
campaigns, price changes and distractors.

| type | mechanism | expected verdict |
| --- | --- | --- |
| segment drop | orders in one state fall 28–52% | real change |
| price change | category price table moves ±12–25% | real change |
| tracking outage | rows missing for days or for a whole dimension value | data issue |
| mix shift | volume rotates from a high-value to a low-value category at stable rates | real change |
| promotion + second cause | order spike overlapping a price/volume/mix event | real change |

## Deterministic engines

* **Anomaly** (`anomaly.py`) – robust STL (stiff trend so multi-week level
  shifts are not absorbed), robust z on the residual, and a window scan
  statistic `|mean z|·sqrt(n)` with a minimum peak z. Scans the KPI plus its
  driver (orders) and every large segment.
* **Data-quality triage** (`dq.py`) – freshness, date coverage, row count vs
  same-weekday expectation, null spikes, missing dimension values, duplicate
  keys. Verdict: `data_issue`, `real_change` or `uncertain`.
* **Decomposition** (`decomposition.py`) – symmetric pre/post baseline,
  per-segment contribution, exact rate/mix split with interaction split
  evenly, and exact Shapley values over dimension sets.

## Agents (LangGraph)

`agents/graph.py` compiles:

`anomaly_detector → triage_agent → decomposer → hypothesis_agent → test_hypotheses → causal_sanity_checker → explainer`

All nodes are deterministic and run offline. The hypothesis agent proposes
from the decomposition, the context store and structural volume-flow checks,
then tests each candidate with before/after and difference-in-differences
against unaffected segments using statsmodels (HC1 errors, BH correction). The
causal sanity checker penalises overlapping events, small samples,
correlation-only evidence, pre-trend violations and data-quality uncertainty.
The explainer emits the `Explanation` Pydantic model in `explainer.py`.

## Evaluation

For the 60 incidents we score top-1/top-3 cause accuracy, contribution error
(MAE as a percentage of the true effect), data-issue classification, time to
explanation, and false alarms on 30 incident-free windows. All rates carry
bootstrap confidence intervals. The baseline is the largest contributing
segment only.

### Results (Olist, 60 incidents, 30 clean windows)

| metric | MetricMD | largest-segment baseline |
| --- | --- | --- |
| Top-1 cause accuracy | **60.0%** [46.7, 71.7] | 23.3% [13.3, 33.3] |
| Top-3 cause accuracy | **66.7%** [54.1, 78.3] | 36.7% [25.0, 48.3] |
| Contribution error (MAE) | 60.2% [40.2, 82.4] | – |
| Contribution error (median) | 28.3% | – |
| Data-issue accuracy | 98.3% [95.0, 100] | – |
| Data-issue recall | 100% | – |
| Data-issue false positives | 2.1% | – |
| False-alarm rate (clean windows) | 26.7% [13.3, 43.3] | – |
| Time to explanation | 5.9 s mean / 4.5 s median | – |

Top-1 lift over the baseline is **+36.7 points** (95% bootstrap CI for the paired
difference). Per type: tracking outage 100%, segment drop 66.7%, promotion 66.7%,
mix shift 33.3%, price change 33.3%. The remaining misses are mostly low-volume
segments and mix rotations where daily AOV is heavy-tailed.

## Frontend

`web/` is a zero-build single-page dashboard served by the Starlette API:
KPI tiles with anomaly markers, an investigation page with a contribution
waterfall and event overlay, a data-vs-real verdict card, the hypothesis
ledger, an inject-incident button and the scorecard.

## Task adapter

`adapter.py` registers the task type **"explain this metric movement"** with a
Pydantic input (`incident_id` or `metric`+`start`+`end`) and output
(`Explanation`). Run it with:

```bash
make task
# or
python -m metricmd.cli tasks --name "explain this metric movement" \
  --payload '{"incident_id":"INC-0001"}'
```

The same contract is exposed at `POST /api/tasks/explain`.

## Layout

```
config/metrics/        YAML metric definitions
src/metricmd/          data, engines, agents, eval, adapter, API
tests/                 unit tests (metric layer, decomposition, anomaly, DQ)
web/                   frontend
data/raw/              Olist CSVs
data/artifacts/        warehouse, incidents, investigations, scorecard
```
