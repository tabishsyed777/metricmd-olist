"""MetricMD - autonomous KPI root-cause analysis.

The package is organised in layers:

``olist``          data acquisition / warehouse fact build
``metric_layer``   YAML metric definitions executed through DuckDB
``injector``       seeded incident injection + ground truth
``anomaly``        STL + robust-z anomaly detection
``dq``             data-quality triage
``decomposition``  segment / rate / mix / Shapley attribution
``agents``         LangGraph investigation agents
``evaluate``       offline benchmark and bootstrap confidence intervals
``adapter``        task-type registry ("explain this metric movement")
"""

__version__ = "0.1.0"
