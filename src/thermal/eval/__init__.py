"""Evaluation (the specification metrics, §10 verification).

Step 1: ``metrics`` (per-profile metrics + aggregation, start classes), ``evaluate`` (full-profile
predictions -> per-profile rows, per-split aggregates, run artefacts), ``report`` (markdown tables over
run folders, mean ± std over seeds). Step 5a: ``conformal`` (profile-level split/cross-conformal upper-bound calibration, CV+, coverage and
violation metrics), ``forecast`` (closed-form hold forecasts vs recorded future with persistence and
nowcast-fed baselines, hold-assumption subsets, headroom identity checks). ``compare_sota``: step 9.
"""
