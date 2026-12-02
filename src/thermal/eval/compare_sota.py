"""Published results on the Paderborn PMSM dataset as data, and a renderer that places our numbers beside them
**within the same evaluation protocol only**, with an explicit footnote on every comparability caveat.

Protocols (numbers are comparable only within one):

    A    v1 dataset (140 h), 2 unnamed test profiles            -> not reproducible on measures_v2 (no number of ours)
    B    TNN split: test 60, 62, 74 (val 58, 65, 72)            -> our fold A'  (A_prime)
    C    dissertation 2024: test G = {16, 20, 48, 53, 60}       -> our fold C
    D    pfNDM / complexNDM: test 65, 72 (val 58), 0.25 Hz,     -> our fold B'  (B_prime)
         512-s windows re-initialised from measured temperatures (pfNDM: verified in its code)
    E/F  single-profile, random-row or stator-sensor-input      -> not virtual sensors; never compared

Targets: ``pm`` = rotor only; ``avg4`` = TNN paper / dissertation "avg" (MSE mean over the four targets, L-inf MAXIMUM over
targets); ``agg4`` = 4-target aggregate (pfNDM, verified in the authors' code: MSE pooled over windows x 128 horizons x 4
targets = ``nn.MSELoss``, L-inf by text only = "the maximum error"; complexNDM: definition not given; the repository:
pooled MSE, max L-inf); our 4-target rows give the pooled MSE over pm, stator winding, tooth, yoke and the L-inf maximum over targets (the mean
over targets of the per-target L-inf in brackets). Provenance as corrected by the step-9a audit
(``reports/audit/sota_claim_audit.md``) and by its addendum (pfNDM primary source and code read;
protocol-matched evaluation in ``reports/step9c_pfndm_protocol.md``); every caveat states its direction.

``render_comparison(ours, fold)`` refuses entries of another fold (the "same protocol only" rule), puts the published
rows of the fold's protocol first, ours after, and lists the footnotes (``FOOTNOTES``) referenced by any row; every
published and every own entry carries its caveat keys. ``render_all`` adds the protocols we cannot reproduce.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

#: Protocol -> (description, our fold or None).
PROTOCOLS: dict[str, tuple[str, str | None]] = {
    "A": ("v1 dataset (140 h), 2 unnamed test profiles; stateless models with 108 EWMA/EWMS features", None),
    "B": ("TNN split: test {60, 62, 74} (from the authors' notebook), val {58, 65, 72}; init from the measured "
          "temperatures at t = 0", "A_prime"),
    "C": ("dissertation 2024: test G = {16, 20, 48, 53, 60} (18.6 h), Te = {65} (HPO), V = {71} (early stop)", "C"),
    "D": ("pfNDM (Liao, Chen, Long, Zhao, IEEE TVT 74(8), 2025) / complexNDM (arXiv 2511.16093): val {58}, test {65, 72}, "
          "0.25 Hz (8-sample block means of every column); pfNDM, verified in its code: stride-1 windows of 16 measured-"
          "temperature blocks (initial state) + 128 scored blocks (512 s), MSE pooled over windows x horizons x targets",
          "B_prime"),
    "E/F": ("single-profile, random-row or stator-thermocouple-input models", None),
}
FOLD_PROTOCOL: dict[str, str] = {f: p for p, (_, f) in PROTOCOLS.items() if f is not None}
FOLD_LABEL: dict[str, str] = {"C": "C", "A_prime": "A'", "B_prime": "B'"}

#: Comparability caveats (footnote key -> text). Every caveat that can move a comparison states its direction
#: ("favours us" / "favours them" / "direction unknown" / "neutral"); sources and checks: reports/audit/sota_claim_audit.md.
FOOTNOTES: dict[str, str] = {
    "init_oracle": "Published stateful models start from the measured temperatures at t = 0 (TNN: node temperatures; "
                   "dissertation GRU / TNN: the first ground-truth sample). Comparable rows of ours are the oracle rules: "
                   "lsq = min-norm fit of the boundary states to all four measured temperatures with zero loss states "
                   "(the rule declared comparable in plan §14), pm rule = rotor-only fit (stators start cold), running "
                   "start = loss states at the steady state of the t = 0 operating point (plan §26). 'cold' rows (states at "
                   "the boundary temperature, the product-realistic start) have no published counterpart.",
    "init_running": "Running-start rules (plan §26, evaluation only, no retraining): 'oracle-run' (declared: s = P(0), "
                    "lsq boundary fit, correction low-pass 0) and 'oracle-run-steady' (also the correction low-pass at its "
                    "steady value). Both were defined after the fold-C test numbers of the lsq / pm rules were known; "
                    "the second after the first had been evaluated on fold C (post hoc on C; direction: favours us on "
                    "C). On A'/B' they were evaluated once, together with C.",
    "init_firstn": "complexNDM initialises from the previous 8 measured (block-mean) outputs and tests with a sliding "
                   "window moved by 128 steps (512 s); not verified for complexNDM, but the pfNDM code of the same group "
                   "(same 128-step windows, re-initialised from measured temperatures in every window) makes windowed "
                   "re-seeding the likely reading. A window of measured outputs is more information than our t = 0 fit "
                   "(favours them on information). A fixed re-initialisation of our model does not turn that "
                   "information into accuracy (step 9c, pfNDM windows): the running-start steady rule gives 3.62 K² / "
                   "17.95 K and the lsq rule (zero loss states, i.e. a rest start) 11.05 K² / 19.71 K, against "
                   "0.756 K² / 4.69 K for our free run on the same windows; it needs a learned initial-state estimator.",
    "pfndm_windowed": "pfNDM protocol, verified in the authors' code (LoadData.py, Train.py): 8-sample block means, stride-1 "
                      "windows of 16 + 128 blocks; a learned 1-D CNN (f0) estimates the initial state from the 16 "
                      "block-mean measured temperatures (64 s), then 128 blocks (512 s) are rolled out with the window's "
                      "actual inputs; the test MSE pools all windows x 128 horizons x 4 targets, i.e. a horizon average "
                      "over 4 s … 512 s after a measurement-anchored re-initialisation repeated every block (0.903 = mean "
                      "of 5 seeds). Ours is a free run over the whole session from one t = 0 initialisation. On "
                      "information this favours them, strongly (measured temperatures 64 s before every window; a "
                      "deployed virtual sensor has none). For our model that information is not exploitable by a fixed "
                      "reset (step 9c, 3 seeds): re-initialised in every window with the steady running-start rule 3.62 "
                      "± 0.92 K² / 17.95 ± 2.56 K, best fixed reset (min-change boundary correction) 0.782 ± 0.050 K² / "
                      "7.91 ± 1.00 K, while our free run scored on exactly their windows gives 0.756 ± 0.018 K² / 4.69 ± "
                      "0.25 K (measured temperatures at t = 0 only, input history since t = 0).",
    "pfndm_torque": "pfNDM's ten inputs (Table I) include the bench torque, which our convention excludes (plan §3: not an "
                    "ECU signal of a sensor-free virtual sensor); favours them.",
    "inputs_025": "pfNDM (verified: every column block-averaged) and complexNDM average the inputs to 0.25 Hz and run at "
                  "0.25 Hz; our model runs at 2 Hz on full-rate inputs and only its outputs are block-averaged (favours "
                  "us).",
    "agg_pfndm": "pfNDM metric, verified in its code: test MSE = nn.MSELoss(100 pred, 100 true) over the concatenated windows "
                 "of both test sessions x 128 steps x 4 targets (°C, hence K²; pooled, length-weighted, as ours). The "
                 "L-inf is not computed in the released code; the paper calls it 'the infinite norm (i.e., the maximum "
                 "error)', read as the maximum over windows, steps and targets, averaged over seeds -- the definition "
                 "of our 4-target L-inf maximum (neutral).",
    "agg_unverified": "complexNDM does not define MSE / L-inf or how they are aggregated over the four targets (unverifiable; "
                      "direction unknown); likely the same windowed protocol and pooled definition as pfNDM (same group; "
                      "pfNDM code). We give pooled MSE over targets x blocks and the L-inf maximum over targets [mean "
                      "over targets of the per-target maximum]; the per-profile-mean MSE and every-8th-sample variants "
                      "are in reports/step9a_tables.md §8.",
    "complexndm_seeds": "complexNDM: 1.07 ± 0.08 K² / 5.63 ± 0.63 K over 6 seeds (Table IV); its own spread overlaps "
                        "our seed interval on L-inf.",
    "mse_pooled": "Our MSE is pooled = sample-weighted over the concatenated test profiles (the dissertation's verified "
                  "convention; TNN paper, OLTEM and the repository also pooled; pfNDM pooled, verified in its code). Per-profile-mean MSE moves "
                  "our numbers by ≤ 0.05 K² and changes no verdict (reports/step9a_tables.md §8).",
    "rate_025": "0.25 Hz = non-overlapping 8-sample block means of y and yhat of the 2-Hz model; block means smooth the "
                "labels (removes single-sample blips; lowers L-inf: B' pm 2 Hz 4.96 → 3.08 K), as pfNDM's / complexNDM's "
                "block averaging does. Only the 0.25-Hz rows are comparable with protocol D; 2-Hz rows are a reference.",
    "rate_2hz": "2 Hz evaluation (every sample), as in protocols B and C.",
    "agg4": "Our 4-target aggregate: MSE pooled over pm, stator winding, tooth, yoke (= mean over targets, equal sample "
            "counts); L-inf = maximum over targets and test profiles; [mean over targets of the per-target L-inf] in "
            "brackets. Compare with the maximum reading wherever the published definition is the maximum.",
    "avg4": "TNN paper (EAAI 2023) 'avg': MSE = mean over the four targets; L-inf = MAXIMUM over targets (TNN-HPO's pm "
            "6.02 equals its avg value): compare with our pooled 4-target MSE and our max-over-targets L-inf, not the "
            "bracket (the bracket reading would favour us).",
    "agg4_diss": "Dissertation Table 6.8 4-target aggregate of the GRU (MSE mean over targets, L-inf maximum over targets).",
    "pm_only": "Rotor (pm) only.",
    "first_profile": "TPEL 2021 pm number: first test profile only.",
    "handpicked_G": "Fold C's test set G was hand-picked in the dissertation (the hottest session 20, the warm starts 48, "
                    "53); with 5 sessions L-inf is a noisy maximum. The GRU figure is the model chosen for the lowest "
                    "worst case ON G among the top 5 by Te (selection on test: favours them); figure values are rounded "
                    "to 0.1.",
    "hpo_diff": "The dissertation tunes on Te = {65} and early-stops on V = {71}; our fold C early-stops on 71 and trains "
                "on 65 (58 is held out instead): same test set, different selection profile (≈ neutral).",
    "a_prime_val": "Our fold A' early-stops on the TNN split's validation set {58, 65, 72} (composite score mean + 0.5 max "
                   "of the cold-init robust L-inf after the 20-min burn-in); fold B' on {58} (neutral).",
    "leakage": "Fold C is NOT a held-out estimate (plan §21, §26; audit section 6): J = 6, r_max, the dense readout, 800 "
               "epochs and V1 were decided with test-G numbers visible, the selector was changed after checking its "
               "correlation with test G, and the configuration the 58 rule selected (Wiener) was not adopted (favours "
               "us).",
    "leakage_cross": "A'/B' are the cleanest numbers: the SFAN configuration predates the A'/B' runs and nothing was selected "
                     "on their test profiles. Not fully untainted (plan §26 item 5): the Hammerstein default was justified "
                     "partly on the step-1 ridge anchors' A'/B' TEST numbers (small impact), A' test profile 60 is in G, "
                     "and 62, 65, 72, 74 were training profiles of the fold-C development runs.",
    "seeds": "Ours: mean ± std (ddof 0) over 3 seeds; [seed 95 % CI = mean ± t(0.975, 2) s/√3] and {session bootstrap "
             "95 %} in the CI columns. Published numbers are single reported runs of unknown variance (except "
             "complexNDM), so a margin inside our intervals is a tie.",
    "ensemble": "3-seed ensemble = mean output of 3 independently trained models, each with its own state: 3 x 1,355 = "
                "4,065 parameters and 3 x 73 state values on the MCU -- a different, larger model than one seed.",
    "anchor": "In-protocol reproduction by us (step 1): TNN port, notebook size (506 parameters), no HPO; 1 seed on A'/B'.",
    "train_val": "Published-practice variant: trained on train + validation profiles, fixed 800 epochs, final EMA weights "
                 "(no early stopping); 1 seed.",
    "spikes": "Raw L-inf includes telemetry artefacts of the labels (plan §12.10): A''s worst sample in every seed is a "
              "6-K pm dip in profile 74 (steps < 2 K, not spike-masked), B' 2 Hz a one-sample blip in 72; the published "
              "L-inf is presumably raw on the same data (neutral if so). Our spike-robust L-inf is in the main tables.",
    "oltem": "OLTEM = Sheng et al., AI (MDPI) 2025, 6(8):173: Table 3 gives 3.77 K² / 5.7 K, its text and Fig. 12 give "
             "3.63 / 5.83 (internally inconsistent; both shown). Test ids not printed (profile lengths consistent with "
             "60 / 62 / 74; unverifiable); outliers removed in preprocessing (favours them); 8:2 train/val split.",
    "repo": "Not peer reviewed: a personal GitHub repository (MeetBabariya/emotor-virtual-sensor); "
            "numbers from its README / comparison.json (4-target pooled MSE, L-inf maximum over targets).",
    "dataset_v1": "Protocol A uses the 140-h v1 release with 2 unnamed test profiles; not reproducible on measures_v2, so "
                  "no number of ours is placed beside it (the audit notes the two profiles may be {65, 72} = our B' "
                  "test set; v1/v2 identity is not verifiable, so no comparison is claimed).",
    "not_virtual": "Stator thermocouples as inputs, random-row splits or single-profile / short-horizon autoregressive "
                   "forecasts: not virtual sensors; never compared.",
}


@dataclass(frozen=True)
class Published:
    """One published (or, with ``peer_reviewed=False``, merely reported) result (corrected by the audit)."""

    method: str
    year: int | None                     # None = unknown / not applicable
    source: str
    protocol: str
    target: str                          # pm | avg4 | agg4
    params: str | None
    mse: float | None                    # K^2
    linf: float | None                   # K
    init: str
    rate_hz: float = 2.0
    linf_qualifier: str = ""             # "<", ">=" (bounds as published)
    notes: str = ""
    caveats: tuple[str, ...] = ()
    peer_reviewed: bool = True
    alt: str = ""                        # alternative published value (e.g. text vs table), shown beside the number


TNN_PAPER = "Kirchgässner, Wallscheid, Böcker, EAAI 2023 (arXiv 2103.16323)"
DISS = "Kirchgässner, dissertation, Paderborn 2024 (DOI 10.17619/UNIPB/1-2068)"
_TNN_CAV = ("init_oracle", "mse_pooled", "spikes")

#: The plan-§2 table as data, with the provenance corrections of the step-9a audit.
PUBLISHED: tuple[Published, ...] = (
    Published("CNN (TEC 2020)", 2020, "Kirchgässner et al., IEEE TEC 2020", "A", "pm", "67 k", 1.52, 7.04,
              "n/a (stateless, EWMA features)", notes="stateless + 108 EWMA/EWMS features", caveats=("dataset_v1",)),
    Published("TCN, pm (TPEL 2021)", 2021, "Kirchgässner et al., IEEE TPEL 2021", "A", "pm", None, 0.65, 5.84,
              "n/a (stateless, EWMA features)", caveats=("dataset_v1", "first_profile")),
    Published("unified 2-head TCN (TPEL 2021)", 2021, "Kirchgässner et al., IEEE TPEL 2021", "A", "avg4", None, 3.42, 9.0,
              "n/a (stateless, EWMA features)", linf_qualifier="<", caveats=("dataset_v1", "avg4")),
    Published("TNN, HPO", 2023, TNN_PAPER, "B", "pm", "1.5 k", 4.34, 6.02,
              "oracle (measured temperatures at t = 0)", caveats=_TNN_CAV + ("pm_only",)),
    Published("TNN, HPO", 2023, TNN_PAPER, "B", "avg4", "1.5 k", 2.87, 6.02,
              "oracle (measured temperatures at t = 0)", caveats=_TNN_CAV + ("avg4",)),
    Published("OLTEM", 2025, "Sheng et al., AI (MDPI) 2025, 6(8):173", "B", "pm", None, 3.77, 5.7,
              "oracle (measured temperatures at t = 0)", alt="text / Fig. 12: 3.63 / 5.83",
              caveats=_TNN_CAV + ("pm_only", "oltem")),
    Published("TNN, small", 2023, TNN_PAPER, "B", "avg4", "64", 3.18, 5.84,
              "oracle (measured temperatures at t = 0)", caveats=_TNN_CAV + ("avg4",)),
    Published("ridge + TNN (emotor-virtual-sensor)", None, "MeetBabariya/emotor-virtual-sensor (GitHub)", "B", "agg4", None,
              1.50, 5.73, "oracle (measured temperatures at t = 0)", caveats=_TNN_CAV + ("agg4", "repo"),
              peer_reviewed=False),
    Published("GRU (dissertation 2024)", 2024, DISS, "C", "pm", "24.7 k", 2.2, 4.1,
              "oracle (first ground-truth sample)", caveats=("init_oracle", "handpicked_G", "hpo_diff", "spikes")),
    Published("GRU (dissertation 2024)", 2024, DISS, "C", "avg4", "24.7 k", 1.15, 5.46,
              "oracle (first ground-truth sample)", caveats=("init_oracle", "handpicked_G", "agg4_diss", "spikes")),
    Published("TNN (dissertation 2024)", 2024, DISS, "C", "pm", "1.8 k", 2.2, 6.7,
              "oracle (first ground-truth sample)", caveats=("init_oracle", "handpicked_G", "hpo_diff", "spikes")),
    Published("stateless TCN (dissertation 2024)", 2024, DISS, "C", "pm", "49 k", 10.4, 24.3,
              "n/a (stateless)", caveats=("handpicked_G", "hpo_diff")),
    Published("static MLP / LASSO (dissertation 2024)", 2024, DISS, "C", "pm", None, None, 22.0,
              "n/a (static)", linf_qualifier=">=", caveats=("handpicked_G",)),
    Published("pfNDM", 2025, "Liao, Chen, Long, Zhao, IEEE TVT 74(8):11993–12003, 2025, DOI 10.1109/TVT.2025.3551375; "
              "primary source read; code github.com/ms140429/pfNDM", "D", "agg4", "15.2 k", 0.903, 6.59,
              "learned f0 from the 16 previous block-mean measured temperatures (64 s), re-initialised in every window",
              rate_hz=0.25, alt="mean of 5 seeds, printed variance 0.016 K⁴ (std ≈ 0.13 K²)",
              caveats=("pfndm_windowed", "pfndm_torque", "inputs_025", "agg_pfndm", "rate_025")),
    Published("complexNDM", 2025, "arXiv 2511.16093 (2025)", "D", "agg4", "8 k", 1.07, 5.63,
              "previous 8 measured outputs", rate_hz=0.25, alt="± 0.08 / ± 0.63 (6 seeds)",
              caveats=("init_firstn", "inputs_025", "agg_unverified", "complexndm_seeds", "rate_025")),
    Published("stator-sensor-input model ('MAE 0.38 °C')", 2025, "WEVJ 2025", "E/F", "pm", None, None, None,
              "n/a", notes="MAE 0.38 °C with stator sensors as inputs", caveats=("not_virtual",)),
    Published("RIME-XGBoost / Energies 2020 / 5-s autoregressive forecasts", None, "various", "E/F", "pm", None, None, None,
              "n/a", caveats=("not_virtual",)),
)


@dataclass(frozen=True)
class Ours:
    """One of our results on a fold: (mean, std) pairs for seed means (std NaN for a single value); optional seed 95 %
    CIs and session-bootstrap 95 % intervals as (lo, hi)."""

    method: str
    fold: str
    target: str                          # pm | agg4
    mse: tuple[float, float]
    linf: tuple[float, float]
    init: str                            # oracle-lsq | oracle-run | oracle-run-steady | oracle-pm | cold | n/a
    rate_hz: float = 2.0
    params: str = "1,355"
    linf_mean_targets: tuple[float, float] | None = None   # agg4: mean over targets of the per-target L-inf
    n_seeds: int = 3
    kind: str = "seeds"                  # seeds | ensemble | anchor | train_val
    caveats: tuple[str, ...] = field(default_factory=tuple)
    mse_ci: tuple[float, float] | None = None
    mse_boot: tuple[float, float] | None = None
    linf_ci: tuple[float, float] | None = None
    linf_boot: tuple[float, float] | None = None


def protocol_of(fold: str) -> str:
    """Published protocol reproduced by our ``fold`` (KeyError for unknown folds)."""
    return FOLD_PROTOCOL[fold]


def published_for(protocol: str, published: Iterable[Published] = PUBLISHED) -> list[Published]:
    """Published rows of one protocol (input order)."""
    return [p for p in published if p.protocol == protocol]


def _num(v: float | None, nd: int = 2, qual: str = "") -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    q = {"<": "< ", ">=": "≥ "}.get(qual, qual)
    return f"{q}{v:.{nd}f}"


def _pair(v: tuple[float, float], nd: int = 2) -> str:
    m, s = v
    if not math.isfinite(m):
        return "–"
    return f"{m:.{nd}f}" if not math.isfinite(s) else f"{m:.{nd}f} ± {s:.{nd}f}"


def _target_label(t: str) -> str:
    return {"pm": "pm", "avg4": "4-target avg", "agg4": "4-target"}[t]


def _default_caveats(o: Ours) -> tuple[str, ...]:
    """Caveats implied by the entry itself (added to ``o.caveats``)."""
    c: list[str] = ["mse_pooled", "spikes", "leakage" if o.fold == "C" else "leakage_cross"]
    c.append("seeds" if o.kind == "seeds" else o.kind)
    if o.init.startswith("oracle"):
        c.append("init_oracle")
    if o.init.startswith("oracle-run"):
        c.append("init_running")
    c.append("agg4" if o.target == "agg4" else "pm_only")
    if o.fold == "B_prime":
        c.append("rate_025" if o.rate_hz == 0.25 else "rate_2hz")
    if o.fold == "C":
        c += ["handpicked_G", "hpo_diff"]
    if o.fold in ("A_prime", "B_prime") and o.kind != "anchor":
        c.append("a_prime_val")
    return tuple(c)


def render_comparison(ours: Sequence[Ours], fold: str, published: Iterable[Published] = PUBLISHED,
                      title: str | None = None) -> str:
    """Markdown section: published rows of ``fold``'s protocol, then ours (same fold only), with footnotes.

    Raises ``ValueError`` if an entry of ``ours`` belongs to another fold (numbers are never placed beside a
    different protocol)."""
    proto = protocol_of(fold)
    bad = [o.method for o in ours if o.fold != fold]
    if bad:
        raise ValueError(f"entries of another fold cannot be placed in the protocol-{proto} table: {bad}")
    pubs = published_for(proto, published)
    marks: dict[str, int] = {}

    def mark(keys: Iterable[str]) -> str:
        out = []
        for k in dict.fromkeys(keys):
            if k not in FOOTNOTES:
                raise KeyError(f"unknown caveat {k!r}")
            marks.setdefault(k, len(marks) + 1)
            out.append(str(marks[k]))
        return ", ".join(out)

    def iv(ci: tuple[float, float] | None, boot: tuple[float, float] | None, nd: int) -> str:
        parts = []
        if ci is not None and all(math.isfinite(x) for x in ci):
            parts.append(f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]")
        if boot is not None and all(math.isfinite(x) for x in boot):
            parts.append(f"{{{boot[0]:.{nd}f}, {boot[1]:.{nd}f}}}")
        return " ".join(parts) or "–"

    head = ["model", "source", "params", "target", "rate", "init", "MSE [K²]", "MSE [seed CI] {sessions}", "L∞ [K]",
            "L∞ [seed CI] {sessions}", "notes"]
    rows = []
    for p in pubs:
        src = f"published ({p.source})" if p.peer_reviewed else f"reported, not peer reviewed ({p.source})"
        alt = f" ({p.alt})" if p.alt else ""
        nd = 3 if p.mse is not None and round(p.mse, 2) != p.mse else 2   # 0.903 keeps its third decimal
        rows.append([p.method, src, p.params or "–", _target_label(p.target), f"{p.rate_hz:g} Hz", p.init,
                     _num(p.mse, nd) + alt, "–", _num(p.linf, 2, p.linf_qualifier), "–", mark(p.caveats)])
    for o in ours:
        lin = _pair(o.linf)
        if o.linf_mean_targets is not None:
            lin += f" [{_pair(o.linf_mean_targets)}]"
        src = {"seeds": f"ours ({o.n_seeds} seeds)", "ensemble": f"ours ({o.n_seeds}-seed ensemble)",
               "anchor": f"ours, anchor ({o.n_seeds} seed{'s' if o.n_seeds > 1 else ''})",
               "train_val": "ours (train + val, 1 seed)"}.get(o.kind, "ours")
        rows.append([o.method, src, o.params, _target_label(o.target), f"{o.rate_hz:g} Hz", o.init,
                     _pair(o.mse), iv(o.mse_ci, o.mse_boot, 2), lin, iv(o.linf_ci, o.linf_boot, 2),
                     mark(tuple(o.caveats) + _default_caveats(o))])
    desc = PROTOCOLS[proto][0]
    lines = [title or f"**Protocol {proto} = our fold {FOLD_LABEL.get(fold, fold)}** — {desc}", ""]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("| " + " | ".join(["---"] * 6 + ["---:"] * 4 + ["---"]) + " |")
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    lines.append("")
    lines += [f"{n}. {FOOTNOTES[k]}" for k, n in sorted(marks.items(), key=lambda kv: kv[1])]
    return "\n".join(lines)


def render_not_comparable(published: Iterable[Published] = PUBLISHED) -> str:
    """Markdown list of the published results of protocols we do not reproduce (A, E/F), with the reason."""
    out = ["**Not reproduced / never compared** (no number of ours is placed beside these):", ""]
    for p in published:
        if PROTOCOLS[p.protocol][1] is not None:
            continue
        val = ", ".join(x for x in (f"MSE {_num(p.mse)} K²" if p.mse is not None else "",
                                    f"L∞ {_num(p.linf, 2, p.linf_qualifier)} K" if p.linf is not None else "",
                                    p.notes) if x)
        reason = " ".join(FOOTNOTES[k] for k in p.caveats if k in ("dataset_v1", "not_virtual", "first_profile"))
        out.append(f"* protocol {p.protocol} — {p.method} ({p.source}, {p.params or '? params'}): {val or '–'}. {reason}")
    return "\n".join(out)


def render_all(ours_by_fold: Mapping[str, Sequence[Ours]], published: Iterable[Published] = PUBLISHED) -> str:
    """Every reproduced protocol (folds C, A', B' in that order when present) + the not-comparable list."""
    pubs = tuple(published)
    parts = [render_comparison(ours_by_fold[f], f, pubs) for f in ("C", "A_prime", "B_prime") if f in ours_by_fold]
    parts.append(render_not_comparable(pubs))
    return "\n\n".join(parts) + "\n"
