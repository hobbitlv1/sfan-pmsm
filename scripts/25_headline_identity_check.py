"""the specification: identity check of the six A'/B' run pairs of the variant (reports/runs against reports/runs_minep800).
Reads stored files only. Trains nothing, evaluates nothing, writes nothing.

    python -I scripts/25_headline_identity_check.py [repository root] > reports/step25_headline_identity_check.json

Run on the machine that holds both run sets (the RTX PC)."""
import hashlib, json, pathlib, sys
import torch

ROOT = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1]
A, B = ROOT / "reports" / "runs", ROOT / "reports" / "runs_minep800"
out = {"pairs": []}
for fold in ("A_prime", "B_prime"):
    for seed in (0, 1, 2):
        name = f"sfan__v3d-rpos__{fold}__oracle__dg-slew1__s{seed}"
        rec = {"run": name}
        for tag, base in (("runs", A), ("runs_minep800", B)):
            d = base / name
            done = json.loads((d / "done.json").read_text(encoding="utf-8"))
            rec[tag] = {"done": done,
                        "sha256_model": hashlib.sha256((d / "model.pt").read_bytes()).hexdigest(),
                        "sha256_best": hashlib.sha256((d / "best.pt").read_bytes()).hexdigest()}
        for fn in ("model.pt", "best.pt"):
            ca = torch.load(A / name / fn, map_location="cpu", weights_only=False)
            cb = torch.load(B / name / fn, map_location="cpu", weights_only=False)
            sa = ca["state_dict"] if isinstance(ca, dict) and "state_dict" in ca else ca
            sb = cb["state_dict"] if isinstance(cb, dict) and "state_dict" in cb else cb
            keys_equal = list(sa.keys()) == list(sb.keys())
            n_equal, worst, n = 0, 0.0, 0
            if keys_equal:
                for k in sa:
                    ta, tb = sa[k], sb[k]
                    if not torch.is_tensor(ta):
                        continue
                    n += 1
                    if ta.shape == tb.shape and torch.equal(ta, tb):
                        n_equal += 1
                    elif ta.shape == tb.shape:
                        worst = max(worst, float((ta.double() - tb.double()).abs().max()))
                    else:
                        worst = float("inf")
            cfg_equal = (ca.get("config") == cb.get("config")) if isinstance(ca, dict) and isinstance(cb, dict) else None
            rec[fn] = {"keys_equal": keys_equal, "tensors": n, "tensors_bit_equal": n_equal,
                       "largest_abs_difference": worst, "config_equal": cfg_equal,
                       "identical": bool(keys_equal and n == n_equal and n > 0)}
        out["pairs"].append(rec)
out["torch"] = torch.__version__
json.dump(out, sys.stdout, indent=1, default=str)
