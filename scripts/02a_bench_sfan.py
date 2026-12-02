"""Step 2a micro-benchmarks: parameter counts, chunked-scan speed, epoch-equivalent forward+backward.

Usage (venv active)::

    python -I scripts/02a_bench_sfan.py                 # everything, CPU (4 threads) + MPS
    python -I scripts/02a_bench_sfan.py --devices cpu   # CPU only
    python -I scripts/02a_bench_sfan.py --quick         # 2 batches instead of the whole epoch

Sections:
1. parameter counts of every SFAN variant and SPEN (effective: masked weights excluded);
2. chunked scan alone, B = 8, T = 43,200, 40 states (per-state log_a), float32, chunks 64/128/256;
3. one epoch-equivalent over the fold-C training set (62 profiles, 8 batches of <= 8 lanes, oracle
   init, masked MSE on the 4 outputs): forward + backward wall time of the 2nd epoch (the 1st, which
   includes allocator and MPS kernel warm-up, is reported beside it) and peak memory.

Every measurement of sections 2-3 runs in a fresh subprocess so that the CPU peak RSS
(``resource.getrusage(...).ru_maxrss``) belongs to that configuration alone. MPS memory:
``torch.mps.current_allocated_memory()`` after the forward pass (saved activations, max over batches)
and ``driver_allocated_memory()`` (pool incl. cache). No training, no metrics: timing only.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import subprocess
import sys
import time

import torch

from thermal.models.sfan import SFAN
from thermal.models.spen import SPEN

THREADS = 4
VARIANTS: dict[str, dict] = {
    "SFAN (default)": {},
    "SFAN dense head": {"attention": False},
    "SFAN no corrections": {"corrections": False},
    "SFAN constant poles (LTI)": {"schedule": False},
    "SFAN Wiener": {"hammerstein": False},
    "SFAN unanchored copper": {"anchored_copper": False},
    "SFAN beta = ln 3": {"beta": math.log(3.0)},
    "SFAN no margin head": {"margin_head": False},
    "SFAN K=1": {"K": 1},
    "SFAN K=2": {"K": 2},
    "SFAN K=4": {"K": 4},
    "SFAN J=2": {"J": 2},
    "SFAN J=6": {"J": 6},
    "SPEN": None,
}
EPOCH_VARIANTS = ("SFAN (default)", "SFAN dense head", "SFAN no corrections", "SFAN constant poles (LTI)",
                  "SFAN Wiener", "SPEN")


def build(name: str, chunk: int = 128) -> torch.nn.Module:
    """Model of a variant name."""
    kw = VARIANTS[name]
    return SPEN(chunk=chunk) if kw is None else SFAN(chunk=chunk, **kw)


def rss_mb() -> float:
    """Peak resident set size of this process in MB (macOS reports bytes, Linux kB)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


# ------------------------------------------------------------------------------------------------
# workers (run in a subprocess)
# ------------------------------------------------------------------------------------------------
def worker_scan(device: str, chunk: int, reps: int = 3) -> dict:
    from thermal.models.scan import chunked_scan

    B, T, C = 8, 43_200, 40
    gen = torch.Generator().manual_seed(0)
    tau = torch.tensor([15.0, 40, 120, 300, 720, 1500, 3000, 6000]).repeat(5)
    log_a = (-0.5 / (tau * 2.0 ** (2 * torch.rand(B, T, C, generator=gen) - 1))).to(device)
    u = (20 + 80 * torch.rand(B, T, C, generator=gen)).to(device)
    s0 = (20 + 80 * torch.rand(B, C, generator=gen)).to(device)
    base = rss_mb()
    times = []
    act = 0.0
    for r in range(reps + 1):
        la, uu = log_a.clone().requires_grad_(), u.clone().requires_grad_()
        sync(device)
        t0 = time.perf_counter()
        s = chunked_scan(la, uu, s0, chunk=chunk, check=False)
        if device == "mps":
            sync(device)
            act = max(act, torch.mps.current_allocated_memory() / 1e6)
        s.sum().backward()
        sync(device)
        if r > 0:
            times.append(time.perf_counter() - t0)
    out = {"time_s": min(times), "rss_peak_mb": rss_mb(), "rss_delta_mb": rss_mb() - base}
    if device == "mps":
        out.update({"mps_after_fwd_mb": act, "mps_driver_mb": torch.mps.driver_allocated_memory() / 1e6})
    return out


def worker_epoch(device: str, name: str, quick: bool) -> dict:
    from thermal.data.packing import load_fold_inputs, make_lanes, pack

    inputs = load_fold_inputs("C", "train")
    lanes = make_lanes({p: it.length for p, it in inputs.items()}, batch_size=8)
    if quick:
        lanes = lanes[:2]
    torch.manual_seed(0)
    model = build(name).to(device)
    base = rss_mb()

    def run(ids) -> float:
        batch = pack(inputs, ids, device=device)
        out = model.forward_profiles(batch.phi, batch.coolant, batch.ambient, batch.mask, init="oracle", y0=batch.y0)
        nonlocal act
        if device == "mps":
            sync(device)
            act = max(act, torch.mps.current_allocated_memory() / 1e6)
        err = (out.y - batch.y) ** 2 * batch.mask[..., None]
        loss = err.sum() / batch.mask.sum()
        model.zero_grad(set_to_none=True)
        loss.backward()
        return float(loss.detach())

    act = 0.0
    epochs = []                                        # epoch 1 includes allocator / MPS kernel warm-up
    for _ in range(2):
        sync(device)
        t0 = time.perf_counter()
        per_batch = []
        for ids in lanes:
            tb = time.perf_counter()
            run(ids)
            sync(device)
            per_batch.append(time.perf_counter() - tb)
        epochs.append(time.perf_counter() - t0)
    n_samples = sum(inputs[p].length for ids in lanes for p in ids)
    out = {"epoch_s": epochs[1], "first_epoch_s": epochs[0], "max_batch_s": max(per_batch), "n_batches": len(lanes),
           "n_samples": n_samples, "rss_peak_mb": rss_mb(), "rss_delta_mb": rss_mb() - base}
    if device == "mps":
        out.update({"mps_after_fwd_mb": act, "mps_driver_mb": torch.mps.driver_allocated_memory() / 1e6})
    return out


# ------------------------------------------------------------------------------------------------
# driver
# ------------------------------------------------------------------------------------------------
def spawn(args: list[str]) -> dict:
    cmd = [sys.executable, "-I", __file__, "--worker", *args]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return {"error": res.stderr.strip().splitlines()[-1] if res.stderr.strip() else f"exit {res.returncode}"}
    return json.loads(res.stdout.strip().splitlines()[-1])


def fmt_mem(r: dict, device: str) -> str:
    if device == "mps":
        return f"{r['mps_after_fwd_mb']:.0f} (driver {r['mps_driver_mb']:.0f})"
    return f"{r['rss_peak_mb']:.0f} (+{r['rss_delta_mb']:.0f})"


def print_params() -> None:
    print("## 1. Parameter counts (effective trainable parameters)\n")
    print("| variant | loss net | schedule | head | dynamics | total | state (fp32) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name in VARIANTS:
        m = build(name)
        if isinstance(m, SPEN):
            print(f"| {name} | - | - | - | - | {m.param_counts()['total']} | 4 |")
            continue
        p = m.param_counts()
        print(f"| {name} | {p['loss_net']} | {p['schedule']} | {p['head']} | {p['dynamics']} | {p['total']} | {m.n_state} |")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--devices", nargs="+", default=["cpu", "mps"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--worker", nargs="+", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    torch.set_num_threads(THREADS)
    if args.worker:
        kind, device = args.worker[0], args.worker[1]
        res = worker_scan(device, int(args.worker[2])) if kind == "scan" else worker_epoch(device, args.worker[2], args.worker[3] == "1")
        print(json.dumps(res))
        return
    devices = [d for d in args.devices if d != "mps" or torch.backends.mps.is_available()]
    print(f"torch {torch.__version__}, CPU threads {THREADS}, devices {devices}, float32\n")
    print_params()
    print("## 2. Chunked scan alone: B = 8, T = 43,200, 40 states, forward + backward (best of 3)\n")
    print("| device | chunk L | time [s] | peak memory [MB] |")
    print("|---|---:|---:|---|")
    for dev in devices:
        for chunk in (64, 128, 256):
            r = spawn(["scan", dev, str(chunk)])
            print(f"| {dev} | {chunk} | {r['time_s']:.3f} | {fmt_mem(r, dev)} |" if "error" not in r else f"| {dev} | {chunk} | error: {r['error']} | |")
    print("\nCPU memory = process peak RSS (+ increase over the RSS before the first forward); MPS = allocated after"
          " the forward pass (driver pool incl. cache).\n")
    print("## 3. Epoch-equivalent, fold-C training set (62 profiles, batches of 8, oracle init, masked MSE)\n")
    print("| variant | device | epoch fwd+bwd [s] (2nd) | 1st epoch [s] | slowest batch [s] | batches | samples | peak memory [MB] |")
    print("|---|---|---:|---:|---:|---:|---:|---|")
    for name in EPOCH_VARIANTS:
        for dev in devices:
            r = spawn(["epoch", dev, name, "1" if args.quick else "0"])
            if "error" in r:
                print(f"| {name} | {dev} | error: {r['error']} | | | | | |")
                continue
            print(f"| {name} | {dev} | {r['epoch_s']:.2f} | {r['first_epoch_s']:.2f} | {r['max_batch_s']:.2f} | {r['n_batches']} "
                  f"| {r['n_samples']} | {fmt_mem(r, dev)} |")


if __name__ == "__main__":
    main()
