#!/usr/bin/env python3
"""One-command reproducibility & verification launcher for SFAN v3d (MDPI Symmetry).

Usage examples::

    python reproduce.py doctor                    # check Python, PyTorch, C compiler, checkpoints, datasets
    python reproduce.py stage                     # copy the bundled checkpoints to the run folders the scripts read
    python reproduce.py records                   # copy the article's result records (results/) to reports/
    python reproduce.py verify                    # zero-dataset verification: checksums, core tests, C99 build
    python reproduce.py download                  # download/prepare public RWTH, HUST, and (via Kaggle/path) Paderborn
    python reproduce.py eval                      # score the bundled SFAN v3d checkpoints and check them against the paper
    python reproduce.py train --mode quick        # train 1 seed (Fold C) from scratch to verify full training pipeline
    python reproduce.py train --mode headline     # retrain full headline v3d-rpos matrix (Folds C, A', B', seeds 0..2)
    python reproduce.py all                       # run doctor -> verify -> eval (if data present)

The scripts under ``scripts/`` read run folders under ``reports/runs`` and ``reports/runs_minep800``. The bundled
checkpoints are copied there automatically the first time the ``thermal`` package is imported (``stage`` does it by
hand, ``thermal/release.py`` has the rule). ``train`` writes to ``reports/runs_retrained`` so that a retrained model
never stands in the place of a bundled one.

``results/`` holds the result records and tables of the article. ``records`` copies them to ``reports/``, where the
collector scripts and the ``compare`` stages read them (a file that exists is left alone). The copies include the
markers of the reads that were made once, so after ``records`` those read stages refuse to run again: repeat a read
in a fresh clone, before ``records``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent
DATA_RAW = REPO / "data" / "raw"
DATA_PROC = REPO / "data" / "processed"
CKPT_DIR = REPO / "checkpoints"
#: where ``train`` writes: never the run roots that hold the staged bundled checkpoints (``thermal/release.py``)
RETRAIN_ROOT = REPO / "reports" / "runs_retrained"
#: ``eval`` passes when a live value agrees with the printed value of the article: half a unit of its last printed
#: digit, plus this slack for the float differences between platforms
EVAL_SLACK = 1e-3

# Headline reference values (MDPI Symmetry, tab:sota & tab:rules)
PAPER_HEADLINE_V3D_RPOS: dict[str, dict[str, Any]] = {
    "C": {
        "split": "test",
        "target": "pm",
        "lsq_mse": 0.81,
        "lsq_linf": 7.02,
        "f0_mse": 0.49,
        "f0_linf": 3.25,
        "cold_mse": 7.88,
        "cold_linf": 30.53,
    },
    "A_prime": {
        "split": "test",
        "target": "pm",
        "lsq_mse": 1.03,
        "lsq_linf": 5.51,
        "f0_mse": 1.07,
        "f0_linf": 5.52,
        "cold_mse": 1.60,
        "cold_linf": 9.67,
    },
    "B_prime": {
        "split": "test@0.25Hz",
        "target": "mean4",
        "lsq_mse": 0.776,
        "lsq_linf": 4.80,
        "f0_mse": 0.808,
        "f0_linf": 4.80,
        "cold_mse": 1.47,
        "cold_linf": 10.27,
    },
}

#: printed decimals of the article's values: two, but three for the fold-B' MSE under the lsq and the declared start
PAPER_DECIMALS_DEFAULT = 2
PAPER_MSE_DECIMALS: dict[tuple[str, str], int] = {("B_prime", "lsq"): 3, ("B_prime", "f0-rest"): 3}

RWTH_ZENODO_ZIP = "https://zenodo.org/api/records/15599966/files/DriveCycles.zip/content"
HUST_GITHUB_ZIP = "https://github.com/Zirui24/lptn_informed_LSTM/archive/refs/heads/master.zip"


def banner(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n  {title}\n{line}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], *, cwd: Path = REPO, check: bool = True, env: dict[str, str] | None = None) -> int:
    print(f"$ {' '.join(cmd)}")
    merged_env = os.environ.copy()
    merged_env["PYTHONPATH"] = str(REPO / "src") + (
        os.pathsep + merged_env["PYTHONPATH"] if merged_env.get("PYTHONPATH") else ""
    )
    if env:
        merged_env.update(env)
    proc = subprocess.run(cmd, cwd=str(cwd), env=merged_env)
    if check and proc.returncode != 0:
        raise SystemExit(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")
    return proc.returncode


def check_checkpoints_manifest() -> tuple[int, int]:
    manifest_path = CKPT_DIR / "manifest.json"
    if not manifest_path.is_file():
        print("[WARN] checkpoints/manifest.json not found.")
        return 0, 0
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    total, ok = 0, 0
    for run in manifest.get("runs", []):
        rdir = CKPT_DIR / run["group"] / run["run_name"]
        for fname, meta in run["files"].items():
            total += 1
            fp = rdir / fname
            if fp.is_file() and sha256_file(fp) == meta["sha256"]:
                ok += 1
            else:
                print(f"[FAIL] Checksum mismatch or missing file: {fp}")
    return ok, total


def _release():
    """``thermal.release`` of this checkout (the staging rule), imported without the rest of the package's needs."""
    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    from thermal import release

    return release


def cmd_stage(_args: argparse.Namespace) -> None:
    banner("Bundled Checkpoints at the Paths the Scripts Read")
    release = _release()
    res = release.stage(REPO, log=lambda s: print(f"  {s}"))
    for rel in res["missing"]:
        print(f"  [FAIL] not in this checkout: the bundled folder for {rel}")
    print(f"copied now: {len(res['copied'])}   already there (left as they are): {len(res['kept'])}   "
          f"missing: {len(res['missing'])}")
    if res["missing"]:
        raise SystemExit("Some bundled checkpoint folders are missing from this checkout.")


def cmd_records(_args: argparse.Namespace) -> None:
    banner("The Article's Result Records at the Paths the Scripts Read")
    src_root, dst_root = REPO / "results", REPO / "reports"
    man_path = src_root / "MANIFEST.json"
    if not man_path.is_file():
        raise SystemExit("results/MANIFEST.json not found.")
    copied = kept = 0
    for entry in json.loads(man_path.read_text(encoding="utf-8"))["files"]:
        src, dst = src_root / entry["file"], dst_root / entry["file"]
        if not src.is_file() or sha256_file(src) != entry["sha256"]:
            raise SystemExit(f"results/{entry['file']} is missing or differs from results/MANIFEST.json.")
        if dst.exists():
            kept += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        copied += 1
    print(f"copied now: {copied}   already there (left as they are): {kept}")
    print("The read stages that are made once now find their markers under reports/ and refuse to run again.")


def cmd_doctor(_args: argparse.Namespace) -> None:
    banner("SFAN v3d Environment & Asset Doctor")
    print(f"Repository root : {REPO}")
    print(f"Platform        : {platform.platform()} ({platform.machine()})")
    print(f"Python          : {sys.version.split()[0]} ({sys.executable})")

    for pkg in ("numpy", "pandas", "scipy", "sklearn", "yaml", "matplotlib", "torch", "onnx", "onnxruntime", "pytest"):
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {pkg:14s} {ver}")
        except ImportError:
            tag = "optional" if pkg in ("onnx", "onnxruntime", "pytest") else "MISSING"
            print(f"  [--] {pkg:14s} not installed ({tag})")

    try:
        import torch
        accel = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"PyTorch device  : {accel}")
    except Exception:
        pass

    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    print(f"C99 compiler    : {cc or 'NOT FOUND (only needed to compile firmware/sfan)'}")

    ok, total = check_checkpoints_manifest()
    print(f"Checkpoints     : {ok} / {total} files verified by SHA-256")
    items = _release().plan(REPO)
    print(f"Staged runs     : {sum(1 for it in items if it['dst'].is_dir())} / {len(items)} bundled run folders at the "
          f"paths the scripts read (reports/runs, reports/runs_minep800)")

    paderborn_csv = DATA_RAW / "measures_v2.csv"
    paderborn_cache = DATA_PROC / "profiles.npz"
    rwth_cache = DATA_PROC / "rwth" / "profiles.npz"
    hust_cache = DATA_PROC / "hust" / "profiles.npz"
    print("Datasets:")
    print(f"  Paderborn CSV   : {'FOUND' if paderborn_csv.is_file() else 'missing'} ({paderborn_csv})")
    print(f"  Paderborn cache : {'READY' if paderborn_cache.is_file() else 'not built'} ({paderborn_cache})")
    print(f"  RWTH cache      : {'READY' if rwth_cache.is_file() else 'not built'} ({rwth_cache})")
    print(f"  HUST cache      : {'READY' if hust_cache.is_file() else 'not built'} ({hust_cache})")


def _download_file(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "sfan-pmsm-reproduce/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as out:
        shutil.copyfileobj(resp, out)


def _extract_csvs_flat(zip_path: Path, dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir() or "__MACOSX" in member.filename:
                continue
            name = Path(member.filename).name
            if not name.lower().endswith(".csv"):
                continue
            with zf.open(member) as src, open(dst_dir / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def cmd_download(args: argparse.Namespace) -> None:
    banner("Download & Prepare Public Datasets")
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    wanted = set(args.datasets)
    if "all" in wanted:
        wanted = {"paderborn", "rwth", "hust"}

    # 1. Paderborn (Kaggle: wkirgsn/electric-motor-temperature v3)
    if "paderborn" in wanted:
        csv_dst = DATA_RAW / "measures_v2.csv"
        if args.paderborn_csv:
            src = Path(args.paderborn_csv).expanduser().resolve()
            if not src.is_file():
                raise SystemExit(f"Provided --paderborn-csv does not exist: {src}")
            if src != csv_dst:
                print(f"Copying Paderborn CSV from {src} -> {csv_dst} ...")
                shutil.copy2(src, csv_dst)
        elif not csv_dst.is_file():
            kaggle_bin = shutil.which("kaggle")
            if kaggle_bin:
                print("Attempting Kaggle CLI download of wkirgsn/electric-motor-temperature ...")
                rc = run_cmd(
                    [kaggle_bin, "datasets", "download", "-d", "wkirgsn/electric-motor-temperature", "-p", str(DATA_RAW), "--unzip"],
                    check=False,
                )
                if rc != 0:
                    print("[INFO] Kaggle CLI requires ~/.kaggle/kaggle.json credentials.")
            if not csv_dst.is_file():
                print(
                    "\n[ACTION REQUIRED FOR PADERBORN DATASET]\n"
                    "Kaggle requires a free account to download measures_v2.csv (~145 MB):\n"
                    "  1. Download version 3 from: https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature\n"
                    "  2. Extract measures_v2.csv and run:\n"
                    "       python reproduce.py download --datasets paderborn --paderborn-csv /path/to/measures_v2.csv\n"
                )
        if csv_dst.is_file() and not (DATA_PROC / "profiles.npz").is_file():
            print("Building Paderborn processed cache, splits, stats, and peaks (scripts/00_audit_data.py) ...")
            run_cmd([sys.executable, "scripts/00_audit_data.py"])

    # 2. RWTH Aachen (Zenodo CC BY 4.0, direct HTTPS download)
    if "rwth" in wanted:
        rwth_dir = DATA_RAW / "ramones2025_drivecycles"
        if not rwth_dir.exists() or len(list(rwth_dir.glob("[0-9][0-9][0-9].csv"))) < 38:
            rwth_dir.mkdir(parents=True, exist_ok=True)
            zip_tmp = DATA_RAW / "_rwth_zenodo.zip"
            print(f"Downloading RWTH dataset from Zenodo ({RWTH_ZENODO_ZIP}) ...")
            _download_file(RWTH_ZENODO_ZIP, zip_tmp)
            n_csv = _extract_csvs_flat(zip_tmp, rwth_dir)
            zip_tmp.unlink(missing_ok=True)
            print(f"Extracted {n_csv} RWTH CSV files into {rwth_dir}")
        if not (DATA_PROC / "rwth" / "profiles.npz").is_file():
            print("Preparing RWTH processed cache ...")
            run_cmd([sys.executable, "-c", "from thermal.data.external import prepare; prepare('rwth')"])

    # 3. HUST IPMSM (GitHub MIT, direct HTTPS download)
    if "hust" in wanted:
        hust_dir = DATA_RAW / "liu2024_lptn_lstm"
        if not hust_dir.exists() or not (hust_dir / "id_0.csv").is_file() or not (hust_dir / "temperature.csv").is_file():
            hust_dir.mkdir(parents=True, exist_ok=True)
            zip_tmp = DATA_RAW / "_hust_github.zip"
            print(f"Downloading HUST dataset from GitHub ({HUST_GITHUB_ZIP}) ...")
            _download_file(HUST_GITHUB_ZIP, zip_tmp)
            n_csv = _extract_csvs_flat(zip_tmp, hust_dir)
            zip_tmp.unlink(missing_ok=True)
            print(f"Extracted {n_csv} HUST CSV files into {hust_dir}")
        if not (DATA_PROC / "hust" / "profiles.npz").is_file():
            print("Preparing HUST processed cache ...")
            run_cmd([sys.executable, "-c", "from thermal.data.external import prepare; prepare('hust')"])


def cmd_verify(args: argparse.Namespace) -> None:
    banner("Zero-Dataset Verification Suite")

    # 1. Verify bundled checkpoint SHA-256 checksums
    print("\n[1/3] Verifying SHA-256 hashes of all bundled trained checkpoints ...")
    ok, total = check_checkpoints_manifest()
    if total == 0 or ok != total:
        raise SystemExit(f"Checkpoint manifest verification failed ({ok}/{total}).")
    print(f"  PASS: {ok}/{total} checkpoint files match manifest.json.")

    # 2. Run unit tests (data-free core suite by default; full suite if --full-tests and data present)
    print("\n[2/3] Running PyTorch / SFAN / LPTN / Export unit tests ...")
    core_tests = [
        "tests/test_sfan.py",
        "tests/test_scan.py",
        "tests/test_losses.py",
        "tests/test_metrics.py",
        "tests/test_lptn.py",
        "tests/test_export.py",
        "tests/test_firmware_host.py",
    ]
    existing_core = [t for t in core_tests if (REPO / t).is_file()]
    if args.full_tests and (DATA_PROC / "profiles.npz").is_file():
        run_cmd([sys.executable, "-m", "pytest", "-q"])
    elif existing_core:
        run_cmd([sys.executable, "-m", "pytest", "-q", *existing_core])

    # 3. Compile and check portable C99 firmware (if C compiler available)
    print("\n[3/3] Checking portable C99 firmware (firmware/sfan) ...")
    if shutil.which("cc") or shutil.which("gcc") or shutil.which("clang"):
        run_cmd(["make", "-C", "firmware/sfan", "host", "MODEL=v3d_s0"])
        run_cmd(["make", "-C", "firmware/sfan", "host", "MODEL=v3d_rpos_s0"])
        run_cmd([sys.executable, "scripts/23_firmware_gen.py", "--model", "v3d_s0", "--check"])
        run_cmd([sys.executable, "scripts/23_firmware_gen.py", "--model", "v3d_rpos_s0", "--check"])
        run_cmd(["make", "-C", "firmware/sfan", "clean"])
        print("  PASS: Both portable C99 firmware models compiled and matched generated weights.")
    else:
        print("  [SKIP] No C compiler found in PATH; skipping C99 compile check.")

    print("\nAll verification checks passed.")


def cmd_eval(args: argparse.Namespace) -> None:
    banner("Live Evaluation of Bundled SFAN v3d Checkpoints")
    sys.path.insert(0, str(REPO / "src"))

    import numpy as np
    import torch
    from thermal.data.features import physical_scaling_stats
    from thermal.data.packing import prepare_profile
    from thermal.eval.evaluate import evaluate_predictions
    from thermal.export.sfan_export import load_sfan
    from thermal.models.sfan_init import F0Config, F0Init, predict_f0
    from thermal.train.fold_data import DeglitchSpec, load_fold_data
    from thermal.train.sfan_runner import predict_batch

    # Support external --data-dir without copying raw data into the repo
    if args.data_dir:
        src_data = Path(args.data_dir).expanduser().resolve()
        proc_link = DATA_PROC
        raw_link = DATA_RAW
        created_links: list[Path] = []
        if not proc_link.exists() and (src_data / "processed").is_dir():
            proc_link.parent.mkdir(parents=True, exist_ok=True)
            proc_link.symlink_to(src_data / "processed")
            created_links.append(proc_link)
        if not raw_link.exists() and (src_data / "raw").is_dir():
            raw_link.parent.mkdir(parents=True, exist_ok=True)
            raw_link.symlink_to(src_data / "raw")
            created_links.append(raw_link)
    else:
        created_links = []

    if not (DATA_PROC / "profiles.npz").is_file():
        raise SystemExit(
            "Paderborn processed cache not found at data/processed/profiles.npz.\n"
            "Run `python reproduce.py download --datasets paderborn --paderborn-csv /path/to/measures_v2.csv`\n"
            "or pass `--data-dir /path/to/existing_data_folder`."
        )

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    deglitch = DeglitchSpec(mode="slew", max_step_k=1.0)
    results: dict[str, Any] = {"evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "folds": {}}

    try:
        header = f"{'Fold':8s} | {'Rule':8s} | {'Live MSE [K^2]':17s} | {'Paper MSE':10s} | {'Live Max [K]':16s} | {'Paper Max':10s} | Check"
        print(header)
        print("-" * len(header))

        phys_stats = physical_scaling_stats()
        failed: list[str] = []
        for fold_name, ref in PAPER_HEADLINE_V3D_RPOS.items():
            fd = load_fold_data(fold_name, deglitch=deglitch)
            test_pids = list(fd.fold.test)
            inputs = [prepare_profile(fd.raw[pid], pid, phys_stats) for pid in test_pids]
            decimate = {"test": 8} if fold_name == "B_prime" else None
            split_key = ref["split"]
            target_key = ref["target"]

            fold_res: dict[str, Any] = {}
            for rule_name, init_arg in [("lsq", "oracle-lsq"), ("cold", "cold"), ("f0-rest", "f0")]:
                mses: list[float] = []
                linfs: list[float] = []
                for seed in range(3):
                    rdir = CKPT_DIR / "headline_v3d_rpos" / f"sfan__v3d-rpos__{fold_name}__oracle__dg-slew1__s{seed}"
                    if not (rdir / "model.pt").is_file():
                        continue
                    model = load_sfan(rdir)
                    if init_arg == "f0":
                        f0_file = (
                            CKPT_DIR
                            / "f0_start_rules"
                            / f"sfan__v3d-rpos__{fold_name}__oracle__dg-slew1__s{seed}__dense5-sp-rest"
                            / "f0.pt"
                        )
                        if not f0_file.is_file():
                            continue
                        ck = torch.load(f0_file, weights_only=False, map_location="cpu")
                        f0 = F0Init(F0Config.from_dict(ck["f0_config"]), model)
                        f0.load_state_dict(ck["state_dict"])
                        f0.eval()
                        preds_map = predict_f0(model, f0, inputs)
                    else:
                        preds_list, _, batch = predict_batch(model, inputs, init=init_arg, return_aux=True)
                        preds_map = {int(pid): arr for pid, arr in zip(batch.ids, preds_list)}

                    test_evals = [ep for ep in fd.evals if ep.split == "test"]
                    _, agg = evaluate_predictions(preds_map, test_evals, decimate_splits=decimate)
                    block = agg[split_key][target_key]
                    mses.append(float(block["pooled"]["mse"]))
                    if target_key == "mean4":
                        t4_max = max(float(agg[split_key][t]["metrics"]["linf"]["max"]) for t in ("pm", "stator_winding", "stator_tooth", "stator_yoke"))
                        linfs.append(t4_max)
                    else:
                        linfs.append(float(block["metrics"]["linf"]["max"]))

                if mses:
                    m_mse, s_mse = float(np.mean(mses)), float(np.std(mses))
                    m_inf, s_inf = float(np.mean(linfs)), float(np.std(linfs))
                    p_mse = ref[{"lsq": "lsq_mse", "cold": "cold_mse", "f0-rest": "f0_mse"}[rule_name]]
                    p_inf = ref[{"lsq": "lsq_linf", "cold": "cold_linf", "f0-rest": "f0_linf"}[rule_name]]
                    d_mse = PAPER_MSE_DECIMALS.get((fold_name, rule_name), PAPER_DECIMALS_DEFAULT)
                    d_inf = PAPER_DECIMALS_DEFAULT
                    ok = (len(mses) == 3 and abs(m_mse - p_mse) <= 0.5 * 10.0 ** -d_mse + EVAL_SLACK
                          and abs(m_inf - p_inf) <= 0.5 * 10.0 ** -d_inf + EVAL_SLACK)
                    if not ok:
                        failed.append(f"{fold_name}/{rule_name}")
                    print(
                        f"{fold_name:8s} | {rule_name:8s} | {m_mse:6.3f} +- {s_mse:5.3f}   | {p_mse:10.3f} | "
                        f"{m_inf:5.2f} +- {s_inf:4.2f}    | {p_inf:10.2f} | {'PASS' if ok else 'FAIL'}"
                    )
                    fold_res[rule_name] = {
                        "seeds": {"mse": mses, "linf": linfs},
                        "mean_mse": m_mse,
                        "std_mse": s_mse,
                        "mean_linf": m_inf,
                        "std_linf": s_inf,
                        "paper_mse": p_mse,
                        "paper_linf": p_inf,
                        "agrees_with_paper": ok,
                    }
                else:
                    failed.append(f"{fold_name}/{rule_name} (no checkpoint found)")
            results["folds"][fold_name] = fold_res

        out_json = REPO / "reproduced_headline.json"
        out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved live checkpoint evaluation report to {out_json}")
        if failed:
            raise SystemExit("Live values that do not agree with the article (mean of three seeds, to its printed "
                             "digits): " + ", ".join(failed))
        print("All 18 live values agree with the article to its printed digits.")
    finally:
        for lnk in created_links:
            if lnk.is_symlink():
                lnk.unlink()


def cmd_train(args: argparse.Namespace) -> None:
    banner(f"From-Scratch Training ({args.mode} mode)")
    if not (DATA_PROC / "profiles.npz").is_file():
        raise SystemExit(
            "Paderborn processed cache missing. Run `python reproduce.py download --datasets paderborn ...` first."
        )

    print(f"Run folders go to {RETRAIN_ROOT.relative_to(REPO).as_posix()}/ (the bundled checkpoints under "
          f"reports/runs and reports/runs_minep800 are not touched).")
    root_args = ["--runs-root", str(RETRAIN_ROOT)]

    if args.mode == "quick":
        cmd = [
            sys.executable,
            "scripts/02b_train_sfan.py",
            "--variant",
            "v3d-rpos",
            "--fold",
            "C",
            "--seed",
            "0",
            *root_args,
        ]
        if args.epochs is not None:
            cmd += ["--epochs", str(args.epochs)]
        run_cmd(cmd)
        return

    if args.mode == "headline":
        jobs = [
            ("C", 0, None),
            ("C", 1, None),
            ("C", 2, None),
            ("A_prime", 0, 800),
            ("A_prime", 1, 800),
            ("A_prime", 2, 800),
            ("B_prime", 0, 800),
            ("B_prime", 1, 800),
            ("B_prime", 2, 800),
        ]
        for fold, seed, min_ep in jobs:
            cmd = [
                sys.executable,
                "scripts/02b_train_sfan.py",
                "--variant",
                "v3d-rpos",
                "--fold",
                fold,
                "--seed",
                str(seed),
                *root_args,
            ]
            if min_ep is not None:
                cmd += ["--min-epochs", str(min_ep)]
            if args.epochs is not None:
                cmd += ["--epochs", str(args.epochs)]
            run_cmd(cmd)


def cmd_all(args: argparse.Namespace) -> None:
    cmd_doctor(args)
    cmd_verify(args)
    if (DATA_PROC / "profiles.npz").is_file() or args.data_dir:
        cmd_eval(args)
    else:
        print("\n[INFO] Skipping live checkpoint evaluation because Paderborn CSV is not downloaded yet.")
        print("       Run `python reproduce.py download` then `python reproduce.py eval` to score live test profiles.")
    banner("Automated Reproduction Pipeline Complete")


def main() -> None:
    ap = argparse.ArgumentParser(description="SFAN v3d (MDPI Symmetry) Reproducibility Launcher")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Inspect Python, PyTorch, C compiler, checkpoints, and datasets")
    sub.add_parser("stage", help="Copy the bundled checkpoints to the run folders the scripts read (never overwrites)")
    sub.add_parser("records", help="Copy the article's result records from results/ to reports/ (never overwrites)")

    p_dl = sub.add_parser("download", help="Download and prepare public datasets (Paderborn, RWTH, HUST)")
    p_dl.add_argument("--datasets", nargs="+", default=["all"], choices=["all", "paderborn", "rwth", "hust"])
    p_dl.add_argument("--paderborn-csv", type=str, default=None, help="Path to locally downloaded Kaggle measures_v2.csv")

    p_ver = sub.add_parser("verify", help="Zero-dataset verification (hashes, core unit tests, C99 firmware)")
    p_ver.add_argument("--full-tests", action="store_true", help="Run entire pytest suite when datasets are present")

    p_ev = sub.add_parser("eval", help="Score the bundled SFAN v3d checkpoints and check them against the article")
    p_ev.add_argument("--data-dir", type=str, default=None, help="Optional path to existing data/ folder (raw + processed)")

    p_tr = sub.add_parser("train", help="Train SFAN v3d models from scratch")
    p_tr.add_argument("--mode", choices=["quick", "headline"], default="quick")
    p_tr.add_argument("--epochs", type=int, default=None, help="Optional epoch cap for fast smoke tests")

    p_all = sub.add_parser("all", help="Run doctor -> verify -> eval (if data available)")
    p_all.add_argument("--full-tests", action="store_true")
    p_all.add_argument("--data-dir", type=str, default=None)

    args = ap.parse_args()
    dispatch = {
        "doctor": cmd_doctor,
        "stage": cmd_stage,
        "records": cmd_records,
        "download": cmd_download,
        "verify": cmd_verify,
        "eval": cmd_eval,
        "train": cmd_train,
        "all": cmd_all,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
