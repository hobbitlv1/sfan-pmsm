"""Audit of the two public datasets received (see docs/NEW_DATASETS_analysis.md).

Usage: .venv/bin/python -I scripts/00b_audit_new_datasets.py data/raw/ramones2025_drivecycles data/raw/liu2024_lptn_lstm

Part 1: inventory (rows, columns, sampling); part 2: per-session ranges, starts, idle phases, labels, file consistency;
part 3: glitch rates, timing jitter, coverage, candidate validation cycles, the shipped third-order LPTN baseline of
dataset B. Reads CSVs only (downloaded data is untrusted: run with -I, never execute anything from the archives).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

# a non-UTF-8 console (cp1252 on Windows; -I ignores PYTHONUTF8) must not kill a run: characters the console cannot
# encode are printed as '?' (reports and logs written to files keep theirs)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)


def inventory(dirs):
    for d in dirs:
        d = Path(d); files = sorted(d.rglob("*.csv"))
        print(f"\n########## {d.name}: {len(files)} csv files")
        tot = 0; first = True
        for f in files:
            df = pd.read_csv(f, low_memory=False)
            tot += len(df)
            if first:
                print("columns:", list(df.columns)); first = False
            tcol = next((c for c in df.columns if "time" in str(c).lower()), None)
            dt = ""
            if tcol is not None:
                t = pd.to_numeric(df[tcol], errors="coerce").to_numpy(dtype=float)
                dd = np.diff(t); dd = dd[np.isfinite(dd)]
                if dd.size:
                    dt = f"dt med {np.median(dd):.4g} min {dd.min():.4g} max {dd.max():.4g} span {t[-1]-t[0]:.4g}"
            print(f"  {f.name!s:22s} rows {len(df):8d} cols {df.shape[1]:3d} {dt}")
        print(f"total rows {tot}")


def part2(dc, lp):
    def blocks(mask):
        """lengths (in samples) of consecutive True runs"""
        m = np.asarray(mask, bool)
        if not m.any(): return np.array([0])
        d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
        return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)

    print("################ DriveCycles (Ramones 2025) ################")
    rows = []
    allc = []
    for f in sorted(dc.rglob("*.csv")):
        df = pd.read_csv(f)
        t = df["time"].to_numpy(float); dt = np.median(np.diff(t))
        idle = (df["motor_speed"].abs() < 10) & (df["torque"].abs() < 1.0)
        lb = blocks(idle).max() * dt
        rows.append(dict(file=f.stem, pid=int(df["profile_id"].iloc[0]), n=len(df), span_h=round((t[-1]-t[0])/3600, 2), dt=round(dt, 2),
                         n_min=int(df["motor_speed"].min()), n_max=int(df["motor_speed"].max()), tq_min=round(df["torque"].min(), 1), tq_max=round(df["torque"].max(), 1),
                         i_max=round(df["i"].max(), 1), cool_mean=round(df["coolant"].mean(), 1), cool_min=round(df["coolant"].min(), 1), cool_max=round(df["coolant"].max(), 1),
                         rot0_cool0=round(df["rotor"].iloc[0]-df["coolant"].iloc[0], 1), rot_min=round(df["rotor"].min(), 1), rot_max=round(df["rotor"].max(), 1),
                         st_max=round(df["stator"].max(), 1), idle_frac=round(idle.mean(), 2), idle_max_s=int(lb), nan=int(df.isna().sum().sum())))
        allc.append(df)
    R = pd.DataFrame(rows); print(R.to_string(index=False))
    A = pd.concat(allc)
    print(f"\nTOTAL: {len(A)} rows, {R.span_h.sum():.1f} h, profiles {R.pid.min()}..{R.pid.max()} ({R.pid.nunique()} unique)")
    print("global ranges: speed", A.motor_speed.min(), A.motor_speed.max(), "| torque", A.torque.min(), A.torque.max(), "| i", A.i.min(), round(A.i.max(),1),
          "| coolant", A.coolant.min(), A.coolant.max(), "| rotor", A.rotor.min(), A.rotor.max(), "| stator", A.stator.min(), A.stator.max())
    print("rotor > 60 C share %.3f, > 70 C share %.4f; stator > 60 share %.3f" % ((A.rotor > 60).mean(), (A.rotor > 70).mean(), (A.stator > 60).mean()))
    print("rotor label step stats |dy| p99 %.3f max %.2f K; stator p99 %.3f" % (np.percentile(np.abs(np.diff(A.rotor)), 99), np.abs(np.diff(A.rotor)).max(), np.percentile(np.abs(np.diff(A.stator)), 99)))
    print("rotor resolution (unique fractional parts):", sorted(set(np.round(A.rotor % 1, 3)))[:12], "...")
    print("negative speed share %.4f; |speed|<10 & |tq|<1 share %.3f" % ((A.motor_speed < -10).mean(), ((A.motor_speed.abs() < 10) & (A.torque.abs() < 1)).mean()))
    print("time starts:", [round(float(d['time'].iloc[0]), 2) for d in allc[:6]], "...")

    print("\n################ LPTN-informed LSTM data (Liu 2024) ################")
    rows = []; ids = []
    for f in sorted(lp.glob("id_*.csv"), key=lambda p: int(p.stem.split("_")[1])):
        df = pd.read_csv(f); ids.append((f.stem, df))
        temps = ["water_outlet","bearing","ambient","rotor","endwind_1","endwind_2","slotside","slotopen","activewind_1","slotbottom","activewind_2","outer_yoke","endcap"]
        idle = (df["speed"].abs() < 10) & (df["Torque"].abs() < 1.0)
        rows.append(dict(id=f.stem, n=len(df), n_min=round(df.speed.min(),1), n_max=round(df.speed.max(),1), tq_min=round(df.Torque.min(),1), tq_max=round(df.Torque.max(),1),
                         iq_max=round(df.IqFbk.abs().max(),1), id_min=round(df.IdFbk.min(),1), uq_max=round(df.Uq.abs().max(),1), pele_max=round(df.Pele_PA.max()/1000,1),
                         water_mean=round(df.water_outlet.mean(),1), amb_mean=round(df.ambient.mean(),1), rot0_w0=round(df.rotor.iloc[0]-df.water_outlet.iloc[0],1),
                         rot_min=round(df.rotor.min(),1), rot_max=round(df.rotor.max(),1), wind_max=round(df[["activewind_1","activewind_2","endwind_1","endwind_2"]].max().max(),1),
                         tmax_all=round(df[temps].max().max(),1), idle_frac=round(idle.mean(),2), idle_max=int(blocks(idle).max()), nan=int(df.isna().sum().sum())))
    L = pd.DataFrame(rows); print(L.to_string(index=False))
    A = pd.concat([d for _, d in ids]); print(f"TOTAL id files: {len(A)} rows")
    print("rotor |dy| per sample: p50 %.4f p99 %.3f max %.2f; water_outlet |dy| p99 %.3f" % (np.percentile(np.abs(np.diff(A.rotor)),50), np.percentile(np.abs(np.diff(A.rotor)),99), np.abs(np.diff(A.rotor)).max(), np.percentile(np.abs(np.diff(A.water_outlet)),99)))
    print("Id/Iq ref vs fbk: mean|IdRef-IdFbk| %.2f, mean|IqRef-IqFbk| %.2f; Pele_PI vs Pele_PA corr %.3f, mean PI %.0f PA %.0f" % ((A.IdRef-A.IdFbk).abs().mean(), (A.IqRef-A.IqFbk).abs().mean(), A.Pele_PI.corr(A.Pele_PA), A.Pele_PI.mean(), A.Pele_PA.mean()))
    print("ambient range", A.ambient.min(), A.ambient.max(), "| water_outlet range", A.water_outlet.min(), A.water_outlet.max(), "| rotor", A.rotor.min(), A.rotor.max())
    print("rotor > 60 share %.3f, > 80 share %.3f; winding max %.1f" % ((A.rotor>60).mean(), (A.rotor>80).mean(), A[["activewind_1","activewind_2","endwind_1","endwind_2"]].max().max()))
    T = pd.read_csv(lp / "temperature.csv")
    print("\ntemperature.csv:", T.shape, "columns:", list(T.columns)); print(T.head(3).to_string())
    extra = [c for c in T.columns if c not in A.columns]; print("extra columns vs id files:", extra)
    if "id" in T.columns or "profile_id" in T.columns:
        c = "id" if "id" in T.columns else "profile_id"; print("rows per id in temperature.csv:", T[c].value_counts().sort_index().to_dict())
    # does temperature.csv equal the concatenation of the id files (common columns)?
    common = [c for c in A.columns if c in T.columns]
    same = len(T) == len(A) and np.allclose(T[common].to_numpy(float), A[common].to_numpy(float), equal_nan=True)
    print("temperature.csv == concat(id_0..id_15) on common columns (in file order 0..15):", same)
    if not same and len(T) == len(A):
        # try the zip order (id_0, id_1, id_10, id_11, ...)
        order = sorted(lp.glob("id_*.csv"), key=lambda p: p.stem)
        A2 = pd.concat([pd.read_csv(f) for f in order])
        print("  == concat in lexical order:", np.allclose(T[common].to_numpy(float), A2[common].to_numpy(float), equal_nan=True))


def part3(dc, lp):
    print("################ DriveCycles: glitches, timing, coverage ################")
    A = pd.concat([pd.read_csv(f) for f in sorted(dc.rglob("*.csv"))])
    dy = A.groupby("profile_id")["rotor"].diff().abs()
    hours = len(A) / 3600
    print(f"rotor steps > 2 K: {(dy > 2).sum()} ({(dy > 2).sum() / hours:.2f}/h), > 5 K: {(dy > 5).sum()}, > 10 K: {(dy > 10).sum()}")
    big = A.loc[dy > 5, ["profile_id", "time", "rotor", "motor_speed"]]; print("steps > 5 K:\n", big.to_string())
    ds = A.groupby("profile_id")["stator"].diff().abs(); print(f"stator steps > 2 K: {(ds > 2).sum()}")
    # timing irregularity in the 0.98-s files
    for pid in (1, 5, 9, 10):
        t = A.loc[A.profile_id == pid, "time"].to_numpy(); d = np.diff(t)
        print(f"pid {pid}: dt<0.95 share {np.mean(d < 0.95):.3f}, dt>1.05 share {np.mean(d > 1.05):.3f}, unique dt (rounded 0.05): {sorted(set(np.round(d / 0.05) * 0.05))[:8]}")
    # steady-state share: 60-s windows with speed range < 50 rpm and torque range < 5 Nm
    st = []
    for pid, g in A.groupby("profile_id"):
        n = len(g) // 60 * 60
        if n == 0: continue
        sp = g["motor_speed"].to_numpy()[:n].reshape(-1, 60); tq = g["torque"].to_numpy()[:n].reshape(-1, 60)
        st.append(((sp.max(1) - sp.min(1) < 50) & (tq.max(1) - tq.min(1) < 5)).mean() * n)
    print(f"steady-state share (60-s windows, Δn<50 rpm, Δτ<5 Nm): {sum(st) / len(A):.2f}")
    print(f"coverage: n>4000 rpm {np.mean(A.motor_speed > 4000):.3f}, |τ|>80 Nm {np.mean(A.torque.abs() > 80):.3f}, i>400 A {np.mean(A.i > 400):.3f}, i>500 A {np.mean(A.i > 500):.4f}")
    print(f"coolant setpoints (profile means rounded to 5): {((A.groupby('profile_id')['coolant'].mean() / 5).round() * 5).astype(int).value_counts().sort_index().to_dict()}")
    for pid in (15, 32):
        g = A[A.profile_id == pid]; print(f"candidate validation cycle {pid}: {len(g)} s, n {g.motor_speed.min():.0f}..{g.motor_speed.max():.0f}, τ {g.torque.min():.0f}..{g.torque.max():.0f}, rotor {g.rotor.min():.1f}..{g.rotor.max():.1f}, coolant {g.coolant.mean():.1f}")
    # stator-rotor relation: how often rotor > stator
    print(f"rotor > stator share {np.mean(A.rotor > A.stator):.2f}; max(rotor - stator) {np.max(A.rotor - A.stator):.1f} K; max(stator - rotor) {np.max(A.stator - A.rotor):.1f} K")

    print("\n################ LPTN data: baselines, definitions, glitches ################")
    T = pd.read_csv(lp / "temperature.csv")
    print("active_wind == mean(activewind_1,2):", np.allclose(T.active_wind, T[["activewind_1", "activewind_2"]].mean(1), atol=1e-6))
    cands = {"mean(slotside,slotopen,slotbottom,outer_yoke)": ["slotside","slotopen","slotbottom","outer_yoke"],
             "mean(slotside,slotopen,slotbottom)": ["slotside","slotopen","slotbottom"], "mean(outer_yoke,slotbottom)": ["outer_yoke","slotbottom"],
             "mean(slotside,slotopen)": ["slotside","slotopen"], "mean(all 9 stator sensors)": ["endwind_1","endwind_2","slotside","slotopen","activewind_1","slotbottom","activewind_2","outer_yoke","endcap"],
             "mean(slotside,slotopen,slotbottom,outer_yoke,endcap)": ["slotside","slotopen","slotbottom","outer_yoke","endcap"]}
    for k, cols in cands.items():
        print(f"stator == {k}: max|diff| {np.abs(T.stator - T[cols].mean(1)).max():.4f}")
    print("\nthird-order LPTN estimates shipped in temperature.csv (paper's LPTN stage), error vs measured, per session:")
    rows = []
    for i, g in T.groupby("id"):
        r = {"id": i, "n": len(g), "water": round(g.water_outlet.mean(), 1)}
        for a, b in (("rotor", "rotor_est"), ("active_wind", "active_wind_est"), ("stator", "stator_est")):
            e = (g[b] - g[a]).to_numpy(float)
            r[f"{a[:5]}_mse"] = round(float(np.mean(e ** 2)), 2); r[f"{a[:5]}_mae"] = round(float(np.mean(np.abs(e))), 2); r[f"{a[:5]}_linf"] = round(float(np.abs(e).max()), 2)
        r["est0-meas0 rotor"] = round(float(g.rotor_est.iloc[0] - g.rotor.iloc[0]), 2)
        rows.append(r)
    R = pd.DataFrame(rows); print(R.to_string(index=False))
    e = (T.rotor_est - T.rotor).to_numpy(float); print(f"pooled rotor LPTN: MSE {np.mean(e**2):.2f} K², MAE {np.mean(np.abs(e)):.2f}, L∞ {np.abs(e).max():.2f}")
    dy = T.groupby("id")["rotor"].diff().abs(); print(f"rotor steps > 2 K: {(dy > 2).sum()} ({(dy > 2).sum() / (len(T)/3600):.2f}/h), > 5 K: {(dy > 5).sum()}; locations > 5 K:")
    print(T.loc[dy > 5, ["id", "rotor", "speed"]].assign(row=lambda d: d.index).to_string())
    print("speed >= 0 everywhere:", bool((T.speed >= 0).all()), "| Pele_PI vs 1.5(Ud*Id+Uq*Iq) corr:", round(T.Pele_PI.corr(1.5 * (T.Ud * T.IdFbk + T.Uq * T.IqFbk)), 4),
          "| Pele_PI vs 1.5(UdId+UqIq) ratio mean:", round((T.Pele_PI / (1.5 * (T.Ud * T.IdFbk + T.Uq * T.IqFbk)).replace(0, np.nan)).median(), 3))
    print("Pele_PA vs torque*speed*2pi/60 (mech power) ratio median:", round((T.Pele_PA / (T.Torque * T.speed * 2 * np.pi / 60).replace(0, np.nan)).median(), 3))
    print("session order check (first ambient/water per id):", {i: (round(g.ambient.iloc[0], 1), round(g.water_outlet.iloc[0], 1)) for i, g in T.groupby("id")})


if __name__ == "__main__":
    dc, lp = Path(sys.argv[1]), Path(sys.argv[2])
    inventory([dc, lp])
    part2(dc, lp)
    part3(dc, lp)
