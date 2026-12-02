"""Benchmark the deployment build on a Developer Cloud board with a request body that follows the service's own OpenAPI
schema (kebab-case ST Edge AI options; no client-only keys such as fromModel), reusing ST's client for login, upload,
polling and result parsing.

    STM32AI_DC_CLIENT=<checkout> python -I scripts/18_devcloud_benchmark.py --board STM32N6570-DK --plain              # the deployment path (m55_fp32)
    ... --board STM32N6570-DK                                                                                   # the Neural-ART path, default profile
    ... --board STM32N6570-DK --model reports/export/sfan_v3d_s0_int8_hybrid.onnx --aton native-float=true ...  # the ladder base profile
    ... --board STM32H7S78-DK --target stm32h7                                                                 # the surrogate

The session comes from scripts/18_devcloud_session_import.py (the user's browser sign-in; no password anywhere). --valinput is accepted by
the service but the benchmark worker never receives the file (tested). Results: reports/export/devcloud/.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
# ST's client (stm32ai-modelzoo-services/common/stm32ai_dc, a07f68a) is not part of this repository: point STM32AI_DC_CLIENT at a
# checkout of stm32ai-modelzoo-services (the folder that contains common/); the client needs requests, marshmallow, tqdm, numpy.
CLIENT = Path(os.environ.get("STM32AI_DC_CLIENT", HERE.parent / "external" / "stm32ai-modelzoo-services"))
sys.path.insert(0, str(CLIENT)); os.environ.setdefault("STATS_TYPE", "script_devcloud")
from common.stm32ai_dc import CliParameters, CloudBackend, Stm32Ai  # noqa: E402
from common.stm32ai_dc.backend.cloud.helpers import send_post       # noqa: E402
from common.stm32ai_dc.errors import BenchmarkParameterError       # noqa: E402

MODEL = HERE.parent / "reports" / "export" / "sfan_v3d_s0_fp32.onnx"

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--board", required=True); ap.add_argument("--target", default=None)
    ap.add_argument("--model", default=str(MODEL)); ap.add_argument("--version", default="4.1.0"); ap.add_argument("--keep", action="store_true")
    ap.add_argument("--plain", action="store_true", help="N6 without the Neural-ART options")
    ap.add_argument("--valoutput", action="store_true", help="also register the file as the output reference")
    ap.add_argument("--aton", action="append", default=[], help="extra Neural-ART compiler option key=value (true/false/number), e.g. native-float=true")
    ap.add_argument("--valinput", default=None, help="npz with m_inputs_*/m_outputs_* rows: on-target validation on these rows instead of random inputs")
    ap.add_argument("--input-type", default="float32", help="input-data-type passed to the compiler (float32 default; int8 = the firmware supplies the codes, no software quantize epoch)")
    ap.add_argument("--output-type", default="float32", help="output-data-type passed to the compiler (float32 default; int8 = no software dequantize epoch)")
    ap.add_argument("--tag", default="", help="suffix for the saved JSON name")
    a = ap.parse_args()
    stmai = Stm32Ai(CloudBackend("", "", a.version)); be = stmai.backend; svc = be.benchmark_service
    print("connected; core", be.version)
    boards = {b.name for b in stmai.get_benchmark_boards()}
    if a.board not in boards: raise SystemExit(f"{a.board} not in the farm now: {sorted(boards)}")
    name = Path(a.model).name
    is_n6 = a.board == "STM32N6570-DK"
    body = {"model": name, "version": be.version, "target": a.target or ("stm32n6" if is_n6 else "stm32h7"),
            "input-data-type": a.input_type, "output-data-type": a.output_type, "inputs-ch-position": "chfirst"}
    if is_n6 and not a.plain:
        body["st-neural-art"] = "default"; body["atonnOptions"] = {"enable-epoch-controller": True}
        for kv in a.aton:
            k, v = kv.split("=", 1); body["atonnOptions"][k] = (True if v.lower() == "true" else False if v.lower() == "false" else float(v) if "." in v else int(v))
    if not is_n6:
        body["optimization"] = "balanced"
    if a.valinput:
        be.file_service.upload_validation_input_file(a.valinput); vname = Path(a.valinput).name; body["valinput"] = vname
        if a.valoutput:
            be.file_service.upload_validation_output_file(a.valinput); body["valoutput"] = vname
        print("validation file uploaded:", vname, "| server lists:", [f.get("name") for f in (be.file_service.listValidationInputFiles() or [])][:5])
    print("request body:", json.dumps(body))

    def trigger(options, board_name, version=None):
        if name not in [m["name"] for m in be.file_service.list_models()]:
            raise SystemExit("model not uploaded")
        resp = send_post(f"{svc.main_route}/benchmark/{board_name.lower()}", withToken=svc.auth_token, usingJson=body)
        if resp.status_code != 200:
            raise BenchmarkParameterError(board_name, f"HTTP {resp.status_code}: {resp.text[:600]}")
        j = resp.json(); print("benchmark id", j.get("benchmarkId")); return j["benchmarkId"]
    svc.trigger_benchmark = trigger

    stmai.upload_model(a.model); print("uploaded", name)
    try:
        t0 = time.time()
        bm = stmai.benchmark(CliParameters(model=name, target=body["target"]), a.board)
        print(f"done in {time.time() - t0:.0f} s on {bm.device}: duration {bm.duration_ms} ms, cycles {bm.cycles}, cycles/macc {bm.cycles_by_macc}, "
              f"rom {bm.rom_size} B, ram {bm.ram_size} B, weights {bm.weights} B, activations {bm.activations_size} B, "
              f"int flash {bm.internal_flash_consumption} B, int ram {bm.internal_ram_consumption} B, ext flash {bm.external_flash_consumption} B, ext ram {bm.external_ram_consumption} B, "
              f"lib flash est {bm.estimated_library_flash_size} B, lib ram est {bm.estimated_library_ram_size} B, "
              f"validation error {bm.validation_error} ({bm.validation_error_description}), metrics {[m._asdict() if hasattr(m, '_asdict') else m for m in (bm.validation_metrics or [])][:3]}, cli {bm.cli_version_str}")
        out = HERE / "results"; out.mkdir(exist_ok=True)
        d = bm._asdict(); (out / f"{name}__{a.board}__{body['target']}{'_plain' if a.plain else ''}{'_valio' if a.valinput else ''}{'_base' if a.aton else ''}{a.tag}.json").write_text(json.dumps(d, indent=1, default=str), encoding="utf-8")
        print("saved", out / f"{name}__{a.board}__{body['target']}{'_plain' if a.plain else ''}.json")
    finally:
        if not a.keep:
            try: stmai.delete_model(name); print("deleted", name)
            except Exception as e: print("delete failed:", type(e).__name__)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
