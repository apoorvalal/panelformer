"""Replay one Qwen stage inside a private Wombat workspace on an idle XPU."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "wombat-long"))
import guard


def protect(celsius):
    if not 0 < celsius < 84:
        raise RuntimeError(f"Stopping Qwen at CPU temperature {celsius} C")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=["small", "large"])
    cli.add_argument("script", choices=["run_qwen.py","int8.py","smoke.py"])
    cli.add_argument("args", nargs=argparse.REMAINDER)
    options = cli.parse_args()
    if not __debug__:
        cli.error("Run without Python optimization so checks are enabled.")
    folder = ROOT / ("wombat-qwen" if options.model == "small" else "wombat-qwen-large")
    if options.script != "run_qwen.py" and not (folder / options.script).is_file():
        cli.error(f"{options.script} is unavailable for {options.model}")
    paths = [folder, ROOT / "panel-ablation-plan", ROOT.parents[1] / "src",
             ROOT / "panel-pilot/reference", ROOT / "panel-pilot"]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    os.environ.update(PYTHONPATH=os.pathsep.join(map(str, paths)),
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      ONEDNN_DETERMINISTIC="1", HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    guard.safe = protect
    guard.BASE = folder
    cmd = [sys.executable, "-B", "-u", options.script, *options.args]
    if options.script=="run_qwen.py":
        cmd=[sys.executable,"-B","-u",str(ROOT/options.script),options.model,*options.args]
    sys.exit(guard.main("xpu", Path(options.script).stem, cmd))
