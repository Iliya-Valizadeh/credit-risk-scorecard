"""Send a training job to a private Kaggle notebook.

    python cloud/send.py tables                        # build every column, needs 25 GB
    python cloud/send.py practice --device cpu --models lgbm lgbm_et
    python cloud/send.py refit --device cpu --models lgbm lgbm_et
    python cloud/send.py refit --device cuda --models xgboost network
    python cloud/send.py reasons --without-age --without-family   # after age_fix.py
    python cloud/send.py contest --device cuda         # score the contest's test people

Packs this package and one job file into a single script and uploads it as a private
notebook. `refit` and `contest` take their settings from reports/full_protocol.json, so
nothing can be changed after the choice was locked. Needs the kaggle command, signed in,
and the rules of the Home Credit competition accepted on that account.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path

from credit_risk_scorecard.age_fix import rate_used, without_age, without_family
from credit_risk_scorecard.rate_leak import without_rate

HERE = Path(__file__).parent
ROOT = HERE.parent
TABLES = "credit-full-history-tables"


def pack(src: Path) -> str:
    """The package as text, so that one script holds everything the job needs."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(src.rglob("*.py")):
            z.write(f, f.relative_to(src).as_posix())
    return base64.b64encode(buffer.getvalue()).decode()


def settings(models: list[str], device: str, protocol: dict[str, object]) -> dict[str, object]:
    """What the refit job may know: the locked settings and column names, nothing else."""
    locked = protocol["models"]
    weights = protocol["blend"]["weights"]  # type: ignore[index]
    return {
        "device": device,
        "columns": protocol["features"]["selected_features"],  # type: ignore[index]
        "models": {m: locked[m] for m in models or weights if weights[m] > 0},  # type: ignore[index]
        "weights": weights,
    }


def script(job: str, values: dict[str, object]) -> str:
    head = (
        "import base64, io, json, sys, zipfile\n"
        f'code = base64.b64decode("{pack(ROOT / "src")}")\n'
        'zipfile.ZipFile(io.BytesIO(code)).extractall("/tmp/src")\n'
        'sys.path.insert(0, "/tmp/src")\n'
        f"JOB = json.loads({json.dumps(values)!r})\n"
    )
    return head + (HERE / f"job_{job}.py").read_text(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["tables", "practice", "refit", "reasons", "contest"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--without-rate", action="store_true", help="see rate_leak.py")
    parser.add_argument("--without-age", action="store_true", help="see age_fix.py")
    parser.add_argument("--without-family", action="store_true", help="see age_fix.py")
    parser.add_argument("--dry-run", action="store_true", help="write the files, send nothing")
    args = parser.parse_args()

    values: dict[str, object] = {}
    slug = TABLES
    if args.job == "practice":
        plan = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
        chosen = {k: v for k, v in plan["models"].items() if k in args.models}
        values = {**plan, "device": args.device, "models": chosen}
        slug = f"credit-full-history-practice-{args.device}"
    elif args.job != "tables":
        text = (ROOT / "reports" / "full_protocol.json").read_text(encoding="utf-8")
        values = settings(args.models, args.device, json.loads(text))
        slug = f"credit-full-history-{args.job}-{args.device}"
        if args.without_rate:
            values["columns"] = without_rate(values["columns"])  # type: ignore[arg-type]
            slug += "-without-rate"
        if args.without_age:
            values["columns"] = without_age(values["columns"])  # type: ignore[arg-type]
            slug += "-without-age"
        if args.without_family:
            values["columns"] = without_family(values["columns"])  # type: ignore[arg-type]
            slug += "-family"  # Kaggle allows 50 characters
    refit = slug.replace("-reasons-", "-refit-")
    if args.job == "reasons":
        fix = json.loads((ROOT / "reports" / "age_fix.json").read_text(encoding="utf-8"))
        values["rate"] = rate_used(fix, "without_age_and_family")
    shown = subprocess.run(
        ["kaggle", "config", "view"], capture_output=True, text=True, check=True
    ).stdout
    found = re.search(r"username: (\S+)", shown)
    if found is None:
        raise SystemExit("sign in to the kaggle command first")
    out = HERE / "out" / slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(script(args.job, values), encoding="utf-8")
    gpu = args.device == "cuda"
    sources = [TABLES] if args.job in ("practice", "refit", "reasons") else []
    if args.job == "reasons":
        sources.append(refit)
    meta = {
        "id": f"{found.group(1)}/{slug}",
        "title": slug.replace("-", " ").capitalize(),
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_internet": True,
        "competition_sources": ["home-credit-default-risk"],
        "kernel_sources": [f"{found.group(1)}/{name}" for name in sources],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if args.dry_run:
        print("written, not sent")
        return
    push = ["kaggle", "kernels", "push", "-p", str(out)]
    subprocess.run([*push, "--accelerator", "NvidiaTeslaT4"] if gpu else push, check=True)


if __name__ == "__main__":
    main()
