"""Check the archive and optionally create a private, self-contained source layout."""
import argparse
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "panel-ablation-plan"
OLD_REGISTRY = '''

def check_inputs():
    """The original pilot registry belongs to a separate data collection."""
    raise RuntimeError("The original pilot registry is outside the full-grid archive.")
'''
OLD_TRANSFER = '''"""Import for warm_classical's unused historical pilot driver."""

def __getattr__(name):
    raise AttributeError(f"Historical pilot transfer {name} is outside this archive.")
'''


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Archive version mismatch in {path.name}")
    return data


def sources():
    meta = json.loads((HERE / "provenance.json").read_text())
    plan = json.loads(checked(HERE / "plan-lock.json", meta["plan_sha256"]))
    for relative, digest in meta["public"].items():
        checked(HERE / relative, digest)
    files = {}
    for origin, block in [(HERE, "sha256"), (HERE.parent / "wombat", "reused")]:
        for relative, digest in meta[block].items():
            path = Path(relative)
            if path.parts[0] not in {BASE, "panel-pilot"} or ".." in path.parts or path in files:
                raise ValueError(relative)
            files[path] = checked(origin / path, digest)
    for name, digest in plan["files"].items():
        matches = [path for path in files if path.name == name]
        if len(matches) != 1 or hashlib.sha256(files[matches[0]]).hexdigest() != digest:
            raise ValueError(f"Protocol mismatch in {name}")
    # Obsolete imports in warm_classical.py belong to a separate pilot.
    # Keep the locked solver module byte-identical and refuse any pilot invocation.
    files[Path(BASE, "common.py")] += OLD_REGISTRY.encode()
    files[Path(BASE, "real_transfer.py")] = OLD_TRANSFER.encode()
    for alias in ("env.sh", "recipe_xpu.sh"):
        files[Path(BASE, alias)] = files[Path(BASE, "recipe.sh")]
    for name in ("replicate.py", "test_replicate.py", "provenance.json"):
        files[Path(BASE, name)] = (HERE / name).read_bytes()
    return files, len(plan["files"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="new directory outside the repository")
    parser.add_argument("--verify-locks", type=Path,
                        help="check the private workspace after constructing all three empirical banks")
    opt = parser.parse_args()
    files, n = sources()
    print(f"Verified the {n} prespecified files, archive dependencies and public roster.")
    if opt.verify_locks:
        meta = json.loads((HERE / "provenance.json").read_text())
        data = opt.verify_locks / BASE / "work" / "revision-test"
        checked(data / "plan-lock.json", meta["plan_sha256"])
        for relative, digest in meta["masks_and_provenance"].items():
            checked(data / relative, digest)
        print("Verified all three bank locks and the cohort metadata.")
    if opt.directory:
        root = opt.directory.resolve()
        if root.is_relative_to(HERE.parents[1]):
            parser.error("Choose a new directory outside the repository")
        os.umask(0o077)
        root.mkdir(parents=True, exist_ok=False)
        for path, data in files.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        (root / BASE / "work").mkdir()
        (root / "panel-prior" / "huber100").mkdir(parents=True)
        print(f"Private workspace created at {root}")


if __name__ == "__main__":
    main()
