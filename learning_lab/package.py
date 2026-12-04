"""Build a source-only ZIP for upload through Cursor. No .git/env/results/secrets."""
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "release" / "flow-matching-lab.zip"
ALLOWED_TOP = {"learning_lab", "docs", "flow_matching", "examples"}
ALLOWED_ROOT = {"README.md", "README_实验入口.md", "LICENSE", "setup.py", "environment.yml"}
EXCLUDED = {"__pycache__", ".cache", ".venv", ".tools", "runs", ".git", ".env"}
def build():
    candidates = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT).decode("utf-8").split("\0")
    manifest, selected = {}, []
    for name in sorted(set(candidates)):
        if not name:
            continue
        path = Path(name)
        if path.parts[0] not in ALLOWED_TOP and name not in ALLOWED_ROOT:
            continue
        if any(part in EXCLUDED for part in path.parts) or path.suffix in {".pyc", ".pt", ".exe"}:
            continue
        source = ROOT / path
        if not source.is_file() or source.is_symlink():
            continue
        # Do not follow junctions outside the formal project.
        if not source.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Package path escapes project: " + name)
        manifest[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        selected.append((name, source))
    DEST.parent.mkdir(exist_ok=True)
    temp = DEST.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, source in selected:
            archive.write(source, "flow-matching-lab/" + name)
        archive.writestr("flow-matching-lab/source-manifest.json", json.dumps(manifest, indent=2))
    temp.replace(DEST)
    digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
    DEST.with_suffix(".zip.sha256").write_text(digest + "  " + DEST.name + "\n", encoding="ascii")
    print(str(DEST))
    print("files=%d sha256=%s" % (len(selected), digest))
if __name__ == "__main__":
    build()
