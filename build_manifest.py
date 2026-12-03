"""Regenerate the immutable release manifest after intentional packaging changes."""
from pathlib import Path
import hashlib
import json


ROOT = Path(__file__).resolve().parent
EXCLUDED = {"MANIFEST.sha256.json"}


def main():
    manifest = {}
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if (
            not path.is_file()
            or relative.parts[:2] == ("results", "reproduced")
            or "__pycache__" in relative.parts
            or path.suffix == ".pyc"
        ):
            continue
        if str(relative).replace("\\", "/") in EXCLUDED:
            continue
        manifest[str(relative).replace("\\", "/")] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (ROOT / "MANIFEST.sha256.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(manifest)} entries.")


if __name__ == "__main__":
    main()
