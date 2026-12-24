"""Verify the published artifact snapshot without installing ML dependencies."""
import hashlib
import json
from pathlib import Path

MANIFEST = Path("artifacts.sha256.json")


def checksum(path):
    # Git can change text line endings on checkout.
    if path.suffix in {".csv", ".json", ".yaml", ".md", ".txt"}:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))
    failures = []
    for name, sha in expected.items():
        path = Path(name)
        if not path.is_file() or checksum(path) != sha:
            failures.append(name)
    if failures:
        raise SystemExit("Missing or changed files. Check git status and git lfs pull.\n"
                         + "\n".join(failures))
    print(f"Verified {len(expected)} published artifacts and configuration files.")


if __name__ == "__main__":
    main()
