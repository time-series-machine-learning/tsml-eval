"""Download the MONSTER files listed in monster_files.csv and check their hashes.

python monster_download.py <folder> [--only WISDM ...] [--workers 4] [--check]

Standard library only. Files go to <folder>/<dataset>/. A finished file is skipped, an
interrupted one resumes, and nothing gets its final name until its hash matches. --check
only checks the files on disk.
"""

import argparse
import csv
import hashlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOST = "https://huggingface.co/datasets/monster-monash"
BLOCK = 1 << 22


def matches(path, row):
    """Whether a file has the listed size and hash."""
    size = int(row["bytes"])
    if not path.is_file() or path.stat().st_size != size:
        return False
    if row["hash_type"] == "sha256":
        digest = hashlib.sha256()
    else:
        digest = hashlib.sha1(b"blob %d\0" % size)
    with open(path, "rb") as f:
        while block := f.read(BLOCK):
            digest.update(block)
    return digest.hexdigest() == row["hash"]


def fetch(row, folder, host=HOST, tries=5):
    """Download one file unless it is already there."""
    path = Path(folder, row["dataset"], row["path"])
    if matches(path, row):
        return "present"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    url = f"{host}/{row['dataset']}/resolve/{row['revision']}/{row['path']}"
    error = "hash does not match"
    for _ in range(tries):
        have = part.stat().st_size if part.exists() else 0
        if have > int(row["bytes"]):
            part.unlink()
            have = 0
        try:
            if have < int(row["bytes"]):
                headers = {"User-Agent": "python"}
                if have:
                    headers["Range"] = f"bytes={have}-"
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=60) as r:
                    with open(part, "ab" if r.status == 206 else "wb") as f:
                        while block := r.read(BLOCK):
                            f.write(block)
        except OSError as e:
            error = str(e)
            continue
        if matches(part, row):
            part.replace(path)
            return "downloaded"
        if part.stat().st_size >= int(row["bytes"]):
            part.unlink()
    return f"FAILED: {error}"


def main():
    """Download or check the listed files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with open(Path(__file__).with_name("monster_files.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    if args.only:
        unknown = set(args.only) - {r["dataset"] for r in rows}
        if unknown:
            sys.exit(f"Not in the list: {sorted(unknown)}")
        rows = [r for r in rows if r["dataset"] in args.only]

    def job(row):
        if args.check:
            ok = matches(Path(args.folder, row["dataset"], row["path"]), row)
            result = "ok" if ok else "FAILED: missing or different"
        else:
            result = fetch(row, args.folder)
        print(row["dataset"], row["path"], result, flush=True)
        return result

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(job, rows))
    failed = sum(r.startswith("FAILED") for r in results)
    size = sum(int(r["bytes"]) for r in rows) / 1e9
    print(f"{len(rows)} files, {size:.1f} GB, {failed} failed")
    sys.exit(failed > 0)


if __name__ == "__main__":
    main()
