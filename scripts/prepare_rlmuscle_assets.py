"""Verify and unpack the pinned public humanV2 ZIP into the isolated source copy."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[1] / "data/rlmuscle-experiment"


def main():
    metadata = json.loads((ROOT / "source-metadata.json").read_text(encoding="utf-8-sig"))
    entries = metadata["human_assets"]
    if isinstance(entries, dict):
        entries = entries["value"]
    expected = next(value for value in entries if value["path"] == "humanV2/model.zip")
    archive_path = ROOT / "humanV2-model.zip"
    if archive_path.stat().st_size != expected["size"]:
        raise RuntimeError("The human asset download is incomplete")
    with archive_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected["lfs"]["oid"]:
        raise RuntimeError("Human asset SHA256 differs from pinned Hugging Face LFS metadata")
    target = ROOT / ("source-" + metadata["source_commit"][:12]) / "data/humanV2"
    target = target.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        inventory = [dict(path=item.filename, bytes=item.file_size, crc32=f"{item.CRC:08x}")
                     for item in archive.infolist() if not item.is_dir()]
        needed = sum(item["bytes"] for item in inventory)
        if shutil.disk_usage(target).free < needed + 10 * 1024**3:
            raise RuntimeError("Insufficient disk reserve for human asset extraction")
        for index, member in enumerate(archive.infolist()):
            if member.is_dir():
                continue
            path = (target / member.filename).resolve()
            if not path.is_relative_to(target):
                raise RuntimeError("Unsafe archive path")
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, path.open("wb") as destination:
                shutil.copyfileobj(source, destination, length=1024**2)
            if index % 50 == 0:
                print(json.dumps(dict(extracted=index + 1, total=len(inventory), path=member.filename)), flush=True)
    result = dict(archive_sha256=digest, asset_commit=metadata["asset_commit"],
                  target=str(target), uncompressed_bytes=needed, files=inventory,
                  source_solver_modified=False, redistribution_license_established=False)
    (ROOT / "asset-inventory.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(dict(verified=True, files=len(inventory), uncompressed_bytes=needed)), flush=True)


if __name__ == "__main__":
    main()
