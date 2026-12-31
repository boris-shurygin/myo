"""Fetch/verify the public Epic tutorial archive; retain its asset mount paths."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
URL = "https://d1iv7db44yhgxn.cloudfront.net/post-static-files/Fleshtutorials-ExampleContent.7z"
SHA256 = "bb812c477773ff438c0f33ca3c1974036b1347c2dc18c73102f05cf937dd7d91"
TUTORIAL = "https://dev.epicgames.com/community/learning/tutorials/RZwB/unreal-engine-chaos-flesh-muscle-simulation-tutorial-5-6"
RELATIVE = Path("ExampleContent/5_5_ChaosFlesh/Characters/Emil")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download the pinned public tutorial archive if absent")
    args = parser.parse_args()
    directory = ROOT / "data/epic/emil"
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "Fleshtutorials-ExampleContent.7z"
    if not archive.exists():
        if not args.download:
            parser.error("Archive missing; use --download to fetch Epic's public tutorial")
        partial = archive.with_suffix(".7z.partial")
        urllib.request.urlretrieve(URL, partial)
        if hashlib.file_digest(partial.open("rb"), "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected Epic tutorial archive; inspect the new upstream before importing")
        partial.replace(archive)
    if hashlib.file_digest(archive.open("rb"), "sha256").hexdigest() != SHA256:
        raise ValueError("Epic tutorial archive checksum mismatch")
    extracted = directory / "source"
    if not (extracted / RELATIVE).is_dir():
        extracted.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar.exe", "-xf", str(archive), "-C", str(extracted)], check=True)
    target = ROOT / "integrations/unreal/MyoD1/Content" / RELATIVE
    records = []
    for source in sorted((extracted / RELATIVE).rglob("*.uasset")):
        relative = source.relative_to(extracted / RELATIVE)
        destination = target / relative
        digest = hashlib.file_digest(source.open("rb"), "sha256").hexdigest()
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        records.append({"source_file": relative.as_posix(), "sha256": digest,
                        "unreal_mount": "/Game/" + (RELATIVE / relative).with_suffix("").as_posix()})
    manifest = {"archive_url": URL, "archive_sha256": SHA256, "tutorial_url": TUTORIAL,
                "publisher": "Epic Games", "author": "Yushan Han", "assets": records,
                "license_note": "Epic-provided UE tutorial example content. No standalone license file in archive; "
                                "used locally following the tutorial. No open license or permission to redistribute "
                                "source anatomy is asserted. Source and derived anatomy remain ignored."}
    (directory / "provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"verified_archive_sha256": SHA256, "emil_assets": len(records), "content": str(target)}, indent=2))


if __name__ == "__main__":
    main()
