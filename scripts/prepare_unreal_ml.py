"""Install UE's hash-pinned ML dependencies, resuming the large official Torch wheel."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT = ROOT / ".cache/unreal/User/Intermediate/PipInstall"
WHEELS = ROOT / ".cache/unreal/wheels"
WHEEL = "torch-2.5.1+cu124-cp311-cp311-win_amd64.whl"
URL = "https://download-r2.pytorch.org/whl/cu124/torch-2.5.1%2Bcu124-cp311-cp311-win_amd64.whl"
LENGTH = 2510750521
CHUNK = 16 * 1024 * 1024


def pinned_hashes(requirements):
    for line in requirements.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("torch==2.5.1+cu124 "):
            values = set(re.findall(r"--hash=sha256:([0-9a-f]{64})", line))
            if values:
                return values
    raise RuntimeError("UE requirements do not contain the expected hash-pinned Torch version")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_part(index, folder):
    start = index * CHUNK
    end = min(start + CHUNK, LENGTH) - 1
    expected = end - start + 1
    part = folder / f"{index:04d}.part"
    metadata = part.with_suffix(".json")
    if part.exists() and part.stat().st_size == expected and metadata.exists():
        saved = json.loads(metadata.read_text())
        if saved.get("start") == start and saved.get("end") == end and saved.get("sha256") == checksum(part):
            return expected
    temporary = part.with_suffix(".downloading")
    headers = part.with_suffix(".headers")
    last_error = ""
    for attempt in range(4):
        process = subprocess.run(
            ["curl.exe", "--silent", "--show-error", "--fail", "--location",
             "--connect-timeout", "10", "--max-time", "90", "--range", f"{start}-{end}",
             "--dump-header", str(headers), "--output", str(temporary), URL],
            capture_output=True, text=True,
        )
        ranges = re.findall(r"content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)",
                            headers.read_text(errors="replace") if headers.exists() else "", re.I)
        if (process.returncode == 0 and ranges and
                tuple(map(int, ranges[-1])) == (start, end, LENGTH) and
                temporary.exists() and temporary.stat().st_size == expected):
            digest = checksum(temporary)
            temporary.replace(part)
            metadata.write_text(json.dumps({"start": start, "end": end, "sha256": digest}))
            return expected
        last_error = process.stderr.strip() or "Range header or downloaded size did not match"
        if attempt < 3:
            time.sleep(attempt + 1)
    raise RuntimeError(f"Torch range {start}-{end} failed: {last_error}")


def download(hashes):
    WHEELS.mkdir(parents=True, exist_ok=True)
    wheel = WHEELS / WHEEL
    if wheel.exists() and wheel.stat().st_size == LENGTH:
        digest = checksum(wheel)
        if digest in hashes:
            print("Using verified Torch wheel:", digest, flush=True)
            return wheel, digest
        raise RuntimeError("Existing Torch wheel does not match UE's SHA256 pins")
    folder = WHEELS / (WHEEL + ".parts")
    folder.mkdir(parents=True, exist_ok=True)
    count = (LENGTH + CHUNK - 1) // CHUNK
    started = time.monotonic()
    completed = 0
    last_message = 0.
    progress = WHEELS / "torch-download.json"
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch_part, i, folder) for i in range(count)]
        for future in as_completed(futures):
            completed += future.result()
            elapsed = time.monotonic() - started
            state = {"downloaded_bytes": completed, "total_bytes": LENGTH,
                     "percent": 100 * completed / LENGTH, "elapsed_s": elapsed,
                     "mib_per_s": completed / 1024**2 / max(elapsed, .001), "finished": False}
            temporary_progress = progress.with_suffix(".tmp")
            temporary_progress.write_text(json.dumps(state, indent=2))
            temporary_progress.replace(progress)
            if elapsed - last_message > 15 or completed == LENGTH:
                print(f"Torch {state['percent']:.1f}% | {completed / 1024**2:.0f} MiB | "
                      f"{state['mib_per_s']:.1f} MiB/s", flush=True)
                last_message = elapsed
    assembled = wheel.with_suffix(".assembling")
    with assembled.open("wb") as output:
        for index in range(count):
            with (folder / f"{index:04d}.part").open("rb") as source:
                shutil.copyfileobj(source, output, 1024 * 1024)
    digest = checksum(assembled)
    if assembled.stat().st_size != LENGTH or digest not in hashes:
        raise RuntimeError("Assembled Torch wheel does not match UE's pinned size and SHA256")
    assembled.replace(wheel)
    progress.write_text(json.dumps({"downloaded_bytes": LENGTH, "total_bytes": LENGTH,
                                   "percent": 100., "finished": True, "sha256": digest,
                                   "elapsed_s": time.monotonic() - started}, indent=2))
    print("Verified Torch SHA256:", digest, flush=True)
    return wheel, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    requirements = ENVIRONMENT / "merged_requirements.txt"
    interpreter = ENVIRONMENT / "Scripts/python.exe"
    if not interpreter.exists():
        raise RuntimeError("UE's dedicated Python environment has not been initialized")
    original_requirements_digest = checksum(requirements)
    hashes = pinned_hashes(requirements)
    wheel, digest = download(hashes)
    if args.download_only:
        return
    log_path = WHEELS / "install-ml.log"
    # Seed the verified large local wheels first. This prevents pip from
    # choosing an equal-version remote candidate over --find-links and starting
    # the same stalled multi-gigabyte transfer again. The original UE pin and
    # every approved hash are retained; dependencies follow from the full lock.
    torch_requirement = WHEELS / "offline-requirements.txt"
    requirement_lines = requirements.read_text(encoding="utf-8").splitlines()
    seed_lines = [next(line for line in requirement_lines if line.startswith("torch==2.5.1+cu124 "))]
    scipy = WHEELS / "scipy-1.11.4-cp311-cp311-win_amd64.whl"
    if scipy.exists():
        line = next(line for line in requirement_lines if line.startswith("scipy==1.11.4 "))
        if checksum(scipy) not in re.findall(r"--hash=sha256:([0-9a-f]{64})", line):
            raise RuntimeError("Local SciPy wheel does not match UE's SHA256 pins")
        seed_lines.append(line)
    torch_requirement.write_text("\n".join(seed_lines) + "\n", encoding="utf-8")
    seed_command = [str(interpreter), "-m", "pip", "install", "--disable-pip-version-check",
                    "--no-input", "--no-index", "--no-deps", "--require-hashes",
                    "--find-links", str(WHEELS), "-r", str(torch_requirement)]
    command = [str(interpreter), "-m", "pip", "install", "--disable-pip-version-check",
               "--no-input", "--progress-bar", "off", "--timeout", "30", "--retries", "2",
               "--require-hashes", "--index-url", "https://pypi.org/simple",
               "--extra-index-url", "https://download.pytorch.org/whl/cu124",
               "--find-links", str(WHEELS), "-r", str(requirements)]
    print("Installing all pinned UE requirements; log:", log_path, flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(seed_command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        print(log_path.read_text(encoding="utf-8", errors="replace")[-6000:], flush=True)
        raise RuntimeError("UE dependency installation failed; see " + str(log_path))
    check = subprocess.run([str(interpreter), "-m", "pip", "check"], capture_output=True, text=True)
    if check.returncode:
        raise RuntimeError(check.stdout.strip() or check.stderr.strip())
    native_command = [str(interpreter), "-m", "ue_parse_plugin_reqs", "-vv",
                      str(ENVIRONMENT / "merged_requirements.in"), str(requirements)]
    with log_path.open("a", encoding="utf-8") as log:
        native = subprocess.run(native_command, stdout=log, stderr=subprocess.STDOUT)
    if native.returncode:
        raise RuntimeError("Native UE requirement detection failed; see " + str(log_path))
    remaining = [line for line in requirements.read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.lstrip().startswith("#") and "# [pkg:check]" not in line]
    if remaining:
        raise RuntimeError("Native UE requirement detection still requests package installation")
    report = {"ok": True, "wheel": str(wheel), "torch_sha256": digest,
              "requirements_sha256": original_requirements_digest, "interpreter": str(interpreter),
              "native_pending_packages": len(remaining),
              "pip_check": check.stdout.strip(), "log": str(log_path)}
    (WHEELS / "install-ml.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
