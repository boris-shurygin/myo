"""Read Emil's shipped Houdini scene as data, without importing or cooking it.

This inventories saved node definitions, wiring, raw parameters and embedded
paint/groom geometry. It does not evaluate expressions, load HDAs or simulate.
Source contents and reports belong in ignored data/.cache, never in git.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import posixpath
import re
import zipfile


HIP_MEMBER = "ArtSource/simRoot/Mio_muscle_setup.hip"
PARAMETER = re.compile(
    r"^(\w+)[ \t]+\[[^\r\n]*\][ \t]*\([ \t]*(.*?)[ \t]*\)[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_odc(data: bytes) -> dict[str, bytes]:
    """Houdini's ASCII old-portable cpio: 76-byte headers, no padding."""
    entries: dict[str, bytes] = {}
    offset = 0
    while offset + 76 <= len(data):
        header = data[offset : offset + 76]
        if header[:6] != b"070707":
            raise ValueError(f"Unsupported HIP archive header at {offset}")
        name_size = int(header[59:65], 8)
        size = int(header[65:76], 8)
        start = offset + 76
        end = start + name_size
        if name_size < 1 or end + size > len(data):
            raise ValueError(f"Truncated HIP entry at {offset}")
        if data[end - 1] != 0:
            raise ValueError("HIP entry name is not NUL terminated")
        name = data[start : end - 1].decode("utf-8")
        if name == "TRAILER!!!":
            return entries
        if name in entries:
            raise ValueError(f"Duplicate HIP entry: {name}")
        entries[name] = data[end : end + size]
        offset = end + size
    raise ValueError("No cpio trailer in HIP")


def summarize_value(raw: str) -> str | dict:
    if not raw.startswith("geometry:"):
        return raw
    blob = base64.b64decode(raw[len("geometry:") :], validate=True)
    # Metadata is evidence about saved payloads, not an evaluated geometry audit.
    strings = re.findall(rb"[\x20-\x7e\n\r\t]{16,}", blob)
    metadata = [
        s.decode("ascii")[:1800]
        for s in strings
        if any(
            word in s
            for word in (
                b"point attributes:", b"primitive attributes:", b"Tetrahedrons",
                b"Houdini ", b"matt.stoneham",
            )
        )
    ]
    return {
        "encoding": "saved_geometry_base64",
        "bytes": len(blob),
        "sha256": sha256(blob),
        "header_hex": blob[:9].hex(),
        "printable_metadata": metadata,
        "geometry_evaluated": False,
    }


def build_report(archive: Path) -> dict:
    with zipfile.ZipFile(archive) as source:
        inventory = [
            {"name": i.filename, "bytes": i.file_size, "crc32": f"{i.CRC:08x}"}
            for i in source.infolist()
        ]
        hip_data = source.read(HIP_MEMBER)  # ZipFile also verifies its CRC.
        instructions = source.read("ArtSource/simRoot/info.txt").decode("utf-8")
    entries = read_odc(hip_data)
    nodes = {}
    for name, definition in entries.items():
        if not name.endswith(".def"):
            continue
        node = name[:-4]
        text = definition.decode("utf-8", errors="replace")
        init = entries.get(node + ".init", b"").decode("utf-8", errors="replace")
        node_type = re.search(r"^type\s*=\s*(.+)", init, re.MULTILINE)
        parms = entries.get(node + ".parm", b"").decode("utf-8", errors="replace")
        parameters = {m[1]: summarize_value(m[2].strip()) for m in PARAMETER.finditer(parms)}
        declared = re.findall(r"^(\w+)[ \t]+\[", parms, re.MULTILINE)
        if set(declared) != set(parameters):
            raise ValueError(f"Incomplete raw parameter parsing for {node}")
        wires = []
        block = re.search(r"^inputs\s*\{(.*?)\n\}", text, re.MULTILINE | re.DOTALL)
        if block:
            for slot, relative, output in re.findall(
                r"^\s*(\d+)\s+(\S+)\s+(\d+)\s+\d+", block[1], re.MULTILINE
            ):
                wires.append({
                    "input": int(slot), "source_output": int(output),
                    "source": posixpath.normpath(posixpath.join(posixpath.dirname(node), relative)),
                })
        refs = []
        for key, value in parameters.items():
            if re.fullmatch(r"objpath\d+", key) and isinstance(value, str):
                reference = value.strip('"')
                if reference and not any(c in reference for c in "`$*"):
                    refs.append({
                        "parameter": key,
                        "source": reference.lstrip("/") if reference.startswith("/") else
                        posixpath.normpath(posixpath.join(node, reference)),
                    })
        nodes[node] = {
            "type": node_type[1].strip() if node_type else None,
            "bypass": bool(re.search(r"\bbypass on\b", text)),
            "inputs": wires,
            "object_references": refs,
            "raw_parameters": parameters,
            "saved_geometry_delta_bytes": len(entries.get(node + ".gdelta", b"")),
            "saved_channels": entries.get(node + ".chn", b"").decode("utf-8", errors="replace"),
        }

    def dependencies(root: str, *, literal_switches: bool = False) -> list[str]:
        # All wired branches, not proof of evaluated runtime reachability.
        seen: set[str] = set()
        pending = [root]
        while pending:
            node = pending.pop()
            if node in seen or node not in nodes:
                continue
            seen.add(node)
            wires = nodes[node]["inputs"]
            if literal_switches and nodes[node]["type"] == "switch":
                selection = nodes[node]["raw_parameters"].get("input", "")
                if isinstance(selection, str) and selection.isdigit():
                    wires = [i for i in wires if i["input"] == int(selection)]
            pending.extend(i["source"] for i in wires)
            pending.extend(i["source"] for i in nodes[node]["object_references"])
        return sorted(seen)

    counts = Counter(n["type"] for n in nodes.values() if n["type"])
    roots = [
        "obj/sim/musclesolvervellum", "obj/sim/tissuesolvervellum1",
        "obj/sim/REST_MUSCLE_CACHE", "obj/sim/REST_TISSUE_CACHE",
        "obj/sim/OUT_REST_SOLID_BONES", "obj/sim/OUT_ANIM_SOLID_BONES",
    ]
    with archive.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "schema": "myo.emil.artsource.static-audit.v1",
        "archive": str(archive.resolve()), "archive_sha256": archive_hash,
        "hip_member": HIP_MEMBER, "hip_sha256": sha256(hip_data),
        "hip_bytes": len(hip_data), "cpio_entries": len(entries),
        "node_count": len(nodes), "typed_node_counts": dict(sorted(counts.items())),
        "instructions": instructions, "zip_inventory": inventory,
        "parameter_evaluation_performed": False, "houdini_launched": False,
        "solver_launched": False, "geometry_quality_accepted": False,
        "dependency_scope": "all_saved_wires_and_literal_object_merges; switches/expressions/HDAs_not_evaluated",
        "wired_dependencies": {root: dependencies(root) for root in roots},
        "literal_switch_dependencies": {
            root: dependencies(root, literal_switches=True) for root in roots
        },
        "nodes": nodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/epic/MLDeformerSample/Content/ArtSource.zip"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.archive)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "report": str(args.output), "hip_sha256": report["hip_sha256"],
        "cpio_entries": report["cpio_entries"], "nodes": report["node_count"],
        "houdini_launched": False, "solver_launched": False,
    }, indent=2))


if __name__ == "__main__":
    main()
