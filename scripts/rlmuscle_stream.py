"""Local, versioned latest-state transport shared by Warp and UE Python."""

import json
import mmap
from pathlib import Path
import struct
import time
import zlib

HEADER = struct.Struct('<8sQIIQffd fIII'.replace(' ', ''))
MAGIC = b'MYORLM01'


def read_json(path):
    """Retry Windows sharing conflicts with an atomically replaced live file."""
    for attempt in range(10):
        try:return json.loads(Path(path).read_text(encoding='utf-8'))
        except (PermissionError,FileNotFoundError,json.JSONDecodeError):
            if attempt==9:raise
            time.sleep(.005)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    for attempt in range(10):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.005)


class StateStream:
    def __init__(self, path, vertices, *, create=False):
        self.vertices = vertices
        self.size = HEADER.size + vertices * 12
        if create:
            with open(path, 'wb') as stream:
                stream.truncate(self.size)
        self.file = open(path, 'r+b')
        if self.file.seek(0, 2) != self.size:
            raise ValueError('Stream topology/size mismatch')
        self.mapping = mmap.mmap(self.file.fileno(), self.size)
        self.sequence = 0

    def publish(self, payload, *, step, activation, solve_ms, min_j, inverted, bone_frame=1):
        if len(payload) != self.vertices * 12:
            raise ValueError('Particle count changed')
        self.sequence += 2
        struct.pack_into('<Q', self.mapping, 8, self.sequence - 1)
        self.mapping[HEADER.size:] = payload
        header = HEADER.pack(MAGIC, self.sequence - 1, self.vertices, len(payload), step,
                             activation, solve_ms, time.time(), min_j, inverted, zlib.crc32(payload), bone_frame)
        self.mapping[:HEADER.size] = header
        struct.pack_into('<Q', self.mapping, 8, self.sequence)

    def read(self, after=0):
        first = self.mapping[:HEADER.size]
        values = HEADER.unpack(first)
        magic, sequence, vertices, size, step, activation, solve_ms, stamp, min_j, inverted, crc, bone_frame = values
        if magic != MAGIC or sequence % 2 or sequence <= after:
            return None
        if vertices != self.vertices or size != self.vertices * 12:
            raise ValueError('Incompatible stream topology')
        payload = self.mapping[HEADER.size:]
        if first != self.mapping[:HEADER.size] or zlib.crc32(payload) != crc:
            return None
        return dict(sequence=sequence, step=step, activation=activation, solve_ms=solve_ms,
                    timestamp=stamp, min_j=min_j, inverted=inverted, payload=payload, bone_frame=bone_frame)

    def close(self):
        self.mapping.close()
        self.file.close()
