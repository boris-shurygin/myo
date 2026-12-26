"""Reject partially published or incompatible external solver states."""

import importlib.util
from pathlib import Path
import struct

import pytest

SPEC = importlib.util.spec_from_file_location('rlmuscle_stream', Path(__file__).parents[1]/'scripts/rlmuscle_stream.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_latest_complete_state(tmp_path):
    writer = MODULE.StateStream(tmp_path/'state.bin', 2, create=True)
    reader = MODULE.StateStream(tmp_path/'state.bin', 2)
    payload = struct.pack('<6f', 1, 2, 3, 4, 5, 6)
    try:
        assert MODULE.HEADER.size == 64
        assert reader.read() is None
        writer.publish(payload, step=4, activation=.4, solve_ms=20, min_j=.7, inverted=0,bone_frame=40)
        state = reader.read()
        assert state['payload'] == payload and state['step'] == 4
        assert state['activation'] == pytest.approx(.4)
        assert state['bone_frame'] == 40
        assert reader.read(state['sequence']) is None
        struct.pack_into('<Q', writer.mapping, 8, 3)
        assert reader.read() is None  # In-progress writer, not a displayable state.
        struct.pack_into('<Q', writer.mapping, 8, 4)
        writer.mapping[64] ^= 1
        assert reader.read() is None  # Even sequence alone does not validate payload.
        with pytest.raises(ValueError):
            writer.publish(b'bad', step=5, activation=0, solve_ms=1, min_j=1, inverted=0)
    finally:
        reader.close(); writer.close()
