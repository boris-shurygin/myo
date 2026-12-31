"""Opt-in ADS02 noise schedule; the source-pinned ADS01 runtime is unchanged."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import hashlib
from pathlib import Path
from types import SimpleNamespace

from . import vertical_direct_acceleration as parent

DirectEnv = parent.DirectEnv
evaluate = parent.evaluate
skills, contexts, target = parent.skills, parent.contexts, parent.target
DT, PREP, SCALE = parent.DT, parent.PREP, parent.SCALE
native, short = parent.native, parent.short
SCHEMA = 'myo.direct_acceleration_style.narrow.v1'
PROTOCOL = copy.deepcopy(parent.PROTOCOL)
PHASES = copy.deepcopy(parent.baseline.PHASES)
PHASES.update(discovery=(3e-4,729.),consolidation=(3e-5,729.))
PROTOCOL.update(study='ACC-DIRECT-STYLE-NOISE-02',version='1.0',run_id='ADS02',phases=PHASES,
    changed_factor='Beta concentration in native discovery/consolidation only:1/81 ->729/729')
baseline = SimpleNamespace(PHASES=PHASES,Monitor=parent.baseline.Monitor,
    verify_training_configuration=parent.baseline.verify_training_configuration)
_parent_contract = parent.contract


def make_model(predictor, identity, **kwargs):
    model,env = parent.make_model(predictor,identity,**kwargs)
    model.concentration = 729.
    model.install_exploration()
    model.initialization['initial_noise_multiplier'] = 729.
    return model,env


def contract(identity):
    result = _parent_contract(identity)
    result.update(schema=SCHEMA,protocol=PROTOCOL)
    root = Path(__file__).parents[2]
    for path in (Path(__file__),root/'scripts/train_direct_acceleration_narrow.py'):
        result['sources'][str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


@contextmanager
def _serialization_contract():
    # The historical serializer accepts its module-level factory. Restrict the
    # override to this synchronous call and restore it even after a load error.
    before = parent.contract
    parent.contract = contract
    try:
        yield
    finally:
        parent.contract = before


def save(model, env, path):
    with _serialization_contract():
        parent.save(model,env,path)


def load(path, *, resume=False):
    with _serialization_contract():
        return parent.load(path,resume=resume)
