"""Actor-size intervention over the source-pinned muscle-length PPO baseline."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from . import vertical_length_ppo as baseline
from .vertical_acceleration_window import precise_mlp
from .vertical_direct_acceleration import DirectPPO
from .vertical_motion_ppo import parameter_hash

ROOT, DT, HISTORY = baseline.ROOT, baseline.DT, baseline.HISTORY
ACTOR_SIZE, OBS_SIZE, EPISODE_STEPS = baseline.ACTOR_SIZE, baseline.OBS_SIZE, baseline.EPISODE_STEPS
VerticalMuscles, VerticalConfig = baseline.VerticalMuscles, baseline.VerticalConfig
LengthEnv, evaluate = baseline.LengthEnv, baseline.evaluate
load_dataset, tracking_cost, sha256 = baseline.load_dataset, baseline.tracking_cost, baseline.sha256
record_dataset = baseline.record_dataset
SCHEMA = "myo.vertical_length_size.v1"
PROTOCOL = copy.deepcopy(baseline.PROTOCOL)
PROTOCOL.update(study="MUSCLE-LENGTH-SIZE-01", version="1.0", actor_hidden=[32, 32],
                critic_hidden=[128]*4, intervention="actor size only; exact baseline dataset and critic initialization")


class SmallExtractor(baseline.LengthExtractor):
    def __init__(self):
        super().__init__()
        self.policy_net = precise_mlp(ACTOR_SIZE, (32, 32))
        self.latent_dim_pi = 32


class SmallLengthPolicy(baseline.LengthPolicy):
    def _build_mlp_extractor(self):
        if self.features_dim != OBS_SIZE:
            raise ValueError("Small muscle-length observation contract mismatch")
        self.mlp_extractor = SmallExtractor().to(self.device)


def make_model(dataset, *, n_steps=1024, n_epochs=10):
    model, env = baseline.make_model(dataset, n_steps=n_steps, n_epochs=n_epochs)
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    reference = model.policy
    # Keep fresh critic and rollout RNG exactly matched despite different actor dimensions.
    torch.manual_seed(0)
    policy = SmallLengthPolicy(model.observation_space, model.action_space,
                               model.lr_schedule, **model.policy_kwargs).to(model.device)
    policy.mlp_extractor.value_net.load_state_dict(reference.mlp_extractor.value_net.state_dict())
    policy.value_net.load_state_dict(reference.value_net.state_dict())
    with torch.no_grad():
        policy.action_net.bias.copy_(reference.action_net.bias)
    model.policy, model.policy_class = policy, SmallLengthPolicy
    model.initialization.update(
        actor_parameters=sum(p.numel() for p in policy.mlp_extractor.policy_net.parameters()),
        actor_parameters_with_head=sum(p.numel() for p in policy.mlp_extractor.policy_net.parameters())
                                   + sum(p.numel() for p in policy.action_net.parameters()),
        critic_parameters_with_head=sum(p.numel() for p in policy.mlp_extractor.value_net.parameters())
                                    + sum(p.numel() for p in policy.value_net.parameters()),
        critic_initialization="exact fresh ML01 seed0, no trained weights",
        actor_hidden=[32, 32], critic_hidden=[128]*4)
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env


def contract(dataset):
    result = copy.deepcopy(baseline.contract(dataset))
    result.update(schema=SCHEMA, protocol=PROTOCOL,
                  architecture="actor 2x32 SiLU; critic 4x128 SiLU; separate weights; native full40")
    for path in (Path(__file__), ROOT/"src/myo/vertical_length_ppo.py",
                 ROOT/"scripts/train_vertical_length_size.py", ROOT/"docs/muscle-length-size-protocol.md"):
        result["sources"][str(path.relative_to(ROOT))] = sha256(path)
    return result


def save(model, env, path):
    path = Path(path)
    vec = model.get_env()
    model.length_contract = contract(env.dataset)
    model.dataset_path = env.dataset
    model.runtime_checkpoint = dict(environment=env.snapshot(), python_rng=random.getstate(),
        numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
        monitor_rewards=copy.deepcopy(vec.envs[0].rewards), seeds=vec._seeds, options=vec._options)
    temporary = path.with_name("."+path.stem+".writing.zip")
    model.save(temporary)
    metadata = dict(contract=model.length_contract, dataset_path=env.dataset,
        trained_steps=model.num_timesteps, checkpoint_sha256=sha256(temporary), policy_sha256=parameter_hash(model.policy))
    sidecar = Path(str(temporary)+".metadata.json")
    sidecar.write_text(json.dumps(metadata, indent=2)+"\n")
    os.replace(temporary, path); os.replace(sidecar, Path(str(path)+".metadata.json"))


def load(path, *, resume=False):
    path = Path(path)
    meta = json.loads(Path(str(path)+".metadata.json").read_text())
    expected = json.loads(json.dumps(contract(meta["dataset_path"])))
    if meta["contract"] != expected or sha256(path) != meta["checkpoint_sha256"]:
        raise ValueError("Small muscle-length checkpoint contract mismatch")
    outer = random.getstate(), np.random.get_state(), torch.get_rng_state()
    env = LengthEnv(meta["dataset_path"])
    model = DirectPPO.load(path, env=env, device="cpu", force_reset=False)
    if model.length_contract != expected or model.num_timesteps != meta["trained_steps"] or parameter_hash(model.policy) != meta["policy_sha256"]:
        raise ValueError("Small muscle-length checkpoint identity mismatch")
    saved = model.runtime_checkpoint
    env.restore(saved["environment"])
    vec = model.get_env()
    vec._seeds, vec._options = saved["seeds"], saved["options"]
    vec.envs[0].needs_reset, vec.envs[0].rewards = env.done, saved["monitor_rewards"]
    model.install_exploration()
    rng = (saved["python_rng"], saved["numpy_rng"], saved["torch_rng"]) if resume else outer
    random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
    return model, env, meta
