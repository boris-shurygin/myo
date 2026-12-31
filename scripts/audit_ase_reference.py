"""Compare independent local equations with pure methods from pinned ASE source.

Parses selected methods only: never imports Isaac Gym, rl_games or upstream code.
Downloaded NVIDIA reference stays under ignored data/ase_reference.
"""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from myo.vertical_ase import (ASEConfig, ASENetwork, diversity_loss, gae,
                            intrinsic_rewards, sha256)
from myo.vertical_ase_reference import ReferenceMoments, ReferenceRing, reference_advantage


def method(path, class_name, name):
    tree = ast.parse(Path(path).read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    definition = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {"torch": torch, "np": np}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def main():
    root = Path("data/ase_reference")
    manifest = json.loads((root/"manifest.json").read_text())
    for name, metadata in manifest["files"].items():
        assert sha256(root/name) == metadata["sha256"]
    a = root/"ase/learning/ase_agent.py"
    d = root/"ase/learning/amp_agent.py"
    common = root/"ase/learning/common_agent.py"
    torch.manual_seed(991)
    code = torch.nn.functional.normalize(torch.randn(32, 64), dim=-1)
    predicted = torch.nn.functional.normalize(torch.randn(32, 64), dim=-1)
    logits = torch.linspace(-20, 20, 32)
    local, style, skill = intrinsic_rewards(logits, predicted, code)
    upstream_style = method(d, "AMPAgent", "_calc_disc_rewards")(
        SimpleNamespace(_eval_disc=lambda x: logits, _disc_reward_scale=2., ppo_device="cpu"), logits)
    upstream_skill = method(a, "ASEAgent", "_calc_enc_rewards")(
        SimpleNamespace(_eval_enc=lambda x: predicted, _enc_reward_scale=1.,
                        _calc_enc_error=lambda x, z: -(x*z).sum(-1)), predicted, code)
    torch.testing.assert_close(style, upstream_style, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(skill, upstream_skill)
    torch.testing.assert_close(local, .5*(upstream_style+upstream_skill), atol=1e-4, rtol=2e-4)
    other = torch.nn.functional.normalize(torch.randn(32, 64), dim=-1)
    first, second = torch.randn(32, 2), torch.randn(32, 2)
    upstream_div = method(a, "ASEAgent", "_diversity_loss")(
        SimpleNamespace(model=SimpleNamespace(a2c_network=SimpleNamespace(is_continuous=True)),
                        _sample_latents=lambda n: other, _eval_actor=lambda **kwargs: (second, None),
                        _amp_diversity_tar=1.), torch.randn(32, 10), first, code)
    torch.testing.assert_close(diversity_loss(first, second, code, other), upstream_div)
    c = ASEConfig()
    rewards, values, next_values = (torch.randn(32, 4) for _ in range(3))
    dones = torch.rand(32, 4) > .85
    upstream_adv = method(common, "CommonAgent", "discount_values")(
        SimpleNamespace(horizon_length=32, gamma=.99, tau=.95), dones.float(),
        values[..., None], rewards[..., None], next_values[..., None]).squeeze(-1)
    torch.testing.assert_close(gae(rewards, values, next_values, dones, c)[0], upstream_adv)
    # Full paper/config dimensions, including the style network and shared D/q trunk.
    network = ASENetwork(c)
    raw_real = torch.randn(32, 20, requires_grad=True)
    positive, _ = network.motion_predictions(raw_real)
    negative, _ = network.motion_predictions(torch.randn(64, 20))
    bce = .5*(torch.nn.functional.softplus(-positive).mean()+torch.nn.functional.softplus(negative).mean())
    gradient = torch.autograd.grad(positive.sum(), raw_real, create_graph=True, retain_graph=True)[0]
    weights = torch.cat([layer.weight.flatten() for layer in network.motion.modules() if isinstance(layer, torch.nn.Linear)]
                        + [network.discriminator.weight.flatten()])
    local_loss = bce+5*gradient.square().sum(-1).mean()+.01*network.discriminator.weight.square().sum()+1e-4*weights.square().sum()
    upstream_loss = method(d, "AMPAgent", "_disc_loss")(
        SimpleNamespace(_disc_loss_neg=lambda x: torch.nn.functional.softplus(x).mean(),
                        _disc_loss_pos=lambda x: torch.nn.functional.softplus(-x).mean(),
                        _disc_logit_reg=.01, _disc_grad_penalty=5., _disc_weight_decay=1e-4,
                        model=SimpleNamespace(a2c_network=SimpleNamespace(
                            get_disc_logit_weights=lambda: network.discriminator.weight.flatten(),
                            get_disc_weights=lambda: [weights])),
                        _compute_disc_acc=lambda neg, pos: ((neg < 0).float().mean(), (pos > 0).float().mean())),
        negative, positive, raw_real)["disc_loss"]
    torch.testing.assert_close(local_loss, upstream_loss)
    dependency = root/"rl_games_1_1_4"
    dependency_manifest = json.loads((dependency/"manifest.json").read_text())
    for name, digest in dependency_manifest["files"].items():
        assert sha256(dependency/Path(name).name) == digest
    definition = next(node for node in ast.parse((dependency/"running_mean_std.py").read_text()).body
                      if isinstance(node, ast.ClassDef) and node.name == "RunningMeanStd")
    namespace = {"torch": torch, "nn": torch.nn, "np": np}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), "pinned_running_mean_std", "exec"), namespace)
    upstream_rms = namespace["RunningMeanStd"]((3,))
    local_rms = ReferenceMoments(3)
    for n in (32, 128, 32, 128):
        batch = torch.randn(n, 3)*.07+.02
        expected = upstream_rms(batch)
        local_rms.update(batch)
        torch.testing.assert_close(local_rms.normalize(batch), expected, atol=0, rtol=0)
        torch.testing.assert_close(local_rms.mean, upstream_rms.running_mean, atol=0, rtol=0)
        torch.testing.assert_close(local_rms.var, upstream_rms.running_var, atol=0, rtol=0)
    upstream_rms.eval()
    extreme = torch.tensor([[-100., 0., 100.], [100., 0., -100.]])
    torch.testing.assert_close(local_rms.normalize(extreme), upstream_rms(extreme), atol=0, rtol=0)
    torch.testing.assert_close(local_rms.denormalize(extreme), upstream_rms(extreme, True), atol=0, rtol=0)
    definition = next(node for node in ast.parse((dependency/"torch_ext.py").read_text()).body
                      if isinstance(node, ast.FunctionDef) and node.name == "normalization_with_masks")
    exec(compile(ast.Module(body=[definition], type_ignores=[]), "pinned_masked_advantage", "exec"), namespace)
    advantage = torch.randn(128)
    mask = (torch.rand(128) > .1).float()
    torch.testing.assert_close(reference_advantage(advantage, mask), namespace["normalization_with_masks"](advantage, mask), atol=0, rtol=0)
    definition = next(node for node in ast.parse((root/"ase/learning/replay_buffer.py").read_text()).body
                      if isinstance(node, ast.ClassDef))
    exec(compile(ast.Module(body=[definition], type_ignores=[]), "pinned_replay", "exec"), namespace)
    torch.manual_seed(17)
    upstream_replay = namespace["ReplayBuffer"](32, "cpu")
    generator = torch.Generator().manual_seed(17)
    local_replay = ReferenceRing(32, 2, generator)
    for block in range(4):
        data = torch.arange(block*32, (block+1)*32).float().reshape(16, 2)
        upstream_replay.store({"amp_obs": data})
        local_replay.add(data)
        for _ in range(3):
            torch.testing.assert_close(local_replay.sample(12, generator), upstream_replay.sample(12)["amp_obs"], atol=0, rtol=0)
    result = {"upstream_commit": manifest["commit"], "reference_file_hashes_checked": len(manifest["files"]),
              "reward_max_abs_difference": float((style-upstream_style).abs().max()),
              "skill_reward_exact": bool(torch.equal(skill, upstream_skill)),
              "diversity_matches": True, "gae_matches": True, "discriminator_full_loss_matches": True,
              "rl_games_version": "1.1.4", "running_moments_exact": True,
              "value_clamp_exact": True, "masked_advantage_exact": True, "replay_sample_sequence_exact": True,
              "parameters": sum(p.numel() for p in network.parameters()),
              "latent_dim": c.latent_dim, "actor_critic_motion_units": list(c.units),
              "style_units": list(c.style_units), "source_sha256": sha256(__file__)}
    output = Path("runs/ase_repro/reference_audit.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
