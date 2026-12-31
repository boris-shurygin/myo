"""Frozen six-second diagnostic; preserve the one-second ASE acceptance gate."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from myo.vertical_ase import (ASEConfig, ASETrainer, MotionDataset, VerticalConfig,
                            VerticalMuscles, evaluation_panel, excitation,
                            intrinsic_rewards, sha256, sphere)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/ase_repro/reference"))
    parser.add_argument("--checkpoint", default="last")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    root = args.root
    protocol = json.loads((root/"protocol.json").read_text())
    path = root/f"{args.checkpoint}.pt"
    digest = sha256(path)
    trainer_class = ASETrainer
    if protocol["version"] == "1.1":
        from myo.vertical_ase_reference import ReferenceTrainer
        trainer_class = ReferenceTrainer
    data = MotionDataset(protocol["dataset_path"])
    trainer = trainer_class(data, ASEConfig())
    trainer.load(path, protocol["protocol_sha256"])
    expected = json.loads((root/f"{args.checkpoint}_validation.json").read_text())
    if expected["steps"] != trainer.steps:
        raise ValueError("Checkpoint/evaluation mismatch; wait for completed checkpoint writing")
    panel = evaluation_panel(data)
    codes = sphere(16, 64, torch.Generator().manual_seed(6001)).repeat(3, 1)
    starts = np.repeat([-.04, 0., .04], 16)
    plants = [VerticalMuscles(VerticalConfig(variant=4)) for _ in starts]
    history = np.zeros((48, 10, 2), dtype=np.float32)
    for i, plant in enumerate(plants):
        plant.reset(float(starts[i]))
        history[i] = [plant.position, plant.velocity]
    alive = np.ones(48, dtype=bool)
    traces = [[] for _ in plants]
    observations = {name: [] for name in ("startup_0_1s", "middle_1_3s", "late_3_6s")}
    assigned_codes = {name: [] for name in observations}
    physical_steps = 0
    for t in range(300):
        state = torch.as_tensor(np.stack([p.state() for p in plants]))
        mean = trainer.network.action_mean(trainer.observation_moments.normalize(state), codes)
        commands = excitation(mean).numpy()
        for i, plant in enumerate(plants):
            if not alive[i]:
                continue
            physical_steps += 1
            try:
                plant.step(commands[i])
                alive[i] = abs(plant.position) <= .25
            except RuntimeError:
                alive[i] = False
            history[i, 1:] = history[i, :-1].copy()
            history[i, 0] = [plant.position, plant.velocity]
            traces[i].append([float(plant.position), float(plant.velocity)])
        if t >= 9 and alive.any():
            segment = "startup_0_1s" if t < 50 else "middle_1_3s" if t < 150 else "late_3_6s"
            observations[segment].append(torch.as_tensor(history.reshape(48, -1)[alive].copy()))
            assigned_codes[segment].append(codes[alive])
    segments = {}
    for name in observations:
        if not observations[name]:
            segments[name] = {"windows": 0}
            continue
        windows = torch.cat(observations[name])
        labels = torch.cat(assigned_codes[name])
        distance = torch.cdist(windows/panel["scale"], panel["reference"]/panel["scale"])/np.sqrt(20)
        forward, backward = distance.min(1).values, distance.min(0).values
        logits, predicted = [], []
        for batch in windows.split(256):
            logit, code = trainer.network.motion_predictions(trainer.motion_moments.normalize(batch))
            logits.append(logit)
            predicted.append(code)
        logit, predicted = torch.cat(logits), torch.cat(predicted)
        _, style, skill = intrinsic_rewards(logit, predicted, labels)
        segments[name] = {"windows": len(windows), "metric": float(.5*(forward.mean()+backward.mean())),
                          "precision": float((forward <= panel["threshold"]).float().mean()),
                          "coverage": float((backward <= panel["threshold"]).float().mean()),
                          "style_reward_mean": float(style.mean()), "skill_reward_mean": float(skill.mean()),
                          "signed_code_cosine": float((predicted*labels).sum(-1).mean())}
    prefix_exact = all(traces[i][:50] == expected["traces_qv"][i] for i in range(48))
    if not prefix_exact:
        raise AssertionError("One-second physical prefix differs from saved acceptance evaluation")
    if sha256(path) != digest:
        raise AssertionError("Checkpoint changed during read-only probe")
    result = {"steps": trainer.steps, "checkpoint_sha256": digest, "prefix_exact": prefix_exact,
              "physical_diagnostic_steps": physical_steps, "updates": 0, "failures": int((~alive).sum()),
              "segments": segments, "traces_qv": traces,
              "note": "Diagnostic continuation only; no change to best selection, plateau or the one-second acceptance panel."}
    out = root/"report"/f"continuation_{trainer.steps}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: v for k, v in result.items() if k != "traces_qv"}))


if __name__ == "__main__":
    main()
