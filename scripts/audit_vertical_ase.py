"""Read-only ASE discriminator/code audit on previously saved physical traces."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from myo.vertical_ase import (ASEConfig, ASETrainer, MotionDataset,
                            VerticalConfig, VerticalMuscles, evaluation_panel,
                            excitation, intrinsic_rewards, sha256, sphere)


def ranks(x):
    # Average tied ranks, so a constant classifier has no spurious correlation.
    values, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return ((ends-counts+ends-1)/2)[inverse]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/ase_repro/main"))
    parser.add_argument("--checkpoint", default="last")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    root = args.root
    protocol = json.loads((root/"protocol.json").read_text())
    checkpoint = root/f"{args.checkpoint}.pt"
    before = sha256(checkpoint)
    data = MotionDataset(protocol["dataset_path"])
    trainer_class = ASETrainer
    if protocol["version"] == "1.1":
        from myo.vertical_ase_reference import ReferenceTrainer
        trainer_class = ReferenceTrainer
    trainer = trainer_class(data, ASEConfig())
    trainer.load(checkpoint, protocol["protocol_sha256"])
    path = root/f"{args.checkpoint}_validation.json"
    result = json.loads(path.read_text())
    if result["steps"] != trainer.steps:
        raise ValueError("Checkpoint and saved physical evaluation are from different steps")
    histories, labels, alternatives = [], [], []
    codes = torch.tensor(result["codes"])
    for i, trace in enumerate(result["traces_qv"]):
        trace = np.asarray(trace, dtype=np.float32)
        for t in range(data.frames-1, len(trace)):
            histories.append(trace[t-np.arange(data.frames)].ravel())
            labels.append(codes[i % len(codes)])
            alternatives.append(codes[(i+1) % len(codes)])
    histories = torch.as_tensor(np.asarray(histories))
    labels, alternatives = torch.stack(labels), torch.stack(alternatives)
    panel = evaluation_panel(data)
    with torch.no_grad():
        real_logit, _ = trainer.network.motion_predictions(trainer.motion_moments.normalize(panel["reference"]))
        logit, predicted = trainer.network.motion_predictions(trainer.motion_moments.normalize(histories))
        _, real_reward, _ = intrinsic_rewards(real_logit, torch.zeros(len(real_logit), 64), torch.zeros(len(real_logit), 64))
        _, reward, skill = intrinsic_rewards(logit, predicted, labels)
        error = torch.cdist(histories/panel["scale"], panel["reference"]/panel["scale"]).min(1).values/np.sqrt(histories.shape[1])
        signed = (predicted*labels).sum(-1)
        permuted = (predicted*alternatives).sum(-1)
        mean_prediction = predicted.mean(0)
        training_code_mean = trainer.codes.mean(0)
        evaluation_code_mean = codes.mean(0)
        direction = torch.nn.functional.normalize(mean_prediction, dim=0)
        # Compare code influence to the fixed motor noise at a common reset state.
        plant = VerticalMuscles(VerticalConfig(variant=4))
        plant.reset()
        state = torch.as_tensor(plant.state()).repeat(512, 1)
        probes = sphere(512, 64, torch.Generator().manual_seed(6201))
        means = trainer.network.action_mean(trainer.observation_moments.normalize(state), probes)
        commands = excitation(means)
    x, y = ranks(error.numpy()), ranks(reward.numpy())
    correlation = float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else None
    summary = {"steps": trainer.steps, "checkpoint_sha256": before,
               "windows": len(histories), "real_style_reward_mean": float(real_reward.mean()),
               "generated_style_reward_mean": float(reward.mean()),
               "real_positive_accuracy": float((real_logit > 0).float().mean()),
               "generated_negative_accuracy": float((logit < 0).float().mean()),
               "style_reward_quantiles": torch.quantile(reward, torch.tensor([0., .1, .5, .9, 1.])).tolist(),
               "spearman_style_vs_error": correlation,
               "own_code_cosine": float(signed.mean()), "wrong_code_cosine": float(permuted.mean()),
               "predicted_mean_norm": float(predicted.mean(0).norm()),
               "predicted_component_std_mean": float(predicted.std(0).mean()),
               "current_training_code_mean_norm": float(training_code_mean.norm()),
               "prediction_alignment_to_current_training_code_mean": float((direction*torch.nn.functional.normalize(training_code_mean, dim=0)).sum()),
               "prediction_alignment_to_evaluation_code_mean": float((direction*torch.nn.functional.normalize(evaluation_code_mean, dim=0)).sum()),
               "own_code_reward": float(skill.mean()), "wrong_code_reward": float(permuted.clamp_min(0).mean()),
               "code_probe_seed": 6201, "code_probe_count": 512,
               "excitation_mean_over_codes": commands.mean(0).tolist(),
               "excitation_std_over_codes": commands.std(0).tolist(),
               "raw_mean_std_to_policy_noise_ratio": (means.std(0)/np.exp(trainer.config.log_std)).tolist(),
               "updates": 0, "physical_steps": 0,
               "note": "Held-out reference windows and saved mean-policy traces; correlation is diagnostic, not a new loss/gate."}
    if sha256(checkpoint) != before:
        raise AssertionError("Read-only audit changed checkpoint")
    output = root/"report"/f"audit_{args.checkpoint}_{trainer.steps}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
