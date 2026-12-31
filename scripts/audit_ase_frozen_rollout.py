"""Audit V/GAE and q on one extra frozen rollout; never update or save weights."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import normalize

from myo.vertical_ase import ASEConfig, ASETrainer, MotionDataset, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/ase_repro/reference"))
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    root = args.root
    protocol = json.loads((root/"protocol.json").read_text())
    checkpoint = root/f"{args.checkpoint}.pt"
    before = sha256(checkpoint)
    trainer_class = ASETrainer
    if protocol["version"] == "1.1":
        from myo.vertical_ase_reference import ReferenceTrainer
        trainer_class = ReferenceTrainer
    trainer = trainer_class(MotionDataset(protocol["dataset_path"]), ASEConfig())
    trainer.load(checkpoint, protocol["protocol_sha256"])
    source_steps, source_updates = trainer.steps, trainer.updates
    batch = trainer.collect()
    value, target = batch["value"], batch["return"]
    delta = batch["reward"]+trainer.config.gamma*batch["next_value"]-value
    variance = target.var(unbiased=False)
    with torch.no_grad():
        _, predicted = trainer.network.motion_predictions(
            trainer.motion_moments.normalize(batch["history"]))
        signed = (predicted*batch["code"]).sum(-1)
        mean_code = batch["code"].mean(0)
        constant = (batch["code"]*normalize(mean_code, dim=0)).sum(-1)
    result = {
        "source_steps": source_steps, "source_updates": source_updates,
        "checkpoint_sha256": before,
        "diagnostic_physical_steps": trainer.steps-source_steps,
        "optimizer_updates": trainer.updates-source_updates,
        "value_mean": float(value.mean()), "gae_target_mean": float(target.mean()),
        "gae_target_std": float(variance.sqrt()),
        "value_rmse_to_gae_target": float((target-value).square().mean().sqrt()),
        "explained_variance_to_gae_target": float(1-(target-value).var(unbiased=False)/variance)
        if variance > 0 else None,
        "td_residual_mean": float(delta.mean()),
        "td_residual_rmse": float(delta.square().mean().sqrt()),
        "q_signed_cosine": float(signed.mean()),
        "q_clipped_reward": float(signed.clamp_min(0).mean()),
        "batch_code_mean_norm": float(mean_code.norm()),
        "constant_decoder_fitted_to_this_batch_reward": float(constant.clamp_min(0).mean()),
        "physical_terminals": int(batch["terminal"].sum()),
        "note": "One continuation from saved training states/RNG, frozen D/q/V/policy. GAE targets bootstrap V: self-consistency diagnostic, not independent Monte Carlo calibration. Constant decoder is fitted to these labels without movement; it is not the trained q."}
    if sha256(checkpoint) != before or result["optimizer_updates"]:
        raise AssertionError("Frozen audit changed training state on disk or updated weights")
    output = root/"report"/f"frozen_{args.checkpoint}_{source_steps}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
