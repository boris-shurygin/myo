"""Measure the saved Global Neural Morph networks against their native targets.

This reads completed checkpoints; it neither runs nor modifies Unreal/MuJoCo.
Errors are pre-skinning displacement errors, not a collision/anatomy verdict.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


PROJECT = Path(__file__).resolve().parents[1]
CHECKPOINTS = {
    "Muscles": "20261129T070906Z",
    "Fat": "20261129T072837Z",
    "Skin": "20261129T071402Z",
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def statistics(errors):
    return {
        "rms_cm": float(np.sqrt(np.mean(errors.astype(np.float64) ** 2))),
        "p95_cm": float(np.percentile(errors, 95)),
        "max_cm": float(errors.max()),
    }


def audit(directory):
    manifest = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
    config = manifest["configuration"]
    if config["model_mode"] != 1 or config["num_hidden_layers"] != 2:
        raise ValueError("This audit evaluates the checked three-layer Global ELU architecture")
    for name in ("inputs.npy", "network-state.pt", "outputs.bin"):
        if digest(directory / name) != manifest["files"][name]["sha256"]:
            raise ValueError("Checkpoint file changed: " + str(directory / name))
    saved = torch.load(directory / "network-state.pt", map_location="cpu", weights_only=True)
    inputs = np.load(directory / "inputs.npy", allow_pickle=False)
    weights = saved["state_dict"]
    with torch.inference_mode():
        value = (torch.from_numpy(inputs) - saved["input_mean"]) / saved["input_std"]
        # Epic neuralmorphmodel_global.MLP applies ELU after every Linear,
        # including the last layer. Corrective.get_deltas then denormalizes.
        for index in range(3):
            prefix = f"network.layers.linear_{index}"
            value = torch.nn.functional.elu(torch.nn.functional.linear(
                value, weights[prefix + ".weight"], weights[prefix + ".bias"]))
        prediction = (value @ weights["morph_target_matrix"].T) * saved["output_std"] + saved["output_mean"]
    shape = (len(inputs), config["num_vertices"] * 3)
    if tuple(prediction.shape) != shape or inputs.shape[1] != config["num_inputs"]:
        raise ValueError("The saved checkpoint shape differs from its native manifest")
    target = np.memmap(directory / "outputs.bin", dtype=np.float32, mode="r", shape=shape)
    errors = np.linalg.norm((prediction.numpy() - target).reshape(len(inputs), -1, 3), axis=2)
    result = {
        "checkpoint": str(directory / "checkpoint.json"),
        "checkpoint_sha256": digest(directory / "checkpoint.json"),
        "frames": len(inputs), "vertices": config["num_vertices"],
        **statistics(errors),
        "per_frame": [
            {"frame": index, "native_inputs": inputs[index].tolist(), **statistics(error)}
            for index, error in enumerate(errors)
        ],
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / ".cache/unreal/deep-flex-diagnostic/ml-fit.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = PROJECT / "data/epic/emil/tutorial-right/ml-checkpoints"
    report = {
        "scope": "Saved trained network vs its native training targets; pre-skinning deltas in cm",
        "torch": torch.__version__, "device": "cpu", "optimizer_rerun": False,
        "anatomical_accuracy_or_generalization_proven": False,
        "models": {role: audit(root / stamp) for role, stamp in CHECKPOINTS.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({role: {key: value for key, value in model.items() if key != "per_frame"}
                      for role, model in report["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
