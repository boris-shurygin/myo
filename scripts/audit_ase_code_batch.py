"""Reproduce the finite-batch constant-code-decoder illustration, without PPO."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn.functional import normalize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("runs/ase_repro/code_batch_bias_reproduced.json"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve previous diagnostics; select a new output path")
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(9201)
    rows = []
    for count in (32, 64, 128, 512, 4096):
        codes = normalize(torch.randn(64, count, 64, generator=generator), dim=-1)
        means = codes.mean(1)
        decoder = normalize(means, dim=-1)
        fresh = normalize(torch.randn(64, count, 64, generator=generator), dim=-1)
        signed = (decoder[:, None, :]*codes).sum(-1)
        rows.append({"independent_codes": count, "batches": 64,
                     "mean_code_norm": float(means.norm(dim=-1).mean()),
                     "expected_rms_norm": 1/math.sqrt(count),
                     "fitted_constant_signed_cosine": float(signed.mean()),
                     "fitted_constant_clipped_reward": float(signed.clamp_min(0).mean()),
                     "fresh_code_clipped_reward": float(
                         (decoder[:, None, :]*fresh).sum(-1).clamp_min(0).mean())})
    result = {
        "kind": "Monte Carlo for a constant decoder fitted to random code labels; no network, physics or training",
        "seed": 9201, "latent_dim": 64, "rows": rows,
        "interpretation": "Shows a possible finite-sample shortcut; does not establish that the trained q uses this optimum."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"output": str(args.output), "rows": len(rows),
                      "optimizer_updates": 0, "physical_steps": 0}))


if __name__ == "__main__":
    main()
