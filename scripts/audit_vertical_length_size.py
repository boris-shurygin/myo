"""Recompute reported errors and verify unchanged source-pinned trained policies."""
import json
from pathlib import Path

import numpy as np
import torch

from myo import vertical_length_ppo as baseline
from myo import vertical_length_size as small


def panel_audit(panel):
    for case in panel["cases"]:
        a = np.asarray(case["samples"])
        length = a[:, 1:3]-a[:, 5:7]
        velocity = a[:, 3:5]-a[:, 7:9]
        lr, vr = np.sqrt(np.mean(length**2, axis=0)), np.sqrt(np.mean(velocity**2, axis=0))
        np.testing.assert_allclose(lr, case["length_rmse_m"], rtol=0, atol=1e-14)
        np.testing.assert_allclose(vr, case["velocity_rmse_m_s"], rtol=0, atol=1e-14)
        costs = .5*np.mean((length/.005)**2, axis=1)+.5*np.mean((velocity/.05)**2, axis=1)
        m = (sum(costs)+25*(120-len(costs)))/120
        np.testing.assert_allclose(m, case["mse"], rtol=0, atol=1e-12)
        assert case["passed"] == bool(not case["failed"] and max(lr)<=.002 and max(vr)<=.02)
        assert np.all((a[:, 9:13] >= 0) & (a[:, 9:13] <= 1))
        assert np.all(a[:, 13:15] >= 0)
    assert panel["successes"] == sum(c["passed"] for c in panel["cases"])
    assert panel["failures"] == sum(c["failed"] for c in panel["cases"])
    np.testing.assert_allclose(panel["mean_profile_mse"], np.mean([c["mse"] for c in panel["cases"]]), atol=1e-14)
    return len(panel["cases"])


def main():
    torch.set_num_threads(1)
    root = Path("runs/muscle_length_size")
    gate = json.loads((root/"comparison_gate.json").read_text())
    roots = [(baseline, Path(gate["baseline"])), (small, root/"small20/fresh")]
    counts = dict(strict_checkpoints=0, reconstructed_trajectories=0, frequency_trajectories=0)
    identities = {}
    for module, path in roots:
        for label, filename in (("selected", "best.zip"), ("last", "last.zip")):
            model, env, meta = module.load(path/filename)
            identities[str(path/filename)] = dict(checkpoint=meta["checkpoint_sha256"],
                                                  policy=meta["policy_sha256"], steps=meta["trained_steps"])
            counts["strict_checkpoints"] += 1
            for split in ("train", "validation", "test"):
                panel = json.loads((path/f"{label}_{split}.json").read_text())
                counts["reconstructed_trajectories"] += panel_audit(panel)
            sampled = json.loads((path/f"{label}_sampled.json").read_text())
            assert sampled["successes"] == sum(c["passed"] for c in sampled["cases"])
            assert len(sampled["cases"]) == 128
            env.close()
    assert small.sha256("runs/muscle_length_ppo/dataset.pt") == gate["data_sha256"]
    frequency = Path("runs/muscle_length_frequency")
    if (frequency/"summary.json").exists():
        s = json.loads((frequency/"summary.json").read_text())
        assert s["status"] == "complete" and s["optimizer_updates"] == 0
        assert s["unchanged_policy"] and s["unchanged_checkpoint"]
        for path, digest in s["source_sha256"].items(): assert small.sha256(path) == digest
        for period in (20, 10, 5):
            for split in ("train", "validation", "test"):
                p = json.loads((frequency/f"{period}ms_{split}.json").read_text())
                counts["frequency_trajectories"] += panel_audit(p)
                for case in p["cases"]:
                    fine = np.asarray(case["fine_samples"])
                    assert len(fine) == case["control_decisions"]
                    if not case["failed"]:
                        assert len(fine) == 120*(20//period)
                        np.testing.assert_allclose(np.diff(fine[:, 0]), period*.001, atol=1e-12, rtol=0)
                    assert np.all((fine[:, 1:5] >= 0) & (fine[:, 1:5] <= 1))
                    assert np.all(fine[:, 5:7] >= 0)
    result = dict(passed=True, counts=counts, identities=identities,
                  unchanged_dataset_sha256=gate["data_sha256"], reports_do_not_update_weights=True)
    (root/"final_integrity.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
