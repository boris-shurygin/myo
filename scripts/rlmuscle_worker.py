"""Diagnostics around unchanged upstream RLMuscle; outputs stay in ignored folders."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import traceback
import xml.etree.ElementTree as ET

import numpy as np


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def source_audit(source):
    import mujoco
    xml = source / "data/rl_mass/humanoid.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    physical_muscles = ET.parse(source / "data/rl_mass/muscle284.xml").getroot().findall("Unit")
    mappings = {}
    for name in ("joint_mapping", "muscle_mapping"):
        mapping = json.loads((source / f"data/humanV2/{name}.json").read_text())["mappings"]
        mappings[name] = dict(entries=len(mapping), assigned=sum(bool(v.get("value")) for v in mapping.values()),
                              right_arm={key: value for key, value in mapping.items()
                                         if any(word in key.lower() for word in ("bicep", "tricep", "forearm", "upperarm", "ulna", "radius"))
                                         and (key.startswith("R_") or "_R" in key)})
    checkpoint_files = []
    for path in (source / "data/rl_mass/checkpoints").rglob("*"):
        if path.is_file():
            checkpoint_files.append(dict(path=str(path.relative_to(source)), bytes=path.stat().st_size,
                                         lfs_pointer=path.read_bytes()[:42].startswith(b"version https://git-lfs.github.com/spec/v1")))
    return dict(mujoco=dict(nq=model.nq, nv=model.nv, bodies=model.nbody,
                            native_actuators=model.nu, timestep_s=model.opt.timestep,
                            muscles=len(physical_muscles),
                            joints=[dict(name=model.joint(i).name, type=int(model.jnt_type[i]),
                                         axis=model.jnt_axis[i].tolist()) for i in range(model.njnt)]),
                mappings=mappings, checkpoints=checkpoint_files,
                note="Physical paths, volumetric tetrahedra and maps are distinct assets; this audit does not establish anatomical registration or trained-policy playback.")


def tet_jacobians(rest, current, tets):
    def determinants(points):
        cells = points[tets].astype(np.float64)
        return np.linalg.det(np.stack([cells[:, 0] - cells[:, 3], cells[:, 1] - cells[:, 3],
                                       cells[:, 2] - cells[:, 3]], axis=-1))
    reference = determinants(rest)
    valid = np.abs(reference) > 1e-18
    values = np.full(len(tets), np.nan)
    values[valid] = determinants(current)[valid] / reference[valid]
    return dict(tets=len(tets), degenerate_rest=int((~valid).sum()),
                inverted=int((values[valid] <= 0).sum()), min_j=float(np.min(values[valid])),
                max_j=float(np.max(values[valid])), finite=bool(np.isfinite(current).all()))


def snapshot(output, label, sim, bones=None):
    data = dict(positions=sim.positions_np())
    if bones is not None:
        data["bone_positions"] = np.asarray(bones, dtype=np.float32)
    np.savez(output / f"snapshot-{label}.npz", **data)


def geometry_description(output, sim, cfg):
    rest = sim.positions_np().copy()
    tets = sim.tet_idx.numpy().astype(np.int32)
    np.savez(output / "topology.npz", rest=rest, tets=tets,
             surface=np.asarray(sim.surf_flat).reshape(-1, 3),
             muscle_ids=np.asarray(sim.muscle_id_np),
             muscle_names=np.asarray(sim.muscle_id_strings))
    pin = sim.pin_active.numpy()
    info = dict(vertices=sim.NV, tets=sim.NT, surface_triangles=len(sim.surf_flat) // 3,
                muscle_names=list(sim.muscle_id_strings), hard_pins=int(pin.sum()),
                attachment_candidates=len(pin), target_mode=sim.target_mode,
                fiber=bool(sim.use_fiber), fascia=bool(sim.use_fascia),
                multigrid=bool(sim.use_multigrid), quasistatic=bool(sim.quasi_static),
                start_frame=sim.start_frame, end_frame=sim.end_frame,
                initial_geometry=tet_jacobians(rest, rest, tets),
                self_collision=cfg.get("demo", {}).get("self_collision", {}))
    write_json(output / "geometry.json", info)
    return rest, tets, info


def baseline(args, cfg):
    import warp as wp
    from example.humanV2 import build_humanV2_sim, HumanV2
    started = time.perf_counter()
    cfg["end_frame"] = min(cfg["end_frame"], cfg["start_frame"] + args.frames - 1)
    cfg["demo"]["out"] = str(args.output / "baseline.usd")
    cfg["demo"]["no_export"] = False
    write_json(args.output / "effective-config.json", cfg)
    sim = build_humanV2_sim(cfg)
    rest, tets, geometry = geometry_description(args.output, sim, cfg)
    demo = HumanV2(sim, cfg)
    np.save(args.output / "bone-triangles.npy", demo.collider.tris_flat.reshape(-1, 3))
    snapshot(args.output, "initial", sim, demo.collider._cur_verts)
    init_s = time.perf_counter() - started
    rows = []
    for frame in range(sim.start_frame, sim.end_frame + 1):
        wp.synchronize()
        started = time.perf_counter()
        demo.step_frame(frame)
        wp.synchronize()
        elapsed = time.perf_counter() - started
        current = sim.positions_np()
        quality = tet_jacobians(rest, current, tets)
        demo.meter.measure()
        row = dict(frame=frame, solve_s=elapsed, quality=quality,
                   bone_penetrating_vertices=int(demo.meter.bone_flag.sum()),
                   max_bone_penetration_m=float(demo.meter.bone_depth.max()))
        rows.append(row)
        demo._render_frame(frame, quality["inverted"])
        if frame == sim.start_frame or frame == sim.end_frame or frame % 5 == 0:
            snapshot(args.output, f"frame-{frame:04d}", sim, demo.collider._cur_verts)
        write_json(args.output / "progress.json", dict(last=row, frames_done=len(rows)))
        print(json.dumps(row), flush=True)
        if not quality["finite"]:
            raise RuntimeError("Non-finite upstream solver particles")
    demo._finalize()
    result = dict(case="baseline", initialization_s=init_s, geometry=geometry, frames=rows,
                  source_solver_unmodified=True, input_motion="Shipped bone-frame animation, not live MuJoCo",
                  controls_changed=["finite frame range", "output path"],
                  anatomy_accepted=False, self_intersection_audit_performed=False)
    write_json(args.output / "result.json", result)


def fiber(args):
    import warp as wp
    from example import humanV2_fiber as upstream
    from example.humanV2 import build_humanV2_sim
    from muscle.util.bone_source import make_bone_source
    muscle = "R_bicepsBrachialis"
    cfg = upstream.build_fiber_config("data/humanV2/config/humanV2.json", muscle)
    write_json(args.output / "effective-config.json", cfg)
    sim = build_humanV2_sim(cfg)
    rest, tets, geometry = geometry_description(args.output, sim, cfg)
    bones = make_bone_source(cfg, 1)
    bone_pos = bones.positions(1)
    np.save(args.output / "bone-triangles.npy", bones.tris.reshape(-1, 3))
    mask = sim.tet_mask_for_muscles(muscle).astype(np.float32)
    if not mask.any():
        raise RuntimeError("The shipped right biceps name did not match")
    view = np.unique(tets[np.flatnonzero(mask)])
    sim.set_fiber_activation(np.zeros_like(mask))
    for index in range(upstream.SETTLE_REST):
        sim.step_frame(1)
        if index % 5 == 0:
            print(f"rest settle {index + 1}/{upstream.SETTLE_REST}", flush=True)
    wp.synchronize()
    passive = sim.positions_np().copy()
    frames = [passive]
    rows = [dict(activation=0, quality=tet_jacobians(rest, passive, tets))]
    snapshot(args.output, "activation-0", sim, bone_pos)
    for level in range(1, upstream.LEVELS + 1):
        activation = level / upstream.LEVELS
        sim.set_fiber_activation(mask * activation)
        started = time.perf_counter()
        for index in range(upstream.SETTLE_PER_LEVEL):
            sim.step_frame(1)
        wp.synchronize()
        current = sim.positions_np().copy()
        frames.append(current)
        row = dict(activation=activation, settle_s=time.perf_counter() - started,
                   quality=tet_jacobians(rest, current, tets),
                   biceps_max_displacement_m=float(np.linalg.norm(current[view] - passive[view], axis=1).max()))
        rows.append(row)
        snapshot(args.output, f"activation-{level}", sim, bone_pos)
        write_json(args.output / "progress.json", row)
        print(json.dumps(row), flush=True)
        if not row["quality"]["finite"]:
            raise RuntimeError("Non-finite fiber solver particles")
    vmax = max(float(np.linalg.norm(frames[-1][view] - passive[view], axis=1).max()), 1e-6)
    upstream._write_usd(str(args.output / "fiber.usd"), sim, cfg, frames, passive, vmax)
    write_json(args.output / "result.json", dict(case="fiber", geometry=geometry, levels=rows,
               source_solver_unmodified=True, upstream_example_parameters_preserved=True,
               muscle=muscle, bone_pose_fixed=True, live_mujoco=False,
               bone_collision_enabled=False, anatomy_accepted=False))


def render(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from muscle.util.mesh_io import vectorized_surface_tris
    from muscle.util.geo_io import GeoFile
    folder = args.input
    labels = json.loads((folder/'review-label.json').read_text()) if (folder/'review-label.json').exists() else {}
    data = np.load(folder / "topology.npz")
    names = data["muscle_names"].tolist()
    arm_names = {"R_anconeus", "R_bicepsBrachialis", "R_brachialis", "R_brachioradialis",
                 "R_coracobrachialis", "R_extensorDigitorum", "R_flexorDigitorumPollicisLongus",
                 "R_palmarisLongus", "R_pronatorTeres", "R_supinator"}
    selected = [i for i, name in enumerate(names) if name in arm_names or
                (name.startswith("R_") and any(word in name.lower() for word in
                 ("triceps", "deltoid", "carpi", "pollicis")))]
    tet_ids = np.flatnonzero(np.isin(data["muscle_ids"], selected))
    if not len(tet_ids):
        raise RuntimeError("No named right-arm components found for rendering")
    surfaces = vectorized_surface_tris(data["tets"][tet_ids]).reshape(-1, 3)
    points = np.unique(surfaces)
    bone_faces = np.load(folder / "bone-triangles.npy")
    source_bones = GeoFile(str(args.source / "data/humanV2/model/bone/bone_1.geo"))
    bone_names = source_bones.prim_attr_strings("muscle_id")
    bone_ids = source_bones.prim_attr("muscle_id")
    arm_bones = [i for i, name in enumerate(bone_names) if name.startswith("R_") and
                 any(part in name for part in ("humerus", "ulna", "radius", "scapula", "clavicle",
                                                "wrist", "metacarpal", "finger"))]
    if len(bone_ids) != len(bone_faces):
        raise RuntimeError("Named source bone faces do not match the saved collider")
    humerus_faces = bone_faces[bone_ids == bone_names.index("R_humerus")]
    bone_faces = bone_faces[np.isin(bone_ids, arm_bones)]
    biceps_faces = vectorized_surface_tris(data["tets"][data["muscle_ids"] == names.index("R_bicepsBrachialis")]).reshape(-1, 3)
    biceps_points = np.unique(biceps_faces)
    # One fixed display basis, inferred from source humerus and biceps. It never
    # changes the input particles, attachment targets, or the simulation.
    humerus_rest = source_bones.positions[np.unique(humerus_faces)].astype(float)
    z_axis = np.linalg.svd(humerus_rest-humerus_rest.mean(0), full_matrices=False)[2][0]
    if z_axis[1] < 0:
        z_axis = -z_axis
    toward_biceps = data["rest"][biceps_points].mean(0)-humerus_rest.mean(0)
    x_axis = toward_biceps-z_axis*np.dot(toward_biceps,z_axis)
    x_axis /= np.linalg.norm(x_axis)
    basis = np.stack((x_axis, np.cross(z_axis, x_axis), z_axis), axis=1)
    for path in sorted(folder.glob("snapshot-*.npz")):
        snap = np.load(path)
        pos = snap["positions"]
        xyz = pos @ basis
        framing = xyz[points]
        if "bone_positions" in snap:
            framing = np.concatenate((framing, snap["bone_positions"][np.unique(bone_faces)] @ basis))
        low, high = framing.min(0), framing.max(0)
        center = (low + high) / 2
        extent = (high-low)*1.15
        for azimuth in (0, 180):
            fig = plt.figure(figsize=(10, 8), facecolor="#101419")
            ax = fig.add_subplot(projection="3d", facecolor="#101419")
            mesh = Poly3DCollection(xyz[surfaces], facecolors="#ad443d",
                                    linewidth=0, shade=True, lightsource=LightSource(azdeg=30, altdeg=45))
            ax.add_collection3d(mesh)
            if "bone_positions" in snap:
                bone = snap["bone_positions"] @ basis
                ax.add_collection3d(Poly3DCollection(bone[bone_faces], facecolors="#ded6ba",
                    linewidth=0, shade=True, lightsource=LightSource(azdeg=30, altdeg=45)))
            ax.set(xlim=(center[0]-extent[0]/2, center[0]+extent[0]/2),
                   ylim=(center[1]-extent[1]/2, center[1]+extent[1]/2),
                   zlim=(center[2]-extent[2]/2, center[2]+extent[2]/2))
            ax.set_proj_type("ortho")
            ax.set_box_aspect(extent.copy(), zoom=1.25)
            ax.view_init(elev=5, azim=azimuth)
            ax.set_axis_off()
            fig.text(0.03, .96, f"{labels.get('title', 'RLMuscle upstream')} | {folder.name} | {path.stem}", color="white", fontsize=12)
            fig.savefig(args.output / f"{path.stem}-{azimuth}.png", dpi=130, facecolor=fig.get_facecolor())
            plt.close(fig)
    passive_path, active_path = folder/"snapshot-activation-0.npz", folder/"snapshot-activation-5.npz"
    if passive_path.exists() and active_path.exists():
        pairs = [("Activation 0", np.load(passive_path)), ("Activation 1", np.load(active_path))]
        framing = np.concatenate([snap["positions"][biceps_points] @ basis for _, snap in pairs])
        low, high = framing.min(0), framing.max(0)
        center, extent = (low+high)/2, (high-low)*1.25
        for azimuth in (0,180):
            fig = plt.figure(figsize=(12,8), facecolor="#101419")
            for index,(title,snap) in enumerate(pairs):
                ax = fig.add_subplot(1,2,index+1, projection="3d", facecolor="#101419")
                xyz = snap["positions"] @ basis
                ax.add_collection3d(Poly3DCollection(xyz[biceps_faces], facecolors="#bb4940", linewidth=0,
                    shade=True, lightsource=LightSource(azdeg=30, altdeg=45)))
                ax.set(xlim=(center[0]-extent[0]/2,center[0]+extent[0]/2),
                       ylim=(center[1]-extent[1]/2,center[1]+extent[1]/2),
                       zlim=(center[2]-extent[2]/2,center[2]+extent[2]/2))
                ax.set_proj_type("ortho")
                ax.set_box_aspect(extent.copy(),zoom=1.1)
                ax.view_init(elev=0,azim=azimuth)
                ax.set_axis_off()
                ax.set_title(title,color="white",fontsize=16)
            fig.text(.04,.04,labels.get('comparison','RLMuscle shipped fiber example | same bone pose | isolated biceps surface'),color="white")
            fig.savefig(args.output/f"biceps-comparison-{azimuth}.png",dpi=130,facecolor=fig.get_facecolor())
            plt.close(fig)
    write_json(args.output / "result.json", dict(input=str(folder), selected_muscles=[names[i] for i in selected],
               selected_bones=[bone_names[i] for i in arm_bones],
               display_only_crop=True, solver_mesh_modified=False,
               images=[str(p) for p in args.output.glob("*.png")]))


def audit(args):
    from muscle.util.geo_io import GeoFile
    from muscle.util.mesh_io import vectorized_surface_tris
    from analyze_emil_surface_intersections import transverse_crossings
    folder = args.input
    data = np.load(folder / "topology.npz")
    rest, tets, ids = data["rest"], data["tets"], data["muscle_ids"]
    names = data["muscle_names"].tolist()
    source_rest = GeoFile(str(args.source / "data/humanV2/model/muscle/restpos.geo"))
    fibers = source_rest.point_attr("materialW")
    requested = ["R_bicepsBrachialis", "R_brachialis", "R_tricepsLongus", "R_tricepsLateralis",
                 "R_tricepsMedialis"]
    rows = []
    for path in sorted(folder.glob("snapshot-*.npz")):
        pos = np.load(path)["positions"]
        row = dict(snapshot=path.name, muscles={})
        all_j = []
        for index, name in enumerate(names):
            cells = tets[ids == index]
            if not len(cells):
                continue
            r = rest[cells].astype(np.float64)
            p = pos[cells].astype(np.float64)
            dm = np.stack([r[:, 0]-r[:, 3], r[:, 1]-r[:, 3], r[:, 2]-r[:, 3]], axis=-1)
            ds = np.stack([p[:, 0]-p[:, 3], p[:, 1]-p[:, 3], p[:, 2]-p[:, 3]], axis=-1)
            det0, det1 = np.linalg.det(dm), np.linalg.det(ds)
            j = det1 / det0
            all_j.append(j)
            if name in requested or (j <= 0).any():
                info = dict(inverted=int((j <= 0).sum()), min_j=float(j.min()),
                            volume_ratio=float(np.abs(det1).sum() / np.abs(det0).sum()))
                if name in requested:
                    surf = vectorized_surface_tris(cells).reshape(-1, 3)
                    info["own_surface_crossings"], _ = transverse_crossings(pos.astype(float)*100, surf)
                    f = fibers[cells].mean(axis=1).astype(float)
                    valid = np.linalg.norm(f, axis=1) > 1e-8
                    f = f[valid] / np.linalg.norm(f[valid], axis=1)[:, None]
                    deformation = ds[valid] @ np.linalg.inv(dm[valid])
                    stretch = np.linalg.norm(np.einsum("nij,nj->ni", deformation, f), axis=1)
                    info["mean_fiber_stretch_volume_weighted"] = float(np.average(stretch, weights=np.abs(det0[valid])))
                row["muscles"][name] = info
        row["total_inverted"] = int(sum((j <= 0).sum() for j in all_j))
        rows.append(row)
        write_json(args.output / "progress.json", row)
        print(json.dumps({"snapshot": path.name, "total_inverted": row["total_inverted"]}), flush=True)
    write_json(args.output / "result.json", dict(states=rows, selected_surface_groups=requested,
               scope="Saved snapshots only; strict transverse crossings exclude coplanar overlap and touching; no inter-muscle audit.",
               positions_modified=False, solver_rerun=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--variant", default="quasi")
    args = parser.parse_args()
    sys.path.insert(0, str(args.source / "src"))
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        if args.case == 'study':
            from rlmuscle_study import run
            run(args)
            return
        if args.case in ("render", "audit"):
            (render if args.case == "render" else audit)(args)
            return
        write_json(args.output / "source-audit.json", source_audit(args.source))
        versions = {name: importlib.metadata.version(name) for name in
                    ("numpy", "scipy", "mujoco", "warp-lang", "usd-core")}
        write_json(args.output / "versions.json", versions)
        import warp as wp
        wp.config.kernel_cache_dir = str(args.output.parents[0] / "warp-kernels")
        wp.init()
        if not wp.is_cuda_available():
            raise RuntimeError("CUDA was requested but unavailable")
        if args.case == "smoke":
            value = wp.array(np.arange(16, dtype=np.float32), device="cuda:0")
            if not np.array_equal(value.numpy(), np.arange(16, dtype=np.float32)):
                raise RuntimeError("GPU upload/readback mismatch")
            write_json(args.output / "result.json", dict(cuda_available=True, versions=versions,
                       device=str(wp.get_device("cuda:0")), gpu_transfer_passed=True,
                       tissue_solver_run=False))
        elif args.case == "baseline":
            cfg = json.loads((args.source / "data/humanV2/config/humanV2.json").read_text())
            baseline(args, cfg)
        elif args.case == "fiber":
            fiber(args)
        else:
            raise ValueError(args.case)
    except BaseException:
        write_json(args.output / "error.json", dict(error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
