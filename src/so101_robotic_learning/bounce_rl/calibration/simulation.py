"""Render a temporary checkerboard scene and compare RGB calibration to MuJoCo."""
from dataclasses import asdict
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .camera import BoardSpec, BoardPose, CameraIntrinsics, estimate_camera, detect_board, compare_pose

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_XML = ROOT / "assets/mjcf/so101_new_calib copy.xml"
DEFAULT_CAMERAS = ("overview_cam", "overview_cam_2")


def default_poses(board):
    settings = [((.27, 0., .50), (0., 0., 0.)),
                ((.26, -.02, .52), (12., -10., 8.)),
                ((.28, .02, .48), (-12., 10., -8.)),
                ((.25, .015, .54), (8., 14., 15.)),
                ((.29, -.015, .50), (-10., -12., -15.)),
                ((.27, 0., .56), (15., 5., -5.))]
    return [BoardPose.from_center(board, center, angles) for center, angles in settings]


def build_scene(xml_path, board, width=1280, height=720, initial_pose=None):
    """Append noncolliding board geometry in memory. Never edit the robot XML."""
    path = Path(xml_path).resolve()
    root = ET.fromstring(path.read_text(encoding="utf-8"))
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    # Compiling a string otherwise resolves relative resources against cwd.
    for key in ("meshdir", "texturedir"):
        compiler.set(key, str((path.parent / compiler.get(key, ".")).resolve()))
    for include in root.iter("include"):
        include.set("file", str((path.parent / include.attrib["file"]).resolve()))
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    settings = visual.find("global")
    if settings is None:
        settings = ET.SubElement(visual, "global")
    settings.set("offwidth", str(max(width, int(settings.get("offwidth", "0")))))
    settings.set("offheight", str(max(height, int(settings.get("offheight", "0")))))
    world = root.find("worldbody")
    if world is None:
        raise ValueError("A MuJoCo worldbody is required")
    initial_pose = default_poses(board)[0] if initial_pose is None else initial_pose
    quaternion = Rotation.from_matrix(initial_pose.rotation).as_quat()[[3, 0, 1, 2]]
    body = ET.SubElement(world, "body", name="calibration_board", mocap="true",
                         pos=" ".join(map(str, initial_pose.origin)), quat=" ".join(map(str, quaternion)))
    # Calibration-only scene. Do not let the juggling ball hide a board corner.
    for existing in world.iter("geom"):
        if existing.get("name") == "ball":
            existing.set("rgba", "0 0 0 0")
    s = board.square_size
    def geom(name, position, size, rgba):
        ET.SubElement(body, "geom", name=name, type="box", contype="0", conaffinity="0",
            pos=" ".join(map(str, position)), size=" ".join(map(str, size)),
            rgba=" ".join(map(str, rgba)), density="1")
    geom("calibration_backing", [*board.center[:2], -.0015],
         [(board.columns + 2.6) * s / 2, (board.rows + 2.6) * s / 2, .001], [1, 1, 1, 1])
    for row in range(board.rows + 1):
        for column in range(board.columns + 1):
            color = .025 if (row + column) % 2 == 0 else .97
            geom(f"calibration_tile_{row}_{column}", [(column - .5) * s, (row - .5) * s, -.00025],
                 [s / 2, s / 2, .00025], [color, color, color, 1])
    geom("calibration_orientation_marker", [*board.marker[:2], -.00025],
         [.2 * s, .2 * s, .00025], [.03, .15, .95, 1])
    scene = ET.tostring(root, encoding="unicode")
    return mujoco.MjModel.from_xml_string(scene), scene


def run_simulation(output, xml_path=DEFAULT_XML, cameras=DEFAULT_CAMERAS, board=None,
                   width=1280, height=720, poses=None, intrinsics=None):
    board = board or BoardSpec()
    poses = default_poses(board) if poses is None else list(poses)
    cameras = tuple(cameras)
    if (len(poses) < 3 or not cameras or len(set(cameras)) != len(cameras)
            or any(not name or name in (".", "..") or Path(name).name != name or "\\" in name for name in cameras)
            or type(width) is not int or type(height) is not int or min(width, height) < 64):
        raise ValueError("Require >=3 board poses, distinct camera names and image dimensions >=64")
    output = Path(output).resolve()
    if (output / "calibration.json").exists():
        raise ValueError("Use a new output directory to preserve previous calibration results")
    output.mkdir(parents=True, exist_ok=True)
    model, scene = build_scene(xml_path, board, width, height, poses[0])
    data = mujoco.MjData(model)
    board_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "calibration_board")
    mocap = model.body_mocapid[board_id]
    ids, optics = {}, {}
    for name in cameras:
        camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if camera < 0 or model.cam_bodyid[camera] != 0:
            raise ValueError(f"Camera {name!r} must exist and be fixed to the world")
        ids[name] = camera
        optics[name] = (CameraIntrinsics.from_fovy(width, height, float(model.cam_fovy[camera]))
                         if intrinsics is None else intrinsics[name])
        if (optics[name].width, optics[name].height) != (width, height):
            raise ValueError(f"Intrinsics for {name} do not match the capture resolution")
    (output / "calibration_scene.xml").write_text(scene, encoding="utf-8")
    pose_records = [dict(origin_m=p.origin.tolist(), rotation_board_to_world=p.rotation.tolist()) for p in poses]
    (output / "board_poses.json").write_text(json.dumps(pose_records, indent=2), encoding="utf-8")
    views = {name: [] for name in cameras}
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for index, pose in enumerate(poses):
            data.mocap_pos[mocap] = pose.origin
            q = Rotation.from_matrix(pose.rotation).as_quat()
            data.mocap_quat[mocap] = q[[3, 0, 1, 2]]
            mujoco.mj_forward(model, data)
            for name in cameras:
                renderer.update_scene(data, camera=name)
                rgb = renderer.render().copy()
                views[name].append((rgb, pose))
                directory = output / name
                directory.mkdir(exist_ok=True)
                if not cv2.imwrite(str(directory / f"view_{index:02}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                    raise OSError("Could not save calibration image")
            print(f"Captured checkerboard pose {index + 1}/{len(poses)}", flush=True)
    report = dict(board=asdict(board), width=width, height=height, scene=str(Path(xml_path).resolve()),
                  intrinsics_source="ideal MuJoCo field of view" if intrinsics is None else "provided calibration",
                  estimator="RGB checkerboard + known metric board poses + fixed intrinsics, PnP/RANSAC/LM",
                  camera_pose_truth_used_for_estimation=False, cameras={})
    # All estimated poses are obtained before looking at camera extrinsic truth.
    estimates = {name: estimate_camera(views[name], board, optics[name]) for name in cameras}
    for name, (estimate, diagnostics) in estimates.items():
        camera = ids[name]
        reference_position = data.cam_xpos[camera].copy()
        reference_rotation = data.cam_xmat[camera].reshape(3, 3).copy()
        reference = dict(position_m=reference_position.tolist(), camera_to_world_mujoco=reference_rotation.tolist(),
                         euler_xyz_deg=Rotation.from_matrix(reference_rotation).as_euler("xyz", degrees=True).tolist())
        errors = compare_pose(estimate, reference_position, reference_rotation)
        report["cameras"][name] = dict(estimated=estimate.as_dict(), mujoco_reference=reference,
            errors=errors, diagnostics=diagnostics,
            intrinsics=dict(matrix=optics[name].matrix.tolist(), distortion=optics[name].distortion.tolist()))
        for index, (rgb, pose) in enumerate(views[name]):
            overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if diagnostics["views"][index]["accepted"]:
                corners, _ = detect_board(rgb, board, optics[name])
                cv2.drawChessboardCorners(overlay, (board.columns, board.rows), corners.astype(np.float32).reshape(-1, 1, 2), True)
                rotation = estimate.world_to_camera @ pose.rotation
                translation = estimate.world_to_camera @ pose.origin + estimate.translation
                cv2.drawFrameAxes(overlay, optics[name].matrix, optics[name].distortion,
                                  cv2.Rodrigues(rotation)[0], translation, board.square_size * 2)
            cv2.imwrite(str(output / name / f"view_{index:02}_detected.png"), overlay)
        print(f"{name}: position error {errors['position_error_mm']:.3f} mm, "
              f"orientation error {errors['orientation_error_deg']:.4f} deg, "
              f"reprojection {diagnostics['reprojection_rmse_px']:.3f} px", flush=True)
    (output / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
