#!/usr/bin/env python
"""Render a fixed-camera SMPL-X face video from one KEMoGen NPZ file.

The renderer follows the project's existing ``utils.fast_render`` pipeline,
but uses a white background and outputs only the face close-up.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True, help="Input KEMoGen/BEAT SMPL-X NPZ")
    parser.add_argument("--output", help="Output MP4; default: <npz>_face.mp4")
    parser.add_argument("--audio", help="Optional WAV/MP3 to mux into the video")
    parser.add_argument("--model-folder", default="evaltools/smplx_models")
    parser.add_argument("--gpu", default="4")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--start-frame", type=int, default=0, help="Inclusive, zero-based")
    parser.add_argument("--end-frame", type=int, help="Exclusive; default: sequence end")
    parser.add_argument(
        "--face-scale",
        type=float,
        default=7.0,
        help="Original fast_render.render_one_sequence_with_face scale.",
    )
    parser.add_argument(
        "--face-y-offset",
        type=float,
        default=-10.0,
        help="Original fast_render.render_one_sequence_with_face Y offset.",
    )
    parser.add_argument(
        "--canonical-trans-y",
        type=float,
        default=1.30,
        help="Canonical vertical translation used to keep the face centered.",
    )
    parser.add_argument(
        "--use-predicted-first-translation",
        action="store_true",
        help="Use the NPZ first-frame trans, reproducing the original renderer but allowing off-center framing.",
    )
    head_group = parser.add_mutually_exclusive_group()
    head_group.add_argument(
        "--follow-head-pose",
        dest="follow_head_pose",
        action="store_true",
        help="Keep the generated spine/neck/head rotation chain (default).",
    )
    head_group.add_argument(
        "--no-follow-head-pose",
        dest="follow_head_pose",
        action="store_false",
        help="Render a fixed frontal head while retaining expression and jaw motion.",
    )
    parser.set_defaults(follow_head_pose=True)
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="Also extract PNG frames into <output_stem>_frames.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for name in ("workers", "batch_size", "width", "height", "fps"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.start_frame < 0:
        parser.error("--start-frame must be non-negative")
    if args.end_frame is not None and args.end_frame <= args.start_frame:
        parser.error("--end-frame must be greater than --start-frame")
    if args.face_scale <= 0:
        parser.error("--face-scale must be positive")
    return args


def resolve_path(value, must_exist=False):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if must_exist and not path.exists():
        raise FileNotFoundError(path)
    return path


def load_npz(path, start, end):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        required = ("poses", "betas", "trans", "expressions")
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"Missing NPZ fields: {missing}")
        poses = np.asarray(data["poses"], dtype=np.float32)
        expressions = np.asarray(data["expressions"], dtype=np.float32)
        betas = np.asarray(data["betas"], dtype=np.float32)
        translations = np.asarray(data["trans"], dtype=np.float32)
        source_fps = float(data["mocap_frame_rate"]) if "mocap_frame_rate" in data else 30.0

    total = len(poses)
    stop = total if end is None else min(end, total)
    if start >= stop:
        raise ValueError(f"Empty frame range [{start}, {stop}) for {total} frames")
    poses = poses[start:stop]
    expressions = expressions[start:stop]
    translations = translations[start:stop]
    if poses.shape[1:] != (165,):
        raise ValueError(f"poses must have shape [T,165], got {poses.shape}")
    if expressions.shape != (len(poses), 100):
        raise ValueError(f"expressions must have shape [T,100], got {expressions.shape}")
    if betas.shape == (300,):
        betas = betas[None]
    elif betas.ndim == 2 and betas.shape[1] == 300:
        betas = betas[start:stop] if len(betas) > 1 else betas
    else:
        raise ValueError(f"betas must have shape [300], [1,300], or [T,300], got {betas.shape}")
    betas = np.broadcast_to(betas, (len(poses), 300)).copy()
    if translations.shape != (len(poses), 3):
        raise ValueError(f"trans must have shape [T,3], got {translations.shape}")
    for name, value in (("poses", poses), ("expressions", expressions), ("betas", betas), ("trans", translations)):
        if not np.isfinite(value).all():
            raise ValueError(f"{name} contains NaN or Inf")
    pose_abs_max = float(np.abs(poses).max())
    expression_abs_max = float(np.abs(expressions).max())
    if pose_abs_max > 20.0 or expression_abs_max > 100.0:
        raise ValueError(
            "The NPZ values are outside a plausible SMPL-X range "
            f"(max|pose|={pose_abs_max:.3f}, max|expression|={expression_abs_max:.3f}). "
            "This usually means normalized predictions were saved without inverse normalization."
        )
    return poses, expressions, betas, translations, source_fps, stop


def face_condition_pose(pose, follow_head_pose):
    import torch

    result = torch.zeros_like(pose)
    if follow_head_pose:
        # Match visible_npz_folder.py: retain upper spine, neck, and head motion.
        for begin, end in ((9, 12), (18, 21), (27, 30), (36, 39), (45, 48)):
            result[:, begin:end] = pose[:, begin:end]
    return result


def build_vertices(poses, expressions, betas, translations, model, args):
    import numpy as np
    import torch

    vertices = []
    with torch.inference_mode():
        for begin in range(0, len(poses), args.batch_size):
            end = min(begin + args.batch_size, len(poses))
            pose = torch.as_tensor(poses[begin:end], device="cuda")
            expression = torch.as_tensor(expressions[begin:end], device="cuda")
            beta = torch.as_tensor(betas[begin:end], device="cuda")
            fixed_pose = face_condition_pose(pose, args.follow_head_pose)
            if args.use_predicted_first_translation:
                translation = torch.as_tensor(translations[:1], device="cuda").expand(end - begin, -1)
            else:
                # Scene-level locomotion should not move a face-only panel.
                # Keep one canonical location while retaining generated pose,
                # jaw, and expression dynamics.
                translation = torch.tensor(
                    [[0.0, args.canonical_trans_y, 0.0]],
                    device="cuda",
                    dtype=pose.dtype,
                ).expand(end - begin, -1)
            output = model(
                betas=beta,
                transl=translation,
                expression=expression,
                jaw_pose=pose[:, 66:69],
                global_orient=fixed_pose[:, :3],
                body_pose=fixed_pose[:, 3:66],
                leye_pose=fixed_pose[:, 69:72],
                reye_pose=fixed_pose[:, 72:75],
                left_hand_pose=fixed_pose[:, 75:120],
                right_hand_pose=fixed_pose[:, 120:165],
                return_verts=True,
            )
            vertices.append(output.vertices.cpu().numpy())
    result = np.concatenate(vertices, axis=0) * args.face_scale
    result[:, :, 1] += args.face_y_offset
    return result


def install_white_scene(fast_render):
    import pyrender
    import trimesh

    def create_white_scene(vertices, faces, uniform_color, pose_camera, pose_light):
        # This is utils.fast_render.create_scene_with_mesh verbatim except for
        # changing its transparent-black background to opaque white.
        tri = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=uniform_color)
        mesh = pyrender.Mesh.from_trimesh(tri, smooth=True)
        scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 1.0])
        scene.add(mesh)
        scene.add(pyrender.OrthographicCamera(xmag=1.0, ymag=1.0), pose=pose_camera)
        scene.add(
            pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=4.0),
            pose=pose_light,
        )
        return scene

    fast_render.create_scene_with_mesh = create_white_scene


def main():
    args = parse_args()
    npz_path = resolve_path(args.npz, must_exist=True)
    model_folder = resolve_path(args.model_folder, must_exist=True)
    audio_path = resolve_path(args.audio, must_exist=True) if args.audio else None
    output = resolve_path(args.output) if args.output else npz_path.with_name(f"{npz_path.stem}_face.mp4")
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; add --overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import imageio_ffmpeg
    import numpy as np
    import smplx
    import torch
    from utils import fast_render

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required by this rendering workflow")
    ffmpeg = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    poses, expressions, betas, translations, source_fps, stop = load_npz(
        npz_path, args.start_frame, args.end_frame
    )
    if abs(source_fps - 30.0) > 1e-4:
        raise ValueError(f"Expected a 30 FPS NPZ, got {source_fps}")

    model = smplx.create(
        str(model_folder),
        model_type="smplx",
        gender="NEUTRAL_2020",
        ext="npz",
        num_betas=300,
        num_expression_coeffs=100,
        use_face_contour=False,
        use_pca=False,
    ).cuda().eval()
    vertices = build_vertices(poses, expressions, betas, translations, model, args)
    faces = np.asarray(model.faces, dtype=np.int32)

    install_white_scene(fast_render)

    frames_dir = output.with_name(f"{output.stem}_frames") if args.save_frames else None
    if frames_dir:
        if frames_dir.exists() and not args.overwrite:
            raise FileExistsError(f"Frame directory exists; add --overwrite: {frames_dir}")
        frames_dir.mkdir(parents=True, exist_ok=True)
        if args.overwrite:
            for old_frame in frames_dir.glob("frame_*.png"):
                old_frame.unlink()

    def encode_frames(pattern, destination, framerate=30):
        if frames_dir:
            # Save lossless renderer output before fast_render deletes its
            # temporary images. PNGs extracted from H.264 would retain losses.
            source_frames = sorted(
                Path(pattern).parent.glob("frame_*.png"),
                key=lambda path: int(path.stem.rsplit("_", 1)[1]),
            )
            for index, source_frame in enumerate(source_frames, 1):
                shutil.copyfile(source_frame, frames_dir / f"frame_{index:06d}.png")
        subprocess.run(
            [
                ffmpeg, "-nostdin", "-v", "error", "-y",
                "-framerate", str(framerate), "-i", pattern,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", destination,
            ],
            check=True,
        )

    # fast_render.py calls the bare command name "ffmpeg". The server uses
    # imageio-ffmpeg's bundled binary, so bind the resolved executable here.
    fast_render.convert_img_to_mp4 = encode_frames
    fast_render.args.update(
        render_video_fps=args.fps,
        render_video_width=args.width,
        render_video_height=args.height,
        render_concurrent_num=args.workers,
        render_tmp_img_filetype="png",
        debug=False,
    )

    with tempfile.TemporaryDirectory(prefix=".face_render_", dir=output.parent) as temp_dir:
        silent = Path(
            fast_render.generate_silent_videos_no_gt(
                len(vertices), vertices, faces, temp_dir
            )
        )
        staged = Path(temp_dir) / "final.mp4"
        if audio_path:
            offset = args.start_frame / source_fps
            subprocess.run(
                [
                    ffmpeg, "-nostdin", "-v", "error", "-y",
                    "-i", str(silent), "-ss", f"{offset:.6f}", "-i", str(audio_path),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
                    "-shortest", "-movflags", "+faststart", str(staged),
                ],
                check=True,
            )
        else:
            shutil.copyfile(silent, staged)
        os.replace(staged, output)

    metadata = {
        "input_npz": str(npz_path),
        "output_video": str(output),
        "audio": str(audio_path) if audio_path else None,
        "frames_dir": str(frames_dir) if frames_dir else None,
        "frames_source": "lossless_renderer_png" if frames_dir else None,
        "source_frame_range": [args.start_frame, stop],
        "rendered_frames": len(vertices),
        "fps": args.fps,
        "white_background": True,
        "fixed_translation": True,
        "translation_source": (
            "predicted_first_frame"
            if args.use_predicted_first_translation
            else "canonical"
        ),
        "canonical_translation": (
            None
            if args.use_predicted_first_translation
            else [0.0, args.canonical_trans_y, 0.0]
        ),
        "follow_head_pose": args.follow_head_pose,
        "face_scale": args.face_scale,
        "face_y_offset": args.face_y_offset,
        "mesh_triangles": len(faces),
        "render_style": "original_fast_render_with_white_background",
    }
    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved face video: {output}")
    print(f"Saved render metadata: {metadata_path}")
    if frames_dir:
        print(f"Saved PNG frames: {frames_dir}")


if __name__ == "__main__":
    main()
