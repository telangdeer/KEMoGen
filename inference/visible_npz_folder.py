#!/usr/bin/env python
"""Batch-render BEAT/SMPL-X NPZ files, using visible_npz.py's face/body layout.

Example:
  python inference/visible_npz_folder.py --input-dir outputs/inference/emotion_control_demo_v2 --gpu 4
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', required=True)
    p.add_argument('--output-dir', help='Default: <input-dir>/rendered; preserves subdirectories')
    p.add_argument('--audio-dir', help='Optional WAV directory matched by NPZ name, removing _output')
    p.add_argument('--audio', help='Explicit common audio for every NPZ; takes priority')
    p.add_argument('--no-audio', action='store_true')
    p.add_argument('--model-folder', default='evaltools/smplx_models')
    p.add_argument('--gpu', default='4')
    p.add_argument('--workers', type=int, default=4, help='Frame rendering workers')
    p.add_argument('--batch-size', type=int, default=32, help='SMPL-X frames per GPU batch')
    p.add_argument('--body-only', action='store_true', help='Omit the face close-up')
    p.add_argument('--freeze-translation', action='store_true', help='Render all frames at the first-frame trans, matching the reference default')
    p.add_argument('--face-follow-translation', action='store_true',
                   help='Let the face close-up use per-frame trans. By default the face close-up is fixed at the first-frame trans.')
    p.add_argument('--face-follow-head-pose', action='store_true',
                   help='Let the face close-up keep upper-spine, neck, and head pose while other body pose stays fixed.')
    p.add_argument('--face-scale', type=float, default=4.3, help='Face close-up scale. The original visible_npz.py value is 7.0.')
    p.add_argument('--face-y-offset', type=float, default=-5.5,
                   help='Vertical face close-up offset. Use -10.0 with --face-scale 7.0 to match the original visible_npz.py framing.')
    p.add_argument('--face-center', action='store_true', help='Center the face from the first frame instead of using the fixed visible_npz.py-style offset.')
    p.add_argument('--no-recursive', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--dry-run', action='store_true', help='List NPZ/audio/output mappings without rendering or loading ML libraries')
    args = p.parse_args()
    if args.workers < 1 or args.batch_size < 1:
        p.error('--workers and --batch-size must be positive')
    if args.face_scale <= 0:
        p.error('--face-scale must be positive')
    if args.audio and args.no_audio:
        p.error('--audio and --no-audio are mutually exclusive')
    return args


def find_audio(npz, args):
    if args.no_audio:
        return None
    if args.audio:
        return Path(args.audio).expanduser().resolve()
    # Demo emotion files deliberately share their adjacent, already cropped audio.wav.
    stems = list(dict.fromkeys([npz.stem, npz.stem.removesuffix('_output')]))
    candidates = [npz.with_suffix('.wav'), npz.parent / 'audio.wav']
    candidates.extend(npz.parent / f'{stem}.wav' for stem in stems)
    if args.audio_dir:
        candidates.extend(Path(args.audio_dir).expanduser().resolve() / f'{stem}.wav' for stem in stems)
    return next((p for p in candidates if p.is_file()), None)


def plan_jobs(args):
    source = Path(args.input_dir).expanduser().resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    dest = Path(args.output_dir).expanduser().resolve() if args.output_dir else source / 'rendered'
    if args.audio and not Path(args.audio).expanduser().is_file():
        raise FileNotFoundError(args.audio)
    if args.audio_dir and not Path(args.audio_dir).expanduser().is_dir():
        raise NotADirectoryError(args.audio_dir)
    paths = source.glob('*') if args.no_recursive else source.rglob('*')
    files = sorted(p for p in paths if p.is_file() and p.suffix.lower() == '.npz')
    if not files:
        raise FileNotFoundError(f'No NPZ files in {source}')
    jobs = []
    for npz in files:
        audio = find_audio(npz, args)
        output = dest / npz.relative_to(source).with_suffix('.mp4')
        jobs.append(dict(npz=str(npz), audio=str(audio) if audio else None, output=str(output)))
    if len({j['output'] for j in jobs}) != len(jobs):
        raise ValueError('Multiple NPZ files map to the same video name')
    return dest, jobs


def load_motion(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: np.asarray(data[k], dtype=np.float32) for k in ('poses', 'betas', 'trans', 'expressions')}
        fps = float(data['mocap_frame_rate']) if 'mocap_frame_rate' in data else 30.0
    n = len(arrays['poses'])
    if n < 1 or fps != 30:
        raise ValueError(f'Expected a nonempty 30 FPS sequence; got frames={n}, fps={fps}')
    for key, dims in [('poses', 165), ('trans', 3), ('expressions', 100)]:
        if arrays[key].shape != (n, dims):
            raise ValueError(f'{key}: expected {(n, dims)}, got {arrays[key].shape}')
    beta = arrays['betas']
    if beta.shape == (300,):
        beta = beta[None, :]
    if beta.shape not in ((1, 300), (n, 300)):
        raise ValueError(f'Expected betas (300,), (1,300) or (T,300); got {beta.shape}')
    arrays['betas'] = np.broadcast_to(beta, (n, 300))
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('NPZ contains non-finite motion values')
    return arrays


def make_face_closeup(vertices, args):
    import numpy as np
    closeup = vertices * args.face_scale
    if not args.face_center:
        closeup[:, :, 1] += args.face_y_offset
        return closeup

    first_y = closeup[0, :, 1]
    head = closeup[0, first_y >= np.percentile(first_y, 75), :2]
    center = (head.min(axis=0) + head.max(axis=0)) * 0.5
    closeup[:, :, 0] -= center[0]
    closeup[:, :, 1] -= center[1]
    closeup[:, :, 1] += args.face_y_offset
    return closeup


def make_face_pose(pose, zero_pose, follow_head_pose):
    if not follow_head_pose:
        return zero_pose
    face_pose = zero_pose.clone()
    for start, stop in [(9, 12), (18, 21), (27, 30), (36, 39), (45, 48)]:
        face_pose[:, start:stop] = pose[:, start:stop]
    return face_pose


def build_vertices(arrays, model, args):
    import numpy as np
    import torch
    body, face = [], []
    n = len(arrays['poses'])
    with torch.inference_mode():
        for start in range(0, n, args.batch_size):
            stop = min(start + args.batch_size, n)
            pose, betas, exp, trans = [torch.tensor(arrays[k][start:stop], device='cuda')
                                       for k in ('poses', 'betas', 'expressions', 'trans')]
            if args.freeze_translation:
                trans = torch.tensor(arrays['trans'][:1], device='cuda').expand(stop-start, -1)
            common = dict(betas=betas, expression=exp, jaw_pose=pose[:, 66:69], return_verts=True)
            output = model(**common, transl=trans, global_orient=pose[:, :3], body_pose=pose[:, 3:66],
                           left_hand_pose=pose[:, 75:120], right_hand_pose=pose[:, 120:165],
                           leye_pose=pose[:, 69:72], reye_pose=pose[:, 72:75])
            body.append(output.vertices.cpu().numpy())
            if not args.body_only:
                zero = torch.zeros_like(pose)
                face_pose = make_face_pose(pose, zero, args.face_follow_head_pose)
                face_trans = trans if args.face_follow_translation else torch.tensor(
                    arrays['trans'][:1], device='cuda').expand(stop-start, -1)
                output = model(**common, transl=face_trans, global_orient=face_pose[:, :3], body_pose=face_pose[:, 3:66],
                               left_hand_pose=face_pose[:, 75:120], right_hand_pose=face_pose[:, 120:165],
                               leye_pose=face_pose[:, 69:72], reye_pose=face_pose[:, 72:75])
                face.append(make_face_closeup(output.vertices.cpu().numpy(), args))
    return np.concatenate(body), np.concatenate(face) if face else None


def main():
    args = parse_args()
    dest, jobs = plan_jobs(args)
    for j in jobs:
        print(f"{j['npz']}\n  audio: {j['audio'] or '(silent)'}\n  video: {j['output']}")
    if args.dry_run:
        print(f'Dry run: {len(jobs)} NPZ files; no rendering started.')
        return
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import numpy as np
    import torch
    import smplx
    from utils import fast_render
    if not torch.cuda.is_available():
        raise RuntimeError('This fast_render workflow needs a CUDA GPU.')
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        from imageio_ffmpeg import get_ffmpeg_exe
        ffmpeg = get_ffmpeg_exe()
    # The original helper suppresses ffmpeg errors. Propagate them for the report.
    def encode_frames(pattern, output, framerate=30):
        subprocess.run([ffmpeg, '-nostdin', '-v', 'error', '-y', '-framerate', str(framerate),
                        '-i', pattern, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', output], check=True)
    fast_render.convert_img_to_mp4 = encode_frames
    fast_render.args.update(render_video_fps=30, render_concurrent_num=args.workers, debug=False)
    model_folder = Path(args.model_folder).expanduser()
    if not model_folder.is_absolute():
        model_folder = ROOT / model_folder
    model = smplx.create(str(model_folder), model_type='smplx', gender='NEUTRAL_2020',
                         ext='npz', num_betas=300, num_expression_coeffs=100,
                         use_face_contour=False, use_pca=False).cuda().eval()
    faces = np.array(model.faces, dtype=np.int32, copy=True)
    dest.mkdir(parents=True, exist_ok=True)
    report = []
    for index, job in enumerate(jobs, 1):
        result = dict(job)
        target = Path(job['output'])
        try:
            if target.exists() and target.stat().st_size > 0 and not args.overwrite:
                result['status'] = 'skipped_existing'
                print(f'[{index}/{len(jobs)}] SKIP {target}', flush=True)
                continue
            arrays = load_motion(job['npz'])
            body, face = build_vertices(arrays, model, args)
            target.parent.mkdir(parents=True, exist_ok=True)
            # Each sequence has its own disposable image directory.
            with tempfile.TemporaryDirectory(prefix='.npz_render_', dir=target.parent) as temp:
                if args.body_only:
                    silent = fast_render.generate_silent_videos_no_gt(len(body), body, faces, temp)
                else:
                    silent = fast_render.generate_silent_videos(len(body), face, body, faces, temp)
                staged = Path(temp) / 'result.mp4'
                if job['audio']:
                    subprocess.run([ffmpeg, '-nostdin', '-v', 'error', '-y', '-i', str(silent),
                                    '-i', job['audio'], '-map', '0:v:0', '-map', '1:a:0',
                                    '-c:v', 'copy', '-c:a', 'aac', '-af', 'apad', '-shortest',
                                    '-movflags', '+faststart', str(staged)], check=True)
                else:
                    shutil.copyfile(silent, staged)
                if not staged.is_file() or staged.stat().st_size == 0:
                    raise RuntimeError('Renderer did not produce a nonempty video')
                os.replace(staged, target)
            result.update(status='rendered', frames=len(body))
            del body, face, arrays
            print(f'[{index}/{len(jobs)}] OK {target}', flush=True)
        except Exception as exc:
            result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            print(f'[{index}/{len(jobs)}] FAILED {job["npz"]}: {exc}', file=sys.stderr, flush=True)
        finally:
            report.append(result)
            (dest / 'render_report.json').write_text(json.dumps(
                {'settings': vars(args), 'files': report}, indent=2, ensure_ascii=False), encoding='utf-8')
            torch.cuda.empty_cache()
    failures = sum(r['status'] == 'failed' for r in report)
    print(f'Done: {len(report)} files, {failures} failed; report: {dest / "render_report.json"}')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
