"""Create BEAT2 window metadata without copying dataset contents."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='all_speaker/config.yaml')
    parser.add_argument('--beat2-root', default='BEAT2/beat_english_v2.0.0')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    speakers = set(int(x) for x in getattr(cfg.model, 'speaker_ids', [2]))
    root = Path(args.beat2_root)
    output = Path(args.output or cfg.data.meta_paths[0])
    if output.exists():
        raise FileExistsError(f'Refusing to replace metadata: {output}')
    rows = []
    with (root / 'train_test_split.csv').open() as stream:
        split = list(csv.DictReader(stream))
    for entry in split:
        video_id = entry['id']
        if int(video_id.split('_')[0]) not in speakers or entry['type'] == 'additional':
            continue
        motion = root / 'smplxflame_30' / f'{video_id}.npz'
        audio = root / 'wave16k' / f'{video_id}.wav'
        if not audio.is_file():
            raise FileNotFoundError(audio)
        with np.load(motion, allow_pickle=False) as data:
            length = len(data['poses'])
        with (root / 'csv' / f'{video_id}.csv').open() as stream:
            emotion = next(csv.reader(stream))[0]
        # Match the original preprocessing's exclusive final-start convention.
        for start in range(0, length - int(cfg.model.pose_length), int(cfg.model.stride)):
            rows.append(dict(video_id=video_id, motion_path=str(motion), audio_path=str(audio),
                             mode=entry['type'], start_idx=start,
                             end_idx=start + int(cfg.model.pose_length), emotion=emotion))
    if not rows:
        raise ValueError('No windows matched the configured speakers')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2))
    print(f'Saved {len(rows)} windows for {len(speakers)} configured speakers to {output}')


if __name__ == '__main__':
    main()
