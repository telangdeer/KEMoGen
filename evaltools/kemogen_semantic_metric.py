"""KEMoGen semantic motion metrics.

This module contains KEMoGen semantic metrics used by
KEMoGen evaluation, rewritten as a local project dependency:

- L1Diversity: frame-wise diversity over flattened joint positions.
- BeatAlignment: audio/motion beat alignment on SMPL-X joint trajectories.

The aliases ``L1div`` and ``alignment`` are kept for compatibility with older
scripts that used the previous class names.
"""

import math

import librosa
import numpy as np
from scipy.signal import argrelextrema


class L1Diversity:
    def __init__(self):
        self.counter = 0
        self.sum = 0.0

    def run(self, results):
        results = np.asarray(results, dtype=np.float32)
        if results.size == 0:
            return
        self.counter += results.shape[0]
        mean = np.mean(results, axis=0, keepdims=True)
        self.sum += float(np.sum(np.abs(results - mean)))

    def avg(self):
        return self.sum / self.counter if self.counter else 0.0

    def reset(self):
        self.counter = 0
        self.sum = 0.0


class BeatAlignment:
    def __init__(self, sigma, order, mean_velocity=None, upper_body=None, threshold=0.3):
        self.sigma = sigma
        self.order = order
        self.upper_body = upper_body or [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
        self.mean_velocity = mean_velocity
        self.threshold = threshold

    def load_audio(self, wave, t_start=None, t_end=None, without_file=False, sr_audio=16000):
        hop_length = 512
        if without_file:
            y = wave
        else:
            y, _ = librosa.load(wave, sr=sr_audio)
        short_y = y[t_start:t_end] if t_start is not None else y
        short_y = np.asarray(short_y, dtype=np.float32)
        return librosa.onset.onset_detect(
            y=short_y,
            sr=sr_audio,
            hop_length=hop_length,
            units="time",
        )

    def load_pose(self, pose, t_start, t_end, pose_fps, without_file=False):
        if without_file:
            data_each_file = np.asarray(pose, dtype=np.float32)
        else:
            rows = []
            with open(pose, "r", encoding="utf-8") as f:
                for i, line_data in enumerate(f.readlines()):
                    if i < 432:
                        continue
                    line_data_np = np.fromstring(line_data, sep=" ")
                    if pose_fps == 15 and i % 2 == 0:
                        continue
                    rows.append(np.concatenate([line_data_np[30:39], line_data_np[112:121]], axis=0))
            data_each_file = np.asarray(rows, dtype=np.float32)

        joints = data_each_file.transpose(1, 0)
        dt = 1 / pose_fps
        init_vel = (joints[:, 1:2] - joints[:, :1]) / dt
        middle_vel = (joints[:, 2:] - joints[:, :-2]) / (2 * dt)
        final_vel = (joints[:, -1:] - joints[:, -2:-1]) / dt
        vel = np.concatenate([init_vel, middle_vel, final_vel], axis=1)
        vel = vel.transpose(1, 0).reshape(data_each_file.shape[0], -1, 3)

        velocity_norm = np.linalg.norm(vel, axis=2)
        if self.mean_velocity is not None:
            velocity_norm = velocity_norm / self.mean_velocity
        else:
            max_vel = max(float(np.max(velocity_norm)), 1e-8)
            velocity_norm = velocity_norm / max_vel

        beat_vel_all = []
        for i in range(velocity_norm.shape[1]):
            vel_mask = np.where(velocity_norm[:, i] > self.threshold)[0]
            beat_vel = argrelextrema(velocity_norm[t_start:t_end, i], np.less, order=self.order)[0]
            beat_vel_all.append(np.asarray([j for j in beat_vel if j in vel_mask], dtype=np.int64))
        return beat_vel_all

    @staticmethod
    def motion_frames2time(vel, offset, pose_fps):
        return vel / pose_fps + offset

    @staticmethod
    def gahr(motion_beats, audio_beats, sigma):
        if len(audio_beats) == 0:
            return 0.0
        if len(motion_beats) == 0:
            return 0.0
        dis_all_b2a = 0.0
        for audio_beat in audio_beats:
            l2_min = min(abs(motion_beat - audio_beat) for motion_beat in motion_beats)
            dis_all_b2a += math.exp(-(l2_min ** 2) / (2 * sigma ** 2))
        return dis_all_b2a / len(audio_beats)

    def calculate_align(self, audio_beats, motion_beats, pose_fps=30):
        scores = []
        for idx, beat_each in enumerate(motion_beats):
            if idx not in self.upper_body:
                continue
            pose_beats = self.motion_frames2time(beat_each, 0, pose_fps)
            scores.append(self.gahr(pose_beats, audio_beats, self.sigma))
        return sum(scores) / len(scores) if scores else 0.0


# Backward-compatible names used by older evaluation scripts.
L1div = L1Diversity
alignment = BeatAlignment
