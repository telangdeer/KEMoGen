import json
import torch
from torch.utils import data
import numpy as np
import librosa
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.motion_io import beat_format_load, MASK_DICT
from utils.expression_stats import load_expression_stats


WAV_ROOT   = "./BEAT2/beat_english_v2.0.0/wave16k"  # 输入音频文件的根目录
OUT_ROOT   = "./datasets/fbanks"  # 输出的 fbank 特征保存目录
NPZ_ROOT   = "./BEAT2/beat_english_v2.0.0/smplxflame_30"  # 输出的 npz 特征保存目录
SR         = 16000     # 采样率（Hz），必须与训练阶段一致
N_FFT      = 2048      # FFT窗口长度，用于计算频谱
HOP        = 128       # 帧移（每帧间隔采样点数）
N_MELS     = 128       # Mel 滤波器个数，对应频率维度
TARGET_LEN = 1024      # 目标时间帧长度，截断或补齐到此长度
FMIN       = 0.0       # Mel 滤波器最小频率（Hz）
FMAX       = None      # 最大频率（None表示默认Nyquist频率 = SR/2）
CENTER     = False     # librosa STFT 是否以帧为中心对齐，False表示从起始点切帧
POWER      = 2.0       # 功率谱指数，2 表示能量谱
OVERWRITE  = True     # 若输出文件存在，是否重新覆盖生成
stride = 80
motion_length = 250


class BEAT2Dataset(data.Dataset):
    def __init__(self, cfg, split):
        self.cfg = cfg
        vid_meta = []
        for data_meta_path in cfg.data.meta_paths:
            vid_meta.extend(json.load(open(data_meta_path, "r")))
        self.vid_meta = [item for item in vid_meta if item.get("mode") == split]
        self.mean = 0
        self.std = 1
        self.joint_mask = MASK_DICT[cfg.model.joint_mask] if cfg.model.joint_mask is not None else None
        self.data_list = self.vid_meta
        self.fps = cfg.model.pose_fps
        self.audio_sr = cfg.model.audio_sr
        self.clip_global_dir = getattr(cfg.data, "clip_global_dir", r"./datasets/clip_embeddings_512_new/")
        self.clip_token_dir = getattr(cfg.data, "clip_token_dir", r"./datasets/clip_embeddings_(77,512)_new/")
        self.expression_mean = None
        self.expression_std = None
        if getattr(cfg.data, "expression_norm", False):
            self.expression_mean, self.expression_std = load_expression_stats(
                cfg.data.expression_stats_path,
                cfg.model.expression_dim,
            )

    def __len__(self):
        return len(self.data_list)
    
    @staticmethod
    def normalize(motion, mean, std):
        return (motion - mean) / (std + 1e-7)
    
    @staticmethod
    def inverse_normalize(motion, mean, std):
        return motion * std + mean

    def __getitem__(self, item):
        data_item = self.data_list[item]
        smplx_data = beat_format_load(data_item["motion_path"], mask=self.joint_mask)
        sdx, edx = data_item["start_idx"], data_item["end_idx"]
        motion = smplx_data["poses"][sdx:edx]
        SMPLX_FPS = 30
        downsample_factor = SMPLX_FPS // self.fps
        motion = motion[::downsample_factor]
        motion = self.normalize(motion, self.mean, self.std)
        
        audio, _ = librosa.load(data_item["audio_path"], sr=self.audio_sr)
        sdx_audio = sdx * int((1 / SMPLX_FPS) * self.audio_sr)
        edx_audio = edx * int((1 / SMPLX_FPS) * self.audio_sr)
        audio = audio[sdx_audio:edx_audio]

        motion_tensor = torch.from_numpy(motion).float()
        audio_tensor = torch.from_numpy(audio).float()
       
        return dict(
            motion=motion_tensor,
            audio=audio_tensor, 
        )

class BEAT2DatasetEmoDit(BEAT2Dataset):
    def __init__(self, cfg, split):
        super().__init__(cfg, split)

    def __getitem__(self, item):
        data_item = self.data_list[item]
        smplx_data = beat_format_load(data_item["motion_path"], mask=None)
        sdx, edx = data_item["start_idx"], data_item["end_idx"]
        motion = smplx_data["poses"][sdx:edx]
        expressions = smplx_data["expressions"][sdx:edx]
        if self.expression_mean is not None:
            expressions = (expressions - self.expression_mean) / self.expression_std
        trans = smplx_data["trans"][sdx:edx]
        foot_contact = np.load(data_item["motion_path"].replace("smplxflame_30", "footcontact").replace(".npz", ".npy"))[sdx:edx]
        
        emotion_latent_name = os.path.join(self.clip_global_dir, data_item["video_id"]+f"_{sdx}.npy")
        emotion_latent_name_77 = os.path.join(self.clip_token_dir, data_item["video_id"]+f"_{sdx}.npy")

        emotionmotion_global = np.load(emotion_latent_name)
        emotionmotion_token = np.load(emotion_latent_name_77)

        SMPLX_FPS = 30
        downsample_factor = SMPLX_FPS // self.fps
        motion = motion[::downsample_factor]
        motion = self.normalize(motion, self.mean, self.std)
        
        audio, _ = librosa.load(data_item["audio_path"], sr=self.audio_sr)
        sdx_audio = sdx * int((1 / SMPLX_FPS) * self.audio_sr)
        edx_audio = edx * int((1 / SMPLX_FPS) * self.audio_sr)
        audio = audio[sdx_audio:edx_audio]
             
        motion_tensor = torch.from_numpy(motion).float()
        audio_tensor = torch.from_numpy(audio).float()
        expressions_tesnor = torch.from_numpy(expressions).float()
        trans_tensor = torch.from_numpy(trans).float()
        foot_contact_tensor = torch.from_numpy(foot_contact).float()
        # print(trans_tensor.shape, foot_contact_tensor.shape)
        emotion =  data_item["emotion"]  
        emotion = int(emotion.split('_')[0]) 
        emotion = torch.tensor(emotion).long()

        video_id = data_item["video_id"]
        speaker_id = int(video_id.split('_')[0])
        speaker_id = torch.tensor(speaker_id).long().repeat(1)
        
        return dict(
            motion=motion_tensor, # 165
            audio=audio_tensor, # 34311
            expressions=expressions_tesnor, # 100
            trans=trans_tensor, # 3
            foot_contact=foot_contact_tensor,# 4
            emotion=emotion,# 0-7
            speaker_id=speaker_id, # 都为2
            emotionmotion_global = emotionmotion_global, #512维向量
            emotionmotion_token = emotionmotion_token # (77,512)维向量
        )
