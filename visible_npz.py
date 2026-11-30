# -*- coding: utf-8 -*-
"""
脚本功能总览：
1) 从音频(.wav)推理生成全身+面部的三维人体动作（含全局位移与表情），
2) 将结果保存为 .npz（BEAT格式），
3) 可选：生成2D骨架视频（face-only / full-body）并把音频合成进去，
4) 可选：用SMPL-X渲染三维视频（需本地模型文件）。

主要组件：
- utils.fast_render / npz2pose：快速2D/3D可视化
"""

import os
import argparse
import torch
import torch.nn.functional as F
from torchvision.io import write_video

import librosa
import time
import numpy as np
from tqdm import tqdm
from utils.motion_io import beat_format_save
from utils import fast_render
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

def visualize_one_test(npz_path, audio_path=None, nopytorch3d=False):
    """
    作用：对单个 .npz 动作结果做可视化（2D骨架 + 可选音频；以及3D SMPL-X 渲染）。

    参数：
        npz_path     : 要可视化的 .npz 文件路径
        audio_path   : 可选，原始音频路径；提供时会把音频合成到视频里
        nopytorch3d  : 若为 True，则跳过基于 pytorch3d 的2D骨架渲染（只做后续fast_render）
    """
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"npz file not found: {npz_path}")

    motion_dict = np.load(npz_path, allow_pickle=True)
    save_dir = os.path.dirname(npz_path)
    base_path = os.path.splitext(npz_path)[0]

    if not nopytorch3d:
        # --- 基于 utils.npz2pose 的简易2D渲染（pytorch3d依赖） ---
        from utils.npz2pose import render2d

        # 仅面部的2D可视化
        v2d_face = render2d(motion_dict, (512, 512), face_only=True, remove_global=True)
        face_video_path = base_path + "_2dface.mp4"
        write_video(face_video_path, v2d_face.permute(0, 2, 3, 1), fps=30)

        # 如果提供了音频，则合成音频
        if audio_path is not None and os.path.exists(audio_path):
            fast_render.add_audio_to_video(
                face_video_path,
                audio_path,
                base_path + "_2dface_audio.mp4"
            )

        # 全身2D可视化
        v2d_body = render2d(motion_dict, (720, 480), face_only=False, remove_global=True)
        body_video_path = base_path + "_2dbody.mp4"
        write_video(body_video_path, v2d_body.permute(0, 2, 3, 1), fps=30)

        # 如果提供了音频，则合成音频
        if audio_path is not None and os.path.exists(audio_path):
            fast_render.add_audio_to_video(
                body_video_path,
                audio_path,
                base_path + "_2dbody_audio.mp4"
            )

    # --- 3D快速渲染 ---
    # 有音频时传音频，没有音频时传 None
    fast_render.render_one_sequence_with_face(
        npz_path,
        save_dir,
        audio_path if (audio_path is not None and os.path.exists(audio_path)) else None,
        model_folder="./evaltools/smplx_models/"
    )


if __name__ == "__main__":
  
   
    audio_path = r"./BEAT2/beat_english_v2.0.0/wave16k/2_scott_0_1_1.wav"
    npz_path = r"./BEAT2/beat_english_v2.0.0/smplxflame_30/3_solomon_0_81_81.npz"
    visualize_one_test(npz_path,audio_path,True)




    # # #0_1_1    0_2_2    0_3_3   0_4_4   0_5_5   0_6_6    0_7_7     0_8_8  0_65_65开心   0_81_81伤心   
    # # # 0_87_87contempt   0_95_95surprise  0_111_111disgust   0_103_103 fear
    # audio_path = r"./BEAT2/beat_english_v2.0.0/wave16k/2_scott_0_103_103.wav"
    # save_folder = r"./outputs/inference/window_infer_eval/KEMoGen_expr_ket_full/seed8013_20260902_075930"
    # list = ["0_1_1","0_2_2","0_3_3","0_4_4","0_5_5", "0_6_6" ,"0_7_7","0_8_8" ,"0_65_65" ,"0_73_73" ,"0_81_81" ,"0_87_87" ,"0_95_95","0_111_111","0_103_103"]
    # for i in list:
    #     audio_path = r"./BEAT2/beat_english_v2.0.0/wave16k/2_scott_"+i+".wav"
    #     # npz_path = r"./other/KEMoGen/"+i+"_output.npz"
    #     # npz_path = r"./other/Global_Diff/2_scott_"+i+".npz"
    #     # npz_path = save_folder + "/2_scott_"+i+"_output.npz"
    #     npz_path = save_folder + "/2_scott_"+i+"_output.npz"
    #     visualize_one_test(npz_path,audio_path,True)
    #     # visualize_one(save_folder, audio_path, True)
    
