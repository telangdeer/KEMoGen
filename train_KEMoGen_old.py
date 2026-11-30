# ---------------------- 常用 Python 内置模块 ----------------------
import os                     # 文件与路径操作
import shutil                 # 文件/目录复制与移动
import argparse               # 命令行参数解析
import random                 # 随机数
import numpy as np            # 数值计算
from datetime import datetime # 时间格式化
from tqdm import tqdm          # 进度条
import importlib               # 动态导入模块
import copy                    # 数据拷贝
import librosa                 # 音频加载与处理
from pathlib import Path       # 路径操作
import json                    # 读取/保存 JSON
import time                    # 时间统计

# ---------------------- PyTorch 深度学习相关 ----------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP # 多卡分布式训练

# ---------------------- 训练调度与配置 ----------------------
import wandb                          # 可视化与实验记录工具
from diffusers.optimization import get_scheduler  # 学习率调度器
from omegaconf import OmegaConf       # YAML 配置文件管理

# ---------------------- 本项目相关工具与模块 ----------------------
from evaltools.mertic import FGD, BC, L1div, LVDFace, MSEFace  # 评估指标
from evaltools.kemogen_semantic_metric import BeatAlignment, L1Diversity
import smplx
from utils.motion_io import beat_format_load, beat_format_save, MASK_DICT, recover_from_mask
from utils.panto_ket import (
    emotion_id_from_raw,
    get_panto_centroid_representatives,
    load_panto_condition,
    print_panto_representatives,
    write_panto_representatives,
)
import utils.rotation_conversions as rc
from utils import fast_render
from utils.motion_rep_transfer import get_motion_rep_numpy

# ---------------------- 模型定义 ----------------------


from models import KEMoGen_old

from models import MotionEmotionClassifier # 情感分类器

# from models.auto import motion_autoencoder
import matplotlib.pyplot as plt

T = 1000

import csv
os.environ['NCCL_ASYNC_ERROR_HANDLING'] = '1'


KEMOGEN_SMPLX_MODEL_CANDIDATES = [
    Path("./evaltools/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz"),
    Path("./evaltools/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz"),
    Path("./BEAT2/beat_english_v2.0.0/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz"),
    Path("evaltools/smplx_models/smplx/SMPLX_NEUTRAL_2020.npz"),
]
KEMOGEN_MEAN_VEL_CANDIDATES = [
    Path("./BEAT2/beat_english_v2.0.0/weights/mean_vel_smplxflame_30.npy"),
    Path("./BEAT2/beat_english_v2.0.0/weights/mean_vel_smplxflame_30.npy"),
    Path("BEAT2/beat_english_v2.0.0/weights/mean_vel_smplxflame_30.npy"),
]


def _first_existing_path(candidates, label):
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{label} not found. Tried: {[str(p) for p in candidates]}")


def _smplx_root_from_model_file(model_file):
    path = Path(model_file)
    if path.parent.name.lower() == "smplx":
        return path.parent.parent
    if path.name.lower() == "smplx":
        return path.parent
    return path.parent


def _create_kemogen_smplx_model(device):
    model_file = _first_existing_path(KEMOGEN_SMPLX_MODEL_CANDIDATES, "SMPL-X model")
    model_root = _smplx_root_from_model_file(model_file)
    model = smplx.create(
        str(model_root),
        model_type="smplx",
        gender="NEUTRAL_2020",
        use_face_contour=False,
        num_betas=300,
        num_expression_coeffs=100,
        ext="npz",
        use_pca=False,
    ).eval().to(device)
    return model, model_file


def _expanded_betas(betas, t, device):
    betas_np = np.asarray(betas, dtype=np.float32).reshape(-1, 300)
    return torch.from_numpy(betas_np[:1]).float().to(device).expand(t, -1)


def _kemogen_joints_55(smplx_model, poses, betas, device, batch_size=512):
    outs = []
    poses = np.asarray(poses, dtype=np.float32)
    for start in range(0, poses.shape[0], batch_size):
        end = min(start + batch_size, poses.shape[0])
        pose_t = torch.from_numpy(poses[start:end]).float().to(device)
        t = end - start
        zeros_trans = torch.zeros((t, 3), dtype=torch.float32, device=device)
        zeros_expr = torch.zeros((t, 100), dtype=torch.float32, device=device)
        with torch.no_grad():
            out = smplx_model(
                betas=_expanded_betas(betas, t, device),
                transl=zeros_trans,
                expression=zeros_expr,
                jaw_pose=pose_t[:, 66:69],
                global_orient=pose_t[:, :3],
                body_pose=pose_t[:, 3:66],
                left_hand_pose=pose_t[:, 75:120],
                right_hand_pose=pose_t[:, 120:165],
                return_joints=True,
                leye_pose=pose_t[:, 69:72],
                reye_pose=pose_t[:, 72:75],
            )
        outs.append(out["joints"].detach().cpu().numpy().reshape(t, -1)[:, :55 * 3])
    return np.concatenate(outs, axis=0)


def init_kemogen_semantic_bc_div(device, cfg):
    mean_vel_path = _first_existing_path(KEMOGEN_MEAN_VEL_CANDIDATES, "KEMoGen semantic mean velocity")
    avg_vel = np.load(str(mean_vel_path)).reshape(-1)
    if avg_vel.shape[0] != 55:
        raise ValueError(f"KEMoGen BC expects 55 mean velocity values, got {avg_vel.shape} from {mean_vel_path}")
    smplx_model, smplx_model_path = _create_kemogen_smplx_model(device)
    aligner = BeatAlignment(
        getattr(cfg.validation, "bc_sigma", 0.3),
        getattr(cfg.validation, "bc_order", 7),
        mean_velocity=avg_vel,
        upper_body=[3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    )
    print("[KEMoGen Semantic Eval] BC/DIV enabled; metric=evaltools.kemogen_semantic_metric")
    print(f"[KEMoGen Semantic Eval] SMPL-X={smplx_model_path}; mean_vel={mean_vel_path}")
    return {
        "aligner": aligner,
        "div": L1Diversity(),
        "smplx_model": smplx_model,
        "batch_size": getattr(cfg.validation, "smplx_batch_size", 512),
        "pose_fps": getattr(cfg.model, "pose_fps", 30),
        "audio_sr": getattr(cfg.data, "audio_sr", 16000),
        "align_mask": getattr(cfg.validation, "align_mask", 60),
        "bc_sum": 0.0,
        "bc_counter": 0,
    }


def reset_kemogen_semantic_bc_div(evaluator):
    evaluator["bc_sum"] = 0.0
    evaluator["bc_counter"] = 0
    evaluator["div"].reset()


def kemogen_semantic_bc_div_update(evaluator, audio_path, motion_pred_np, betas, device):
    t = motion_pred_np.shape[0]
    align_mask = evaluator["align_mask"]
    pose_fps = evaluator["pose_fps"]
    audio_sr = evaluator["audio_sr"]
    joints_pred = _kemogen_joints_55(
        evaluator["smplx_model"], motion_pred_np, betas, device, evaluator["batch_size"]
    )
    evaluator["div"].run(joints_pred.copy())
    if t <= 2 * align_mask:
        return
    audio, sr = librosa.load(audio_path)
    if sr != audio_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=audio_sr)
    audio_eval = audio[: int(audio_sr / pose_fps * t)]
    a_offset = int(align_mask * (audio_sr / pose_fps))
    onset = evaluator["aligner"].load_audio(
        audio_eval,
        a_offset,
        len(audio_eval) - a_offset,
        without_file=True,
        sr_audio=audio_sr,
    )
    beat = evaluator["aligner"].load_pose(
        joints_pred,
        align_mask,
        t - align_mask,
        pose_fps,
        without_file=True,
    )
    bc = float(evaluator["aligner"].calculate_align(onset, beat, pose_fps))
    weight = t - 2 * align_mask
    evaluator["bc_sum"] += bc * weight
    evaluator["bc_counter"] += weight


def kemogen_semantic_bc_avg(evaluator):
    return evaluator["bc_sum"] / evaluator["bc_counter"] if evaluator["bc_counter"] else float("nan")


def kemogen_semantic_div_avg(evaluator):
    return evaluator["div"].avg() if evaluator["div"].counter else float("nan")

# 评估情感分类
def evaluate_window_level(gen_dir, model, device, window_size=250):


    total_window_correct = 0
    total_window_count = 0

    files = [f for f in os.listdir(gen_dir) if f.endswith('.npz')]
    print(f"检测到 {len(files)} 个文件，将按 {window_size} 帧无重叠切分窗口进行测评...")

    with torch.no_grad():
        for file_name in tqdm(files):
            # A. 加载动作数据 [T, 165]
            data = np.load(os.path.join(gen_dir, file_name))
            # data = np.load(os.path.join(gen_dir, file_name))
            # 添加这一行查看所有可用的 key
            print(f"文件 {file_name} 中的 keys: {data.files}")
            motion = data['poses']

            new_name = file_name.replace("_output.npz",".csv")
            emotion_path = os.path.join("./BEAT2/beat_english_v2.0.0/csv",new_name)
            with open(emotion_path, 'r', newline='', encoding='utf-8') as file:
                reader = csv.reader(file)
                first_row = next(reader)  # 读取第一行
                gt_label = first_row[0]  # 假设情感标签在第yi列
                gt_label = int(gt_label.split('_')[0])
                print(gt_label)
            T = motion.shape[0]
            num_windows = T // window_size # 计算该文件能切出多少个完整窗口

            if num_windows == 0:
                # 处理不足 250 帧的情况：补零
                pad = np.zeros((window_size, 165))
                pad[:T] = motion
                input_tensor = torch.from_numpy(pad).float().unsqueeze(0).to(device)
                logits = model(input_tensor)
                pred = torch.argmax(logits, dim=1).item()
                if pred == gt_label: total_window_correct += 1
                total_window_count += 1
            else:
                # C. 遍历所有非重叠窗口
                for i in range(num_windows):
                    start = i * window_size
                    end = start + window_size
                    window_data = motion[start:end]

                    # 归一化提醒：如果训练时用了 mean/std，此处需处理
                    # window_data = (window_data - mean) / std

                    input_tensor = torch.from_numpy(window_data).float().unsqueeze(0).to(device)
                    logits = model(input_tensor)
                    pred = torch.argmax(logits, dim=1).item()

                    # 统计每个窗口的正确性
                    if pred == gt_label:
                        total_window_correct += 1
                    total_window_count += 1

    # 2. 计算最终准确率
    final_accuracy = total_window_correct / total_window_count if total_window_count > 0 else 0

    print("\n" + "="*40)
    print(f"测评结果 (Window-level)")
    print(f"总处理窗口数: {total_window_count}")
    print(f"正确预测数: {total_window_correct}")
    print(f"全窗口平均准确率: {final_accuracy:.4f}")
    print("="*40)
    return final_accuracy
# ---------------------------------  train,val,test fn here --------------------------------- #
def inference_fn(cfg, model, device, test_path, save_path, **kwargs):
    """
    推理函数 - 使用训练好的模型生成手势运动数据

    参数:
        cfg: 配置文件对象
        model: 训练好的模型 (可能是DDP包装的)
        device: 计算设备
        test_path: 测试数据元文件路径列表
        save_path: 生成结果保存路径
        **kwargs: 其他参数，必须包含 motion_vq
    """

    # 如果是DDP模型，获取原始模型（去掉分布式包装）
    actual_model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    actual_model.to(device)
    actual_model.eval()  # 设置为评估模式

    disentangle_model = kwargs.get("disentangle_model",None)
    text_embedding = kwargs.get("text_embedding",None)
    split_name = kwargs.get("split_name", "test")
    max_sequences = kwargs.get("max_sequences", None)
    panto_train_global_dir = kwargs.get("panto_train_global_dir", r"./datasets/clip_embeddings_global_ket")
    panto_train_token_dir = kwargs.get("panto_train_token_dir", r"./datasets/clip_embeddings_token_ket")
    panto_metadata = kwargs.get("panto_metadata", r"./datasets/clip_ket_visualization/clip_ket_metadata.csv")
    panto_split_csv = kwargs.get("panto_split_csv", r"./BEAT2/beat_english_v2.0.0/train_test_split.csv")
    panto_speaker = str(kwargs.get("panto_speaker", "2"))
    panto_train_split = kwargs.get("panto_train_split", "train")
    panto_exclude_split_type = kwargs.get("panto_exclude_split_type", "additional")
    panto_representative_dir = kwargs.get("panto_representative_dir", os.path.join(save_path, "representatives"))
    ddim_steps = kwargs.get("ddim_steps", None)
    ddim_eta = kwargs.get("ddim_eta", 0.0)
    guidance_scale = kwargs.get("guidance_scale", 1)
    # 加载测试数据列表
    print("Loading Panto-style centroid KET representatives...")
    panto_reps = get_panto_centroid_representatives(
        panto_train_global_dir,
        panto_train_token_dir,
        panto_metadata,
        panto_split_csv,
        panto_speaker,
        panto_train_split,
        panto_exclude_split_type,
    )
    write_panto_representatives(panto_representative_dir, panto_reps)
    print_panto_representatives(panto_reps)

    test_list = []
    for data_meta_path in test_path:
        test_list.extend(json.load(open(data_meta_path, "r")))

    # 过滤出测试模式的数据
    test_list = [item for item in test_list if item.get("mode") == split_name]

    # 去重：确保每个video_id只出现一次
    seen_ids = set()
    test_list = [item for item in test_list if not (item["video_id"] in seen_ids or seen_ids.add(item["video_id"]))]
    if max_sequences is not None:
        test_list = test_list[:max_sequences]
    # test_list = [
    #     {
    #         'video_id': '2_scott_0_103_103',
    #         'motion_path': './BEAT2/beat_english_v2.0.0/smplxflame_30/2_scott_0_103_103.npz',
    #         'audio_path': './BEAT2/beat_english_v2.0.0/wave16k/2_scott_0_103_103.wav',
    #         'mode': 'test',
    #         'start_idx': 0,
    #         'end_idx': 64,
    #         'emotion': '06_fear'
    #     },
    #     {
    #         'video_id': '2_scott_0_1_1',
    #         'motion_path': './BEAT2/beat_english_v2.0.0/smplxflame_30/2_scott_0_1_1.npz',
    #         'audio_path': './BEAT2/beat_english_v2.0.0/wave16k/2_scott_0_1_1.wav',
    #         'mode': 'test',
    #         'start_idx': 0,
    #         'end_idx': 64,
    #         'emotion': '00_netural'
    #     }
    # ]

    save_list = []  # 保存生成文件的信息
    start_time = time.time()
    total_length = 0  # 总帧数统计

    # 音频参数
    audio_samples_per_frame = cfg.audio_sr / cfg.pose_fps
    audio_segment_length = int(round(cfg.test_length * audio_samples_per_frame))

    # 遍历每个测试文件进行推理
    for test_file in tqdm(test_list, desc="Testing"):

        # 1. 加载音频数据
        audio, _ = librosa.load(test_file["audio_path"], sr=cfg.audio_sr)
        audio_tensor = torch.from_numpy(audio).to(device).unsqueeze(0)  # [1, audio_length]
        print("audio shape:", audio_tensor.shape)

        # 2. 滑动窗口处理完整音频
        total_audio_length = audio_tensor.shape[1]
        num_segments = total_audio_length // audio_segment_length  # 计算完整片段数量
        remainder = total_audio_length % audio_segment_length  # 剩余长度



        emotion_id = emotion_id_from_raw(test_file["emotion"])
        emotion = torch.tensor(emotion_id).long().repeat(1).to(device)
        text_global, text_token = load_panto_condition(panto_reps[emotion_id], device)

        video_id = test_file["video_id"]
        speaker_id = int(video_id.split('_')[0])
        speaker_id = torch.tensor(speaker_id).long().repeat(1).to(device)
        speaker_id = torch.zeros_like(speaker_id)

        all_generated_motions = []
        all_generated_expressions = []
        all_generated_trans = []
        # 处理每个完整的34112音频片段
        for seg_idx in range(num_segments):
            audio_start = seg_idx * audio_segment_length
            audio_end = audio_start + audio_segment_length
            audio_segment = audio_tensor[:, audio_start:audio_end].to(device)  # [1, 34112]
            # 对当前音频片段进行推理，生成frame帧运动
            all_motion, expression = actual_model.inference(
                audio=audio_segment,
                speaker_id=speaker_id,
                num_frames=cfg.test_length,
                text_global_embedding=text_global,
                text_token_embedding=text_token,
                emotion_id=emotion,
                guidance_scale=guidance_scale,
                ddim_steps=ddim_steps,
                ddim_eta=ddim_eta,
            )
            motion = all_motion[ :, : , :165]
            trans = all_motion[ :, : , 165:168]
            all_generated_expressions.append(expression)
            all_generated_motions.append(motion)
            all_generated_trans.append(trans)

        # 处理剩余部分（如果有）
        if remainder > 0:
            # 用零填充到cfg.model.test_length * audio_samples_per_frame长度
            padding_length = audio_segment_length - remainder
            last_segment = torch.cat([
                audio_tensor[:, -remainder:],  # 剩余部分
                torch.zeros(1, padding_length, device=device)  # 零填充
            ], dim=1)
            # 对当前音频片段进行推理，生成frame帧运动
            all_motion, expression = actual_model.inference(
                audio=last_segment,
                speaker_id=speaker_id,
                num_frames=cfg.test_length,
                text_global_embedding=text_global,
                text_token_embedding=text_token,
                emotion_id=emotion,
                guidance_scale=guidance_scale,
                ddim_steps=ddim_steps,
                ddim_eta=ddim_eta,
            )
            real_frames = max(
                1,
                min(
                    cfg.test_length,
                    int(round(remainder / audio_samples_per_frame)),
                ),
            )
            motion = all_motion[:, :real_frames, :165]
            expression = expression[:, :real_frames]
            trans = all_motion[:, :real_frames, 165:168]
            all_generated_expressions.append(expression)
            all_generated_motions.append(motion)
            all_generated_trans.append(trans)

        # 3. 拼接所有生成的运动数据
        if all_generated_motions:
            motion_pred = torch.cat(all_generated_motions, dim=1)  # [1, total_frames, dim]
        else:
            motion_pred = torch.zeros(1, 0, 165, device=device)

        if all_generated_expressions:
            expressions_pred = torch.cat(all_generated_expressions, dim=1)  # [1, total_frames, dim]
        if all_generated_trans:
            trans_pred = torch.cat(all_generated_trans, dim=1)  # [1, total_frames, dim]


        print(f"生成的运动数据形状: {motion_pred.shape}")

        # 4. 后处理和数据转换
        t = motion_pred.shape[1]  # 序列长度
        motion_pred_np = motion_pred.cpu().numpy().reshape(t, -1)  # 转numpy并reshape
        emotion_pred_np = expressions_pred.cpu().numpy().reshape(t, -1)  # 转numpy并reshape
        trans_pred_np = trans_pred.cpu().numpy().reshape(t, -1)  # 转numpy并reshape

        print(f"生成的运动数据Numpy形状: {motion_pred_np.shape}")
        # 5. 保存生成结果
        beat_format_save(os.path.join(save_path, f"{test_file['video_id']}_output.npz"),
                        motion_pred_np,
                        upsample=30//cfg.pose_fps,  # 上采样倍数
                        expressions=emotion_pred_np,
                        trans=trans_pred_np,
                        )

        # 6. 记录保存的文件信息
        rep = panto_reps[emotion_id]
        save_list.append({
            "audio_path": test_file["audio_path"],
            "motion_path": os.path.join(save_path, f"{test_file['video_id']}_output.npz"),
            "video_id": test_file["video_id"],
            "emotion_id": emotion_id,
            "ket_source_train_id": rep["source_train_id"],
            "ket_source_global_path": rep["source_global_path"],
            "ket_source_token_path": rep["source_token_path"],
        })

        total_length += t  # 累计总帧数

    # 7. 输出性能统计
    time_cost = time.time() - start_time
    print(f"\n cost {time_cost:.2f} seconds to generate {total_length / cfg.pose_fps:.2f} seconds of motion")

    return test_list, save_list  # 返回原始测试列表和生成文件列表

def train_val_fn(cfg, batch, model, device, mode="train", **kwargs):

    if mode == "train":
        model.train()
        kwargs["optimizer"].zero_grad()
    else:
        model.eval()

    model_ref = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model

    alphas_cumprod = model_ref.alphas_cumprod
    sqrt_alphas_cumprod = model_ref.sqrt_alphas_cumprod
    sqrt_one_minus_alphas_cumprod = model_ref.sqrt_one_minus_alphas_cumprod

    # 模型
    emotion_model = kwargs["emotion_model"]


    # ---------- 执行前向加噪 ----------
    def forward_add_noise(x, t):
        noise = torch.randn_like(x)
        sqrt_ac = sqrt_alphas_cumprod[t].view(x.size(0), 1, 1)
        sqrt_om = sqrt_one_minus_alphas_cumprod[t].view(x.size(0), 1, 1)
        x_t = sqrt_ac * x + sqrt_om * noise
        return x_t, noise




    motion_gt = batch["motion"].to(device)        # [B, t, 55*3]（axis-angle）
    audio =   batch["audio"].to(device)     #
    expressions_gt = batch["expressions"].to(device) # ([b, t, 100])


    trans = batch["trans"].to(device) # ([b, t, 3])
    foot_contact = batch["foot_contact"].to(device) # ([b, t, 4])
    speaker_id = batch["speaker_id"].to(device).long().view(-1)
    speaker_id = torch.zeros_like(speaker_id)
    emotion = batch["emotion"].to(device)  #
    text_global_embedding = batch["emotionmotion_global"].to(device).float()
    text_token_embedding = batch["emotionmotion_token"].to(device).float()

    if text_global_embedding.dim() == 3 and text_global_embedding.shape[1] == 1:
        text_global_embedding = text_global_embedding.squeeze(1)

    if text_token_embedding.dim() == 4 and text_token_embedding.shape[1] == 1:
        text_token_embedding = text_token_embedding.squeeze(1)
    assert text_global_embedding.dim() == 2, text_global_embedding.shape
    assert text_token_embedding.dim() == 3, text_token_embedding.shape
    assert speaker_id.dim() == 1, speaker_id.shape


    motion = torch.cat([motion_gt, trans,foot_contact], dim=2) # [B, t, 165+3+4]
    expressions = expressions_gt
    t=torch.randint(0,T,(motion_gt.size(0),)).to(device)  #生成随机t时刻
    motion,motion_noise = forward_add_noise(motion, t)  # Add noise to motion
    expressions,expressions_noise = forward_add_noise(expressions, t)  # Add noise to motion



    loss_fn = kwargs["loss_fn"].to(device)
    emotion_loss_fn = kwargs["loss_emotion"].to(device)


    mask_ratio = min(kwargs["iteration"] / (135 * 400), 1.0) * 0.95   # 经验公式：早期低mask、后期高mask



    all_motion_pred_noise, expression_pred_noise = model(
        all_motion=motion,
        expression=expressions,
        t=t,
        audio=audio,
        speaker_id=speaker_id,
        text_global_embedding=text_global_embedding,
        text_token_embedding=text_token_embedding,
        emotion_id=emotion,
    )
    ac = model_ref.alphas_cumprod[t].view(-1, 1, 1)
    motion0_pred = (motion - torch.sqrt(1 - ac) * all_motion_pred_noise) / torch.sqrt(ac)
    expr0_pred = (expressions - torch.sqrt(1 - ac) * expression_pred_noise) / torch.sqrt(ac)
    motion0_pred = motion0_pred[:, :, :165]  # 取前55*3维作为预测的姿态（axis-angle）

    use_emotion_loss = getattr(getattr(cfg, "ablation", {}), "use_emotion_loss", True)
    loss_dict = {
        "loss_motion": loss_fn(all_motion_pred_noise, motion_noise),
        "loss_expression": loss_fn(expression_pred_noise, expressions_noise),
    }
    if use_emotion_loss:
        logits = emotion_model(motion0_pred)
        loss_dict["emotion_loss"] = 0.001 * emotion_loss_fn(logits, emotion)
    else:
        loss_dict["emotion_loss"] = loss_dict["loss_motion"].new_zeros(())

    # 汇总总损失
    all_loss = sum(loss_dict.values())
    loss_dict["all"] = all_loss

    if mode == "train":
        # 可选的梯度裁剪（数值稳定）
        all_loss.backward()
        if cfg.solver.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.solver.max_grad_norm)
        kwargs["optimizer"].step()
        kwargs["lr_scheduler"].step()



    if mode =="val":



        # 将 axis-angle -> rot6d，以契合 VQ 的输入（通常 rot6d 更稳定）
        bs, t, jc = motion_gt.shape
        j = jc // 3
        motion_gt_6D = rc.axis_angle_to_rotation_6d(motion_gt.reshape(bs,t,j,3)).reshape(bs, t, j*6) #  [B, 64, 55*6]（axis-angle）
        motion0_pred_6D = rc.axis_angle_to_rotation_6d(motion0_pred.reshape(bs,t,j,3)).reshape(bs, t, j*6) #  [B, 64, 55*6]（axis-angle）

        kwargs["fgd_evaluator"].update(motion0_pred_6D, motion_gt_6D)
    return loss_dict

# ---------------------------------  utils fn here --------------------------------- #
def evaluation_fn(joint_mask, gt_list, pred_list, fgd_evaluator, bc_evaluator, l1_evaluator, device, lvd_evaluator, mse_evaluator,**kwargs):
    fgd_evaluator.reset()
    use_kemogen_semantic_bc_div = isinstance(bc_evaluator, dict)
    if use_kemogen_semantic_bc_div:
        reset_kemogen_semantic_bc_div(bc_evaluator)
    else:
        bc_evaluator.reset()
        l1_evaluator.reset()
    lvd_evaluator.reset()
    mse_evaluator.reset()

    emotion_model = kwargs.get("emotion_model",None)
    test_save_path = kwargs.get("test_save_path",None)

    for test_file in tqdm(gt_list, desc="Evaluation"):
        # only load selective joints
        pred_file = [item for item in pred_list if item["video_id"] == test_file["video_id"]][0]
        if not pred_file:
            print(f"Missing prediction for {test_file['video_id']}")
            continue
        print(test_file["motion_path"], pred_file["motion_path"])
        gt_dict = beat_format_load(test_file["motion_path"], joint_mask)
        pred_dict = beat_format_load(pred_file["motion_path"], joint_mask)

        motion_gt = gt_dict["poses"]
        motion_pred = pred_dict["poses"]
        expressions_gt = gt_dict["expressions"]
        expressions_pred = pred_dict["expressions"]
        betas = gt_dict["betas"]

        # 修复：先将numpy数组转换为PyTorch张量
        motion_pred_tensor = torch.from_numpy(motion_pred).float().to(device)
        motion_gt_tensor = torch.from_numpy(motion_gt).float().to(device)

        expressions_pred_tensor = torch.from_numpy(expressions_pred).float().to(device)
        expressions_gt_tensor = torch.from_numpy(expressions_gt).float().to(device)


        t = min(motion_gt.shape[0], motion_pred.shape[0])
        motion_gt_converted = motion_gt_tensor[:t]
        motion_pred_converted = motion_pred_tensor[:t]
        expressions_gt = expressions_gt[:t]
        expressions_pred = expressions_pred[:t]

        # 为了后续numpy操作，转换回numpy（如果需要）
        motion_pred_np = motion_pred_converted.cpu().numpy()
        motion_gt_np = motion_gt_converted.cpu().numpy()

        expressions_pred_np = expressions_pred_tensor.cpu().numpy()
        expressions_gt_np = expressions_gt_tensor.cpu().numpy()



        if use_kemogen_semantic_bc_div:
            kemogen_semantic_bc_div_update(bc_evaluator, test_file["audio_path"], motion_pred_np, betas, device)
        else:
            # Legacy training metric path, kept as fallback if a classic BC/L1div evaluator is passed.
            motion_position_pred = get_motion_rep_numpy(motion_pred_np, device=device, betas=betas)["position"] # t*55*3
            motion_position_pred = motion_position_pred.reshape(t, -1)
            audio_beat = bc_evaluator.load_audio(test_file["audio_path"], t_start=2 * 16000, t_end=int((t-60)/30*16000))
            motion_beat = bc_evaluator.load_motion(motion_position_pred, t_start=60, t_end=t-60, pose_fps=30, without_file=True)
            bc_evaluator.compute(audio_beat, motion_beat, length=t-120, pose_fps=30)
            l1_evaluator.compute(motion_position_pred)

        face_position_pred = get_motion_rep_numpy(motion_pred_np, device=device, expressions=expressions_pred, expression_only=True, betas=betas)["vertices"] # t -1
        face_position_gt = get_motion_rep_numpy(motion_gt_np, device=device, expressions=expressions_gt, expression_only=True, betas=betas)["vertices"]
        lvd_evaluator.compute(face_position_pred, face_position_gt)
        mse_evaluator.compute(face_position_pred, face_position_gt)

        # fgd requires rotation 6d representation
        # 使用已经转换到设备的张量
        motion_gt_for_fgd = motion_gt_tensor[:t].unsqueeze(0)
        motion_pred_for_fgd = motion_pred_converted.unsqueeze(0)

        # 如果需要6D表示，进行转换
        motion_gt_6d = rc.axis_angle_to_rotation_6d(motion_gt_for_fgd.reshape(1, t, 55, 3)).reshape(1, t, 55*6)
        motion_pred_6d = rc.axis_angle_to_rotation_6d(motion_pred_for_fgd.reshape(1, t, 55, 3)).reshape(1, t, 55*6)
        # print(f"motion_pred_6d.shape:{motion_pred_6d.shape}, motion_gt_6d.shape:{motion_gt_tensor.shape}")
        fgd_evaluator.update(motion_pred_6d, motion_gt_6d)

    emotion_acc = evaluate_window_level(
        test_save_path ,
        emotion_model,
        next(emotion_model.parameters()).device
    )
    metrics = {}
    metrics["fgd"] = fgd_evaluator.compute()
    if use_kemogen_semantic_bc_div:
        metrics["bc"] = kemogen_semantic_bc_avg(bc_evaluator)
        metrics["l1"] = kemogen_semantic_div_avg(bc_evaluator)
        metrics["div"] = metrics["l1"]
    else:
        metrics["bc"] = bc_evaluator.avg()
        metrics["l1"] = l1_evaluator.avg()
        metrics["div"] = metrics["l1"]
    metrics["lvd"] = lvd_evaluator.avg()
    metrics["mse"] = mse_evaluator.avg()
    metrics["emotion_acc"] = emotion_acc
    return metrics
def visualization_fn(pred_list, save_path, gt_list=None, only_check_one=True):
    if gt_list is None: # single visualization
        for i in range(len(pred_list)):
            fast_render.render_one_sequence(
                pred_list[i]["motion_path"],
                save_path,
                pred_list[i]["audio_path"],
                model_folder="./evaluation/smplx_models/",
            )
            if only_check_one: break
    else: # paired visualization, pad the translation
        for i in range(len(pred_list)):
            npz_pred = np.load(pred_list[i]["motion_path"], allow_pickle=True)
            gt_file = [item for item in gt_list if item["video_id"] == pred_list[i]["video_id"]][0]
            if not gt_file:
                print(f"Missing prediction for {pred_list[i]['video_id']}")
                continue
            npz_gt = np.load(gt_file["motion_path"], allow_pickle=True)
            t  = npz_gt["poses"].shape[0]
            np.savez(
                os.path.join(save_path, f"{pred_list[i]['video_id']}_transpad.npz"),
                betas=npz_pred['betas'][:t],
                poses=npz_pred['poses'][:t],
                expressions=npz_pred['expressions'][:t],
                trans=npz_pred["trans"][:t],
                model='smplx2020',
                gender='neutral',
                mocap_frame_rate=30,
            )
            fast_render.render_one_sequence(
                os.path.join(save_path, f"{pred_list[i]['video_id']}_transpad.npz"),
                gt_file["motion_path"],
                save_path,
                pred_list[i]["audio_path"],
                model_folder="./evaluation/smplx_models/",
            )
            if only_check_one: break

def log_test(model, metrics, iteration, best_mertics, best_iteration, cfg, local_rank, experiment_ckpt_dir, video_save_path=None):
    if local_rank == 0:
        print(f"\n Test Results at iteration {iteration}:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.10f}")
        append_metrics_csv(os.path.dirname(experiment_ckpt_dir), iteration, "test", metrics)
        if cfg.validation.wandb:
            for key, value in metrics.items():
                wandb.log({f"test/{key}": value}, step=iteration)
        if cfg.validation.wandb and cfg.validation.visualization:
            videos_to_log = []
            for filename in os.listdir(video_save_path):
                if filename.endswith(".mp4"):
                    videos_to_log.append(wandb.Video(os.path.join(video_save_path, filename)))
            if videos_to_log:
                wandb.log({"test/videos": videos_to_log}, step=iteration)
        if metrics["fgd"] < best_mertics:
            best_mertics = metrics["fgd"]
            best_iteration = iteration
            model.module.save_pretrained(os.path.join(experiment_ckpt_dir, "test_best"))
        # print(metrics, best_mertics, best_iteration)
        message = f"Current Test FGD: {metrics['fgd']:.4f} (Best: {best_mertics:.4f} at iteration {best_iteration})"
        log_metric_with_box(message)

         # ---- 新增：写入到文件 ----
        log_file = os.path.join(experiment_ckpt_dir, "test_metrics.log")
        with open(log_file, "a") as f:
            f.write(f"Iteration {iteration}\n")
            for key, value in metrics.items():
                f.write(f"{key}: {value:.10f}\n")
            f.write(f"{message}\n")
            f.write("-" * 50 + "\n")

    return best_mertics, best_iteration

def log_sample_val(model, metrics, iteration, best_mertics, best_iteration, cfg, experiment_ckpt_dir):
    print(f"\n Sample-Val Results at iteration {iteration}:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.10f}")
    append_metrics_csv(os.path.dirname(experiment_ckpt_dir), iteration, "sample_val", metrics)
    if metrics["fgd"] < best_mertics:
        best_mertics = metrics["fgd"]
        best_iteration = iteration
        model.module.save_pretrained(os.path.join(experiment_ckpt_dir, "val_generated_best"))
    message = f"Current Sample-Val FGD: {metrics['fgd']:.4f} (Best: {best_mertics:.4f} at iteration {best_iteration})"
    log_metric_with_box(message)
    log_file = os.path.join(experiment_ckpt_dir, "sample_val_metrics.log")
    with open(log_file, "a") as f:
        f.write(f"Iteration {iteration}\n")
        for key, value in metrics.items():
            f.write(f"{key}: {value:.10f}\n")
        f.write(f"{message}\n")
        f.write("-" * 50 + "\n")
    return best_mertics, best_iteration

def log_metric_with_box(message):
    box_width = len(message) + 2
    border = "-" * box_width
    print(f"\n{border}")
    print(f"|{message}|")
    print(f"{border}\n")

def append_metrics_csv(log_dir, iteration, split, metrics):
    os.makedirs(log_dir, exist_ok=True)
    csv_path = os.path.join(log_dir, "metrics.csv")
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["time", "iteration", "split", "metric", "value"])
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for key, value in metrics.items():
            try:
                value = torch.as_tensor(value).detach().float().cpu().item()
            except Exception:
                try:
                    value = float(value)
                except Exception:
                    continue
            writer.writerow([now, iteration, split, key, value])

def log_train_val(cfg, loss_dict, local_rank, loss_meters, pbar, epoch, max_epochs, iteration, net_time, data_time, optimizer, ptype="Train"):
    new_loss_dict = {}
    for k, v in loss_dict.items():
        if "fgd" in k: continue
        v_cpu = torch.as_tensor(v).float().cpu().item()
        if k not in loss_meters:
            loss_meters[k] = {"sum":0,"count":0}
        loss_meters[k]["sum"] += v_cpu
        loss_meters[k]["count"] += 1
        new_loss_dict[k] = v_cpu
    mem_used = torch.cuda.memory_reserved() / 1E9
    lr = optimizer.param_groups[0]["lr"]
    loss_str = " ".join([f"{k}: {new_loss_dict[k]:.4f}({loss_meters[k]['sum']/loss_meters[k]['count']:.4f})" for k in new_loss_dict])
    desc = f"{ptype}: Epoch[{epoch}/{max_epochs}] Iter[{iteration}] {loss_str} lr: {lr:.2E} data_time: {data_time:.3f} net_time: {net_time:.3f} mem: {mem_used:.2f}GB"
    pbar.set_description(desc)
    pbar.bar_format = "{desc} {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
    if cfg.validation.wandb and local_rank == 0:
        prefix = ptype.strip().lower()
        for k, v in new_loss_dict.items():
            wandb.log({f"{prefix}/{k}": v, "train/lr": lr}, step=iteration)
    if local_rank == 0:
        prefix = ptype.strip().lower()
        log_dir = getattr(cfg, "_runtime_log_dir", None)
        if log_dir is not None:
            metrics = dict(new_loss_dict)
            metrics["lr"] = lr
            metrics["data_time"] = data_time
            metrics["net_time"] = net_time
            metrics["mem_gb"] = mem_used
            append_metrics_csv(log_dir, iteration, prefix, metrics)

def save_last_and_best_ckpt(model, optimizer, lr_scheduler, iteration, save_dir, previous_best, best_iteration, current, lower_is_better=True, mertic_name="fgd"):
    checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "lr_scheduler_state_dict": lr_scheduler.state_dict(),
            "iteration": iteration,
        }
    torch.save(checkpoint, os.path.join(save_dir, "last.bin"))
    os.makedirs(os.path.join(save_dir, "last"), exist_ok=True)
    model.module.save_pretrained(os.path.join(save_dir, "last"))
    if (lower_is_better and current < previous_best) or (not lower_is_better and current > previous_best):
        previous_best = current
        best_iteration = iteration
        shutil.copy(os.path.join(save_dir, "last.bin"), os.path.join(save_dir, "best.bin"))
        model.module.save_pretrained(os.path.join(save_dir, "best"))
    message = f"Current interation {iteration} {mertic_name}: {current:.4f} (Best: {previous_best:.4f} at iteration {best_iteration})"
    log_metric_with_box(message)
    return previous_best, best_iteration

def init_hf_class(module_name, class_name, config, **kwargs):
    """
    说明：
        用于按字符串“模块名 + 类名”反射构造对象；
        该类使用 .config_class 将通用配置对象转为模型私有 Config。
    """
    module = importlib.import_module(module_name)
    model_class = getattr(module, class_name)
    config_class = model_class.config_class
    config = config_class(config_obj=config)
    instance = model_class(config, **kwargs)
    return instance

def init_class(module_name, class_name, config, **kwargs):
    """
    说明：
        与上类似，但不涉及 HuggingFace 风格的 .config_class。
        常用于 Dataset/普通工具类的实例化。
    """
    module = importlib.import_module(module_name)
    model_class = getattr(module, class_name)
    instance = model_class(config, **kwargs)
    return instance

def seed_everything(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)

    # 确保 cudnn 算法固定，避免随机性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False   # 关闭 benchmark
    torch.backends.cudnn.enabled = True      # 保持启用 cudnn

def init_env():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./configs/train/stage2.yaml")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--visualization", action="store_true")
    parser.add_argument("--evaluation", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument('overrides', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    config.exp_name = os.path.splitext(os.path.basename(args.config))[0]

    if args.overrides: config = OmegaConf.merge(config, OmegaConf.from_dotlist(args.overrides))
    if args.debug:
        config.wandb_project = "debug"
        config.exp_name = "debug"
        config.solver.max_train_steps = 4
    else:
        run_time = datetime.now().strftime("%Y%m%d-%H%M")
        config.exp_name = config.exp_name + "_" + run_time
    if args.wandb:
        config.validation.wandb = True
    if args.visualization:
        config.validation.visualization = True
    if args.evaluation:
        config.validation.evaluation = True
    if args.test:
        config.test = True
    save_dir = os.path.join(config.output_dir, config.exp_name)
    os.makedirs(save_dir, exist_ok=True)
    sanity_check_dir = os.path.join(save_dir, 'sanity_check')
    os.makedirs(sanity_check_dir, exist_ok=True)
    with open(os.path.join(sanity_check_dir, f'{config.exp_name}.yaml'), 'w') as f:
        OmegaConf.save(config, f)
    current_dir = Path.cwd()
    # for py_file in current_dir.rglob('*.py'):
    #     dest_path = Path(sanity_check_dir) / py_file.relative_to(current_dir)
    #     dest_path.parent.mkdir(parents=True, exist_ok=True)
    #     shutil.copy(py_file, dest_path)
    for py_file in current_dir.rglob('*.py'):
        if 'outputs' in py_file.parts:  # 跳过输出目录
            continue
        dest_path = Path(sanity_check_dir) / py_file.relative_to(current_dir)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(py_file, dest_path)
    return config

# ---------------------------------  main train loop here --------------------------------- #
def main(cfg):

    seed_everything(cfg.seed)
    # Old baseline: keep expressions in the original SMPL-X coefficient scale.
    cfg.data.expression_norm = False

    # wandb key 写入环境变量（便于 wandb.init 使用）
    os.environ["WANDB_API_KEY"] = cfg.wandb_key

    # 分布式环境：LOCAL_RANK 由 torchrun 或 accelerate 注入
    local_rank = int(os.environ["LOCAL_RANK"]) if "LOCAL_RANK" in os.environ else 0
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.distributed.init_process_group(backend="nccl")

    # 准备输出与 ckpt 目录
    log_dir = os.path.join(cfg.output_dir, cfg.exp_name)
    cfg._runtime_log_dir = log_dir
    experiment_ckpt_dir = os.path.join(log_dir, "checkpoints")
    os.makedirs(experiment_ckpt_dir, exist_ok=True)

    # 仅在 rank 0 开启 wandb
    if local_rank == 0 and cfg.validation.wandb:
        run_time = datetime.now().strftime("%Y%m%d-%H%M")
        wandb.init(
            project=cfg.wandb_project,
            name=f"{cfg.exp_name}_{run_time}",
            entity=cfg.wandb_entity,
            dir=log_dir,
            config=OmegaConf.to_container(cfg)
        )






        # Old baseline model, adapted to the current repository layout.
    model = KEMoGen_old.DiT(
            motion_dim=cfg.model.motion_dim,
            expression_dim=cfg.model.expression_dim,
            trans_dim=cfg.model.trans_dim,
            foot_dim=cfg.model.foot_dim,
            latent_size=cfg.model.latent_size,
            dit_num=cfg.model.dit_num,
            head=cfg.model.head,
            diffusion_steps=cfg.model.diffusion_steps,
            num_speakers=1,
            text_dim=cfg.model.text_dim,
            dropout=cfg.model.dropout,
            text_drop_prob=cfg.model.text_drop_prob,
            use_cfg=cfg.model.use_cfg,
            use_ket=getattr(getattr(cfg, "ablation", {}), "use_ket", True),
            use_lea=getattr(getattr(cfg, "ablation", {}), "use_lea", True),
            use_gem=getattr(getattr(cfg, "ablation", {}), "use_gem", True),
            use_dual_audio_encoder=getattr(getattr(cfg, "ablation", {}), "use_dual_audio_encoder", True),
            use_label_as_ket=getattr(getattr(cfg, "ablation", {}), "use_label_as_ket", False),
        ).to(device)


    # 同步 BN，适合多卡
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

    # 包装为 DDP
    model = DDP(
        model, device_ids=[local_rank], output_device=local_rank,
        find_unused_parameters=True, broadcast_buffers=False
    )


    # 1. 加载分类器
    emotion_model = MotionEmotionClassifier.MotionEmotionClassifier(input_dim=165, num_classes=8).to(device)
    emotion_checkpoint = torch.load("./ckpt/motion_classfier_model.pth", map_location=device)

    # 自动处理 DDP 前缀
    emotion_state_dict = emotion_checkpoint["model_state_dict"]
    if list(emotion_state_dict.keys())[0].startswith('module.'):
        emotion_state_dict = {k.replace('module.', ''): v for k, v in emotion_state_dict.items()}
    emotion_model.load_state_dict(emotion_state_dict)
    emotion_model.eval()
    for p in emotion_model.parameters():
        p.requires_grad_(False)


    disentangle_model = None



    # ------------------ 优化器与 LR 调度 ------------------
    optimizer_cls = torch.optim.Adam
    optimizer = optimizer_cls(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.solver.learning_rate,
        betas=(cfg.solver.adam_beta1, cfg.solver.adam_beta2),
        weight_decay=cfg.solver.adam_weight_decay,
        eps=cfg.solver.adam_epsilon
    )
    lr_scheduler = get_scheduler(
        cfg.solver.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=cfg.solver.lr_warmup_steps * cfg.solver.gradient_accumulation_steps,
        num_training_steps=cfg.solver.max_train_steps * cfg.solver.gradient_accumulation_steps
    )

    # 损失（用于 codebook index 的监督）
    ClsFn = nn.NLLLoss()
    loss_fn = nn.MSELoss()
    loss_emotion = nn.CrossEntropyLoss() # 用于情感 8 分类


    # ------------------ 数据集/采样器/Loader ------------------
    train_dataset = init_class(cfg.data.name_pyfile, cfg.data.class_name, cfg, split='train')
    val_dataset = init_class(cfg.data.name_pyfile, cfg.data.class_name, cfg, split='val')
    test_dataset  = init_class(cfg.data.name_pyfile, cfg.data.class_name, cfg, split='test')
    validation_split_name = "val"
    if len(val_dataset) == 0:
        if local_rank == 0:
            print("[WARNING] No val split found; falling back to test split for validation.")
        val_dataset = test_dataset
        validation_split_name = "test"

    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    val_sampler  = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)

    train_loader = DataLoader(
        train_dataset, batch_size=cfg.data.train_bs, sampler=train_sampler,
        drop_last=True, num_workers=8
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.data.train_bs, sampler=val_sampler,
        drop_last=False, num_workers=8
    )


    # ------------------ 断点续训 ------------------
    if cfg.resume_from_checkpoint:
        checkpoint = torch.load(cfg.resume_from_checkpoint, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state_dict"])
        iteration = checkpoint["iteration"]
    else:
        iteration = 0
    if cfg.test:
        iteration = 0  # 仅测试模式从 0 开始

    # 计算 epoch 上限（基于总步数与每 epoch 的步数）
    max_epochs = (cfg.solver.max_train_steps // len(train_loader)) + (1 if cfg.solver.max_train_steps % len(train_loader) != 0 else 0)
    start_epoch = iteration // len(train_loader)
    start_step_in_epoch = iteration % len(train_loader)

    # ------------------ 评估器与状态 ------------------
    fgd_evaluator = FGD(download_path="./evaltools/")
    bc_evaluator = init_kemogen_semantic_bc_div(device, cfg)
    l1div_evaluator = None
    lvd_evaluator = LVDFace()
    mse_evaluator = MSEFace()

    loss_meters = {}      # 训练阶段的滑动均值统计
    loss_meters_val = {}  # 验证阶段的滑动均值统计
    best_val_loss  = np.inf
    best_val_loss_iteration = 0
    best_sample_val_fgd  = np.inf
    best_sample_val_fgd_iteration = 0
    best_fgd_test = np.inf
    best_fgd_iteration_test = 0




    trigger_list = {5000,10000,12000,15000,18000, 20000,23000,25000,27000,30000,35000,39000, 40000,47000, 50000}
    # ------------------ 训练主循环 ------------------
    epoch = start_epoch
    while iteration < cfg.solver.max_train_steps:
        train_sampler.set_epoch(epoch)  # 保证分布式每轮 shuffle 一致
        data_start = time.time()
        pbar = tqdm(train_loader, leave=True)

        for i, batch in enumerate(pbar):
            # 正确 resume（若数据集很大，resume 后需跳过前面已训练步）
            if i < start_step_in_epoch:
                iteration += 1
                continue

            # ------ 周期性测试（inference + 可选评估与可视化） ------
            if iteration % cfg.validation.test_steps == 0 and local_rank == 0  and iteration >=60000:
                test_save_path = os.path.join(log_dir, f"test_{iteration}")
                os.makedirs(test_save_path, exist_ok=True)
                with torch.no_grad():
                    test_list, save_list = inference_fn(
                        cfg.model, model, device, cfg.data.test_meta_paths, test_save_path,
                        disentangle_model = disentangle_model,loss_emotion = loss_emotion,
                        emotion_model = emotion_model,
                        split_name="test",
                        panto_train_global_dir=getattr(cfg.data, "panto_train_global_dir", getattr(cfg.data, "clip_global_dir", "")),
                        panto_train_token_dir=getattr(cfg.data, "panto_train_token_dir", getattr(cfg.data, "clip_token_dir", "")),
                        panto_metadata=getattr(cfg.data, "panto_metadata", "./datasets/clip_ket_visualization/clip_ket_metadata.csv"),
                        panto_split_csv=getattr(cfg.data, "panto_split_csv", "./BEAT2/beat_english_v2.0.0/train_test_split.csv"),
                        panto_speaker=getattr(cfg.data, "panto_speaker", "2"),
                        panto_train_split=getattr(cfg.data, "panto_train_split", "train"),
                        panto_exclude_split_type=getattr(cfg.data, "panto_exclude_split_type", "additional"),
                        ddim_steps=getattr(cfg.validation, "ddim_steps", None),
                        ddim_eta=getattr(cfg.validation, "ddim_eta", 0.0),
                        guidance_scale=getattr(cfg.validation, "guidance_scale", 1),
                    )
                if cfg.validation.evaluation:
                    metrics = evaluation_fn([True]*55, test_list, save_list, fgd_evaluator, bc_evaluator, l1div_evaluator, device, lvd_evaluator, mse_evaluator,
                                            emotion_model = emotion_model,test_save_path = test_save_path)
                if cfg.validation.visualization:
                    visualization_fn(save_list, test_save_path, test_list, only_check_one=True)
                if cfg.validation.evaluation:
                    best_fgd_test, best_fgd_iteration_test =  log_test(
                        model, metrics, iteration, best_fgd_test, best_fgd_iteration_test, cfg, local_rank, experiment_ckpt_dir, test_save_path
                    )
                if cfg.test:
                    return 0  # 仅测试时，做完一次就退出

            # ------ 周期性验证（统计 FGD 并保存 best/last） ------
            if iteration % cfg.validation.validation_steps == 0  :
                loss_meters = {}
                loss_meters_val = {}
                fgd_evaluator.reset()
                pbar_val = tqdm(val_loader, leave=True)

                data_start_val = time.time()
                for j, batch in enumerate(pbar_val):
                    data_time_val = time.time() - data_start_val
                    with torch.no_grad():
                        val_loss_dict = train_val_fn(
                            cfg, batch, model, device, mode="val",
                            fgd_evaluator=fgd_evaluator,  ClsFn=ClsFn, iteration=iteration,loss_fn=loss_fn,
                            disentangle_model=disentangle_model,loss_emotion = loss_emotion,
                            emotion_model = emotion_model
                        )
                    net_time_val = time.time() - data_start_val
                    # 仅在最后一个 batch 计算 fgd（因为需要聚合）
                    val_loss_dict["denoise_fgd"] = fgd_evaluator.compute() if j == len(val_loader) - 1 else 0
                    log_train_val(cfg, val_loss_dict, local_rank, loss_meters_val, pbar_val,
                                  epoch, max_epochs, iteration, net_time_val, data_time_val, optimizer, "Val  ")
                    data_start_val = time.time()
                    if cfg.debug and j > 1:  # debug 模式下加速
                        break

                if local_rank == 0:
                    current_val_loss = loss_meters_val["all"]["sum"] / max(loss_meters_val["all"]["count"], 1)
                    if cfg.validation.wandb:
                        wandb.log({"val/loss_all_epoch": current_val_loss, "val/denoise_fgd": val_loss_dict["denoise_fgd"]}, step=iteration)
                    best_val_loss, best_val_loss_iteration = save_last_and_best_ckpt(
                        model, optimizer, lr_scheduler, iteration,
                        experiment_ckpt_dir, best_val_loss, best_val_loss_iteration,
                        current_val_loss, lower_is_better=True, mertic_name="val_loss"
                    )

            if (
                getattr(cfg.validation, "sample_val_steps", 0) > 0
                and iteration % cfg.validation.sample_val_steps == 0
                and local_rank == 0
                and iteration >= getattr(cfg.validation, "sample_val_start", 0)
            ):
                sample_val_save_path = os.path.join(log_dir, f"sample_val_{iteration}")
                os.makedirs(sample_val_save_path, exist_ok=True)
                with torch.no_grad():
                    val_list, val_save_list = inference_fn(
                        cfg.model, model, device, cfg.data.test_meta_paths, sample_val_save_path,
                        disentangle_model=disentangle_model,
                        emotion_model=emotion_model,
                        split_name=validation_split_name,
                        max_sequences=getattr(cfg.validation, "sample_val_max_sequences", None),
                        panto_train_global_dir=getattr(cfg.data, "panto_train_global_dir", getattr(cfg.data, "clip_global_dir", "")),
                        panto_train_token_dir=getattr(cfg.data, "panto_train_token_dir", getattr(cfg.data, "clip_token_dir", "")),
                        panto_metadata=getattr(cfg.data, "panto_metadata", "./datasets/clip_ket_visualization/clip_ket_metadata.csv"),
                        panto_split_csv=getattr(cfg.data, "panto_split_csv", "./BEAT2/beat_english_v2.0.0/train_test_split.csv"),
                        panto_speaker=getattr(cfg.data, "panto_speaker", "2"),
                        panto_train_split=getattr(cfg.data, "panto_train_split", "train"),
                        panto_exclude_split_type=getattr(cfg.data, "panto_exclude_split_type", "additional"),
                        ddim_steps=getattr(cfg.validation, "ddim_steps", 300),
                        ddim_eta=getattr(cfg.validation, "ddim_eta", 0.3),
                        guidance_scale=getattr(cfg.validation, "guidance_scale", 1),
                    )
                sample_val_metrics = evaluation_fn(
                    [True] * 55, val_list, val_save_list,
                    fgd_evaluator, bc_evaluator, l1div_evaluator, device, lvd_evaluator, mse_evaluator,
                    emotion_model=emotion_model, test_save_path=sample_val_save_path
                )
                if cfg.validation.wandb:
                    wandb.log({f"sample_val/{k}": v for k, v in sample_val_metrics.items()}, step=iteration)
                best_sample_val_fgd, best_sample_val_fgd_iteration = log_sample_val(
                    model, sample_val_metrics, iteration, best_sample_val_fgd,
                    best_sample_val_fgd_iteration, cfg, experiment_ckpt_dir
                )

            # ------ 常规训练步 ------
            data_time = time.time() - data_start
            loss_dict = train_val_fn(
                cfg, batch, model, device, mode="train",
                 optimizer=optimizer, lr_scheduler=lr_scheduler, ClsFn=ClsFn, iteration=iteration,
                 loss_fn=loss_fn,disentangle_model= disentangle_model,
                 loss_emotion = loss_emotion,
                 emotion_model = emotion_model
            )
            net_time = time.time() - data_start - data_time
            log_train_val(cfg, loss_dict, local_rank, loss_meters, pbar,
                          epoch, max_epochs, iteration, net_time, data_time, optimizer, "Train")
            data_start = time.time()

            iteration += 1

        start_step_in_epoch = 0
        epoch += 1

    # 训练结束清理
    if local_rank == 0 and cfg.validation.wandb:
        wandb.finish()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    config = init_env()
    main(config)

    print("Training complete.")
