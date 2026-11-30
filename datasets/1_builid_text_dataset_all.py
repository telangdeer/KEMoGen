import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
import librosa
import csv
import textgrid

# ---------------------- 配置参数 ----------------------
stride = 80
motion_length = 250
fps = 30  # BEAT2 默认动作帧率
speaker_target = 2

root_dir = r'./BEAT2/beat_english_v2.0.0'
output_dir = "./datasets/llm_raw_input/"
os.makedirs(output_dir, exist_ok=True)

# 训练/测试划分路径
train_test_split_path = os.path.join(root_dir, 'train_test_split.csv')
df = pd.read_csv(train_test_split_path)

# 过滤指定说话人和非 additional 类型数据
filtered_df = df[(df['id'].str.split('_').str[0].astype(int) == speaker_target) & (df['type'] != 'additional')]

# ---------------------- 辅助提取函数 ----------------------

def get_aligned_text(tg_path, start_t, end_t):
    """从 TextGrid 提取时间窗口内的台词"""
    if not os.path.exists(tg_path): return ""
    try:
        tg = textgrid.TextGrid.fromFile(tg_path)
        # 通常第一层 (Tier 0) 是单词或句子
        words = []
        for interval in tg[0]:
            # 只要标注段与当前窗口有交集就计入
            if interval.minTime < end_t and interval.maxTime > start_t:
                words.append(interval.mark.strip())
        return " ".join([w for w in words if w])
    except:
        return ""

def get_aligned_semantics(sem_path, start_t, end_t):
    """从 SEM 提取时间窗口内的动作语义标签"""
    if not os.path.exists(sem_path): return []
    try:
        # BEAT2 的 SEM 文件通常是带表头的 CSV 或 TXT
        # 假设列名为: start_time, end_time, label
        sem_df = pd.read_csv(sem_path)
        mask = (sem_df['start_time'] < end_t) & (sem_df['end_time'] > start_t)
        labels = sem_df[mask]['label'].unique().tolist()
        return labels
    except:
        return []

# ---------------------- 主处理循环 ----------------------

all_raw_data = []

for idx, row_item in tqdm(filtered_df.iterrows(), total=len(filtered_df)):
    video_id = row_item['id']
    
    # 路径定义
    npz_path = os.path.join(root_dir, "smplxflame_30", f"{video_id}.npz")
    tg_path = os.path.join(root_dir, "textgrid", f"{video_id}.TextGrid")
    sem_path = os.path.join(root_dir, "sem", f"{video_id}.csv")
    emotion_csv = os.path.join(root_dir, "csv", f"{video_id}.csv")

    # 1. 基础检查
    if not os.path.exists(npz_path): continue

    # 2. 读取基础情感 (从 CSV 第一列获取)
    try:
        with open(emotion_csv, 'r') as f:
            emotion_label = next(csv.reader(f))[0]
    except:
        emotion_label = "unknown"

    # 3. 读取动作总长度
    try:
        motion_data = np.load(npz_path)
        total_len = motion_data['poses'].shape[0]
    except:
        continue

    # 4. 滑动窗口提取
    for i in range(0, total_len - motion_length, stride):
        start_t = i / fps
        end_t = (i + motion_length) / fps
        
        # 提取当前切片的原始素材
        transcript = get_aligned_text(tg_path, start_t, end_t)
        semantics = get_aligned_semantics(sem_path, start_t, end_t)

        raw_item = {
            "id": f"{video_id}_{i}",
            "emotion": emotion_label,
            "transcript": transcript,
            "semantics": semantics,
            "metadata": {
                "source_id": video_id,
                "start_idx": i,
                "end_idx": i + motion_length,
                "fps": fps
            }
        }
        all_raw_data.append(raw_item)

# ---------------------- 保存 JSON ----------------------
output_filename = f"raw_for_llm.json"
save_path = os.path.join(output_dir, output_filename)

with open(save_path, 'w', encoding='utf-8') as f:
    json.dump(all_raw_data, f, indent=4, ensure_ascii=False)

print(f"\n处理完成！")
print(f"生成的原始素材总数: {len(all_raw_data)}")
print(f"数据已保存至: {save_path}")
