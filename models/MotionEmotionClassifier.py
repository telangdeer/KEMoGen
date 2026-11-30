import torch
import torch.nn as nn

class MotionEmotionClassifier(nn.Module):
    """
    改进的情感分类网络：直接处理 165 维原始运动数据
    输入: [B, T, 165] (T=250 帧)
    输出: [B, 8] 情感类别
    """
    def __init__(self, input_dim=165, latent_dim=512, num_classes=8):
        super(MotionEmotionClassifier, self).__init__()
        
        # 1. 运动特征投影层：捕捉局部时序动态 (如肢体摆动速度)
        # 使用 Conv1d 可以更好地提取动作序列的物理特征 [cite: 244, 265]
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(input_dim, latent_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(latent_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(latent_dim, latent_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(latent_dim),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # 2. 分类头：参考论文的两层 MLP 结构 
        # 用于从全局特征中提取高阶的情感标签信息 [cite: 49, 270]
        self.classifier_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(latent_dim // 2, num_classes)
        )

    def forward(self, motion_data):
        """
        motion_data: [Batch, 250, 165]
        """
        # 调整维度以适应 Conv1d: [B, 165, 250]
        x = motion_data.transpose(1, 2)
        
        # 提取局部时序特征
        x = self.feature_extractor(x) # [B, 512, 250]
        
        # 时间维度平均池化：捕捉全局情感风格 
        # 情感是贯穿整段动作的高级属性 
        pooled_feat = torch.mean(x, dim=2) # [B, 512]
        
        # MLP 分类预测 
        logits = self.classifier_head(pooled_feat) # [B, 8]
        
        return logits