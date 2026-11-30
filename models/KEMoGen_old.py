import math
import os
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# Utils
# =========================================================

def modulate(x, shift, scale):
    # x: [B, T, D], shift/scale: [B, D]
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def align_seq_len(x: torch.Tensor, target_len: int) -> torch.Tensor:
    """
    x: [B, T, D]
    return: [B, target_len, D]
    """
    if x.shape[1] == target_len:
        return x
    x = x.transpose(1, 2)  # [B, D, T]
    x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
    return x.transpose(1, 2)


# =========================================================
# Time Embedding
# =========================================================

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        t: [B]
        return: [B, dim]
        """
        half = self.dim // 2
        device = t.device
        freqs = torch.exp(
            -math.log(10000) * torch.arange(0, half, device=device).float() / half
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.time_proj = SinusoidalTimeEmbedding(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.time_proj(t))


# =========================================================
# Positional Encoding
# =========================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, D]
        """
        T = x.size(1)
        return x + self.pe[:T].unsqueeze(0)


# =========================================================
# Audio Encoder
# =========================================================

class BasicBlock(nn.Module):
    def __init__(
        self,
        inplanes,
        planes,
        ker_size,
        stride=1,
        downsample=None,
        dilation=1,
        first_dilation=None,
        act_layer=nn.LeakyReLU,
        norm_layer=nn.BatchNorm1d
    ):
        super().__init__()
        if first_dilation is None:
            first_dilation = ker_size // 2

        self.conv1 = nn.Conv1d(
            inplanes, planes,
            kernel_size=ker_size,
            stride=stride,
            padding=first_dilation,
            dilation=dilation,
            bias=True
        )
        self.bn1 = norm_layer(planes)
        self.act1 = act_layer(inplace=True)

        self.conv2 = nn.Conv1d(
            planes, planes,
            kernel_size=ker_size,
            padding=ker_size // 2,
            dilation=dilation,
            bias=True
        )
        self.bn2 = norm_layer(planes)
        self.act2 = act_layer(inplace=True)

        if downsample is not None:
            self.downsample = nn.Sequential(
                nn.Conv1d(
                    inplanes, planes,
                    stride=stride,
                    kernel_size=ker_size,
                    padding=first_dilation,
                    dilation=dilation,
                    bias=True
                ),
                norm_layer(planes),
            )
        else:
            self.downsample = None

    def forward(self, x):
        shortcut = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)

        x = self.conv2(x)
        x = self.bn2(x)

        if self.downsample is not None:
            shortcut = self.downsample(shortcut)

        x = x + shortcut
        x = self.act2(x)
        return x


# class WavEncoder(nn.Module):
#     """
#     输入:
#         wav_data: [B, T] or [B, T, C]
#     输出:
#         [B, T_audio, out_dim]
#     """
#     def __init__(self, out_dim, audio_in=1):
#         super().__init__()
#         self.out_dim = out_dim
#         self.feat_extractor = nn.Sequential(
#             BasicBlock(audio_in, out_dim // 4, 15, 5, first_dilation=7, downsample=True),
#             BasicBlock(out_dim // 4, out_dim // 4, 15, 6, first_dilation=7, downsample=True),
#             BasicBlock(out_dim // 4, out_dim // 4, 15, 1, first_dilation=7),
#             BasicBlock(out_dim // 4, out_dim // 2, 15, 6, first_dilation=7, downsample=True),
#             BasicBlock(out_dim // 2, out_dim // 2, 15, 1, first_dilation=7),
#             BasicBlock(out_dim // 2, out_dim, 15, 3, first_dilation=7, downsample=True),
#         )

#     def forward(self, wav_data):
#         if wav_data.dim() == 2:
#             wav_data = wav_data.unsqueeze(1)  # [B, 1, T]
#         else:
#             wav_data = wav_data.transpose(1, 2)  # [B, C, T]

#         out = self.feat_extractor(wav_data)      # [B, D, T']
#         return out.transpose(1, 2)               # [B, T', D]

class WavEncoder(nn.Module):
    def __init__(self, out_dim, audio_in=1):
        super().__init__()
        self.out_dim = out_dim
        self.feat_extractor = nn.Sequential(
                BasicBlock(audio_in, out_dim//4, 15, 5, first_dilation=1600, downsample=True),
                BasicBlock(out_dim//4, out_dim//4, 15, 6, first_dilation=0, downsample=True),
                BasicBlock(out_dim//4, out_dim//4, 15, 1, first_dilation=7, ),
                BasicBlock(out_dim//4, out_dim//2, 15, 6, first_dilation=0, downsample=True),
                BasicBlock(out_dim//2, out_dim//2, 15, 1, first_dilation=7),
                BasicBlock(out_dim//2, out_dim, 15, 3,  first_dilation=0,downsample=True),
            )
    def forward(self, wav_data):
        if wav_data.dim() == 2:
            wav_data = wav_data.unsqueeze(1)
        else:
            wav_data = wav_data.transpose(1, 2)
        out = self.feat_extractor(wav_data)
        target_len = 250
        if target_len is not None and out.shape[2] != target_len:
            out = torch.nn.functional.interpolate(
                out,
                size=target_len,
                mode='linear',
                align_corners=False
            )
        return out.transpose(1, 2)

# =========================================================
# Attention Modules
# =========================================================


class ExpresionCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ln = nn.LayerNorm(dim)

    def forward(self, x, cond):
        """
        x:    [B, T_x, D]     motion_feat
        cond: [B, T_cond, D]  audio_feat
        """
        x2, _ = self.attn(query=x, key=cond, value=cond)
        return self.ln(x + x2)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, key_padding_mask=None) -> torch.Tensor:
        """
        x:    [B, T_x, D]
        cond: [B, T_c, D]
        """
        x_norm = self.ln_q(x)
        cond_norm = self.ln_kv(cond)
        out, _ = self.attn(
            query=x_norm,
            key=cond_norm,
            value=cond_norm,
            key_padding_mask=key_padding_mask,
            need_weights=False
        )
        return x + out


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.ln(x)
        out, _ = self.attn(
            query=x_norm,
            key=x_norm,
            value=x_norm,
            need_weights=False
        )
        return x + out


# =========================================================
# DiT Block with AdaLN
# =========================================================

class FeedForward(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class AdaLNModulation(nn.Module):
    """
    给每个 block 生成 6 组参数:
    self-attn: shift, scale, gate
    ffn:       shift, scale, gate
    """
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 6)
        )

    def forward(self, cond: torch.Tensor):
        """
        cond: [B, D]
        """
        return self.net(cond).chunk(6, dim=-1)

class ExpresionDiTBlock(nn.Module):
    def __init__(self,emb_size,nhead):
        super().__init__()

        self.emb_size=emb_size
        self.nhead=nhead

        # conditioning
        self.gamma1=nn.Linear(emb_size,emb_size)
        self.beta1=nn.Linear(emb_size,emb_size)
        self.alpha1=nn.Linear(emb_size,emb_size)
        self.gamma2=nn.Linear(emb_size,emb_size)
        self.beta2=nn.Linear(emb_size,emb_size)
        self.alpha2=nn.Linear(emb_size,emb_size)

        # layer norm
        self.ln1=nn.LayerNorm(emb_size)
        self.ln2=nn.LayerNorm(emb_size)

        # multi-head self-attention
        self.wq=nn.Linear(emb_size,nhead*emb_size) # (batch,seq_len,nhead*emb_size)
        self.wk=nn.Linear(emb_size,nhead*emb_size) # (batch,seq_len,nhead*emb_size)
        self.wv=nn.Linear(emb_size,nhead*emb_size) # (batch,seq_len,nhead*emb_size)
        self.lv=nn.Linear(nhead*emb_size,emb_size)

        # feed-forward
        self.ff=nn.Sequential(
            nn.Linear(emb_size,emb_size*4),
            nn.ReLU(),
            nn.Linear(emb_size*4,emb_size)
        )

    def forward(self,x,cond):   # x:(batch,seq_len,emb_size), cond:(batch,emb_size)
        # conditioning (batch,emb_size)
        gamma1_val=self.gamma1(cond)
        beta1_val=self.beta1(cond)
        alpha1_val=self.alpha1(cond)
        gamma2_val=self.gamma2(cond)
        beta2_val=self.beta2(cond)
        alpha2_val=self.alpha2(cond)

        # layer norm
        y=self.ln1(x) # (batch,seq_len,emb_size)

        # scale&shift
        y=y*(1+gamma1_val.unsqueeze(1))+beta1_val.unsqueeze(1)

        # attention
        q=self.wq(y)    # (batch,seq_len,nhead*emb_size)
        k=self.wk(y)    # (batch,seq_len,nhead*emb_size)
        v=self.wv(y)    # (batch,seq_len,nhead*emb_size)
        q=q.view(q.size(0),q.size(1),self.nhead,self.emb_size).permute(0,2,1,3) # (batch,nhead,seq_len,emb_size)
        k=k.view(k.size(0),k.size(1),self.nhead,self.emb_size).permute(0,2,3,1) # (batch,nhead,emb_size,seq_len)
        v=v.view(v.size(0),v.size(1),self.nhead,self.emb_size).permute(0,2,1,3) # (batch,nhead,seq_len,emb_size)
        attn=q@k/math.sqrt(q.size(-1))   # (batch,nhead,seq_len,seq_len)
        attn=torch.softmax(attn,dim=-1)   # (batch,nhead,seq_len,seq_len)
        y=attn@v    # (batch,nhead,seq_len,emb_size)
        y=y.permute(0,2,1,3) # (batch,seq_len,nhead,emb_size)
        y=y.reshape(y.size(0),y.size(1),y.size(2)*y.size(3))    # (batch,seq_len,nhead*emb_size)
        y=self.lv(y)    # (batch,seq_len,emb_size)

        # scale
        y=y*alpha1_val.unsqueeze(1)
        # redisual
        y=x+y

        # layer norm
        z=self.ln2(y)
        # scale&shift
        z=z*(1+gamma2_val.unsqueeze(1))+beta2_val.unsqueeze(1)
        # feef-forward
        z=self.ff(z)
        # scale
        z=z*alpha2_val.unsqueeze(1)
        # residual
        return y+z


class DiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn = FeedForward(dim, mlp_ratio=mlp_ratio, dropout=dropout)

        self.adaLN_modulation = AdaLNModulation(dim)

    def forward(self, x: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, D]
        global_cond: [B, D]
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(global_cond)

        x_norm = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.self_attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out

        x_norm = modulate(self.norm2(x), shift_mlp, scale_mlp)
        mlp_out = self.ffn(x_norm)
        x = x + gate_mlp.unsqueeze(1) * mlp_out
        return x


# =========================================================
# Full Model
# =========================================================

class DiT(nn.Module):
    """
    Refactored DiT for:
    - motion diffusion
    - expression diffusion
    - audio + text control
    - global text [B,512] + token text [B,77,512]

    你可以直接给：
        text_global_embedding: [B, 512]
        text_token_embedding : [B, 77, 512]
    """

    def __init__(
        self,
        motion_dim: int = 165,
        expression_dim: int = 100,
        trans_dim: int = 3,
        foot_dim: int = 4,
        latent_size: int = 512,
        dit_num: int = 12,
        head: int = 8,
        diffusion_steps: int = 1000,
        num_speakers: int = 1,
        text_dim: int = 512,
        audio_in_channels: int = 1,
        dropout: float = 0.0,
        text_drop_prob: float = 0.1,
        use_cfg: bool = True,
        use_ket: bool = True,
        use_lea: bool = True,
        use_gem: bool = True,
        use_dual_audio_encoder: bool = True,
        use_label_as_ket: bool = False,
    ):
        super().__init__()

        self.motion_dim = motion_dim
        self.expression_dim = expression_dim
        self.trans_dim = trans_dim
        self.foot_dim = foot_dim
        self.all_motion_dim = motion_dim + trans_dim + foot_dim

        self.latent_size = latent_size
        self.T = diffusion_steps
        self.text_drop_prob = text_drop_prob
        self.use_cfg = use_cfg
        self.use_ket = use_ket
        self.use_lea = use_lea
        self.use_gem = use_gem
        self.use_dual_audio_encoder = use_dual_audio_encoder
        self.use_label_as_ket = use_label_as_ket

        # -----------------------------
        # Embedding / Encoder
        # -----------------------------
        self.pe = PositionalEncoding(latent_size)

        self.time_emb = TimeEmbedding(latent_size)
        # === 表情时间嵌入 ===
        self.exp_time_emb = nn.Sequential(
            TimeEmbedding(latent_size),
            nn.Linear(latent_size, latent_size),
            nn.ReLU(),
            nn.Linear(latent_size, latent_size)
        )
        self.speaker_emb = nn.Embedding(num_speakers, latent_size)

        self.wav_encoder = WavEncoder(out_dim=latent_size, audio_in=audio_in_channels)
        self.audio_proj = nn.Sequential(
            nn.Linear(latent_size, latent_size),
            nn.LayerNorm(latent_size),
        )

        # --- Expression Audio Encoder
        self.exp_wav_encoder = WavEncoder(out_dim=latent_size)
        self.exp_audio_proj = nn.Linear(latent_size, latent_size)


        self.motion_emb = nn.Linear(self.all_motion_dim, latent_size)
        self.expression_emb = nn.Linear(expression_dim, latent_size)



        # text: global + tokens
        self.text_global_proj = nn.Sequential(
            nn.Linear(text_dim, latent_size),
            nn.SiLU(),
            nn.Linear(latent_size, latent_size),
            nn.LayerNorm(latent_size),
        )
        self.text_token_proj = nn.Sequential(
            nn.Linear(text_dim, latent_size),
            nn.LayerNorm(latent_size),
        )

        # Label-condition fallback used by the wo-KET ablation.
        self.emotion_global_emb = nn.Embedding(8, latent_size)
        self.emotion_token_emb = nn.Embedding(8, latent_size)

        # fuse global cond: time + speaker + text_global
        self.global_cond_fuser = nn.Sequential(
            nn.Linear(latent_size * 3, latent_size * 2),
            nn.SiLU(),
            nn.Linear(latent_size * 2, latent_size),
        )

        # -----------------------------
        # Cross-Attention
        # -----------------------------
        self.motion_audio_attn = CrossAttention(latent_size, num_heads=head, dropout=dropout)
        self.motion_text_attn = CrossAttention(latent_size, num_heads=head, dropout=dropout)

        self.cross_attn_expr = ExpresionCrossAttention(latent_size, head) # Expression Cross-Attention


        # -----------------------------
        # DiT stacks
        # -----------------------------
        self.motion_dits = nn.ModuleList([
            DiTBlock(latent_size, num_heads=head, mlp_ratio=4.0, dropout=dropout)
            for _ in range(dit_num)
        ])


        self.expression_dits = nn.ModuleList([
            ExpresionDiTBlock(latent_size, head) for _ in range(dit_num)
        ])

        # -----------------------------
        # Output heads
        # -----------------------------
        self.motion_out_norm = nn.LayerNorm(latent_size)
        self.motion_out = nn.Linear(latent_size, self.all_motion_dim)

        self.expression_out_norm = nn.LayerNorm(latent_size)
        self.expression_out = nn.Linear(latent_size, expression_dim)

        # -----------------------------
        # DDPM buffers
        # -----------------------------
        betas = torch.linspace(0.0001, 0.02, diffusion_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]], dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer(
            "posterior_variance",
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )

    # -----------------------------------------------------
    # Helpers
    # -----------------------------------------------------
    def _prepare_time(self, t, device, batch_size):
        if isinstance(t, int):
            t = torch.full((batch_size,), t, dtype=torch.long, device=device)
        elif isinstance(t, list):
            t = torch.tensor(t, dtype=torch.long, device=device)
        return t

    def _encode_audio(self, audio: torch.Tensor, target_frames: int, audio_feat: Optional[torch.Tensor] = None):
        """
        audio: [B, T] or [B, T, C]
        return: [B, target_frames, D]
        """
        if audio_feat is None:
            audio_feat = self.wav_encoder(audio)       # [B, T_audio, D]
            audio_feat = self.audio_proj(audio_feat)   # [B, T_audio, D]

        audio_feat = align_seq_len(audio_feat, target_frames)
        return audio_feat

    def _encode_text(
        self,
        text_global_embedding: Optional[torch.Tensor],
        text_token_embedding: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        force_uncond: bool = False,
        emotion_id: Optional[torch.Tensor] = None,
    ):
        """
        text_global_embedding: [B,512] or None
        text_token_embedding : [B,77,512] or None
        return:
            text_global: [B,D]
            text_tokens: [B,77,D]
        """
        use_label_cond = (not self.use_ket) and self.use_label_as_ket and emotion_id is not None and not force_uncond
        if use_label_cond:
            emotion_id = emotion_id.to(device).long().view(-1)
            if emotion_id.shape[0] != batch_size:
                emotion_id = emotion_id[:1].repeat(batch_size)

        if use_label_cond:
            text_global = self.emotion_global_emb(emotion_id)
        elif force_uncond or (not self.use_ket) or (not self.use_gem) or text_global_embedding is None:
            text_global = torch.zeros(batch_size, self.latent_size, device=device)
        else:
            text_global = self.text_global_proj(text_global_embedding)

        if use_label_cond:
            text_tokens = self.emotion_token_emb(emotion_id).unsqueeze(1)
        elif force_uncond or (not self.use_ket) or (not self.use_lea) or text_token_embedding is None:
            text_tokens = torch.zeros(batch_size, 1, self.latent_size, device=device)
        else:
            text_tokens = self.text_token_proj(text_token_embedding)

        return text_global, text_tokens

    def _build_global_cond(
        self,
        t: torch.Tensor,
        speaker_id: torch.Tensor,
        text_global: torch.Tensor,
    ):
        t_emb = self.time_emb(t)                 # [B, D]
        s_emb = self.speaker_emb(speaker_id)     # [B, D]
        cond = torch.cat([t_emb, s_emb, text_global], dim=-1)
        cond = self.global_cond_fuser(cond)      # [B, D]
        return cond

    # -----------------------------------------------------
    # Forward
    # -----------------------------------------------------
    def forward(
        self,
        all_motion: torch.Tensor,
        expression: torch.Tensor,
        t,
        audio: torch.Tensor,
        speaker_id: torch.Tensor,
        text_global_embedding: Optional[torch.Tensor] = None,
        text_token_embedding: Optional[torch.Tensor] = None,
        emotion_id: Optional[torch.Tensor] = None,
        audio_feat: Optional[torch.Tensor] = None,
        ifInfer: bool = False,
        force_uncond: bool = False,
        **kwargs
    ):
        """
        Args:
            all_motion: [B, F, motion_dim + trans_dim + foot_dim]
            expression: [B, F, expression_dim]
            t: [B] or int
            audio: [B, T_audio] or [B, T_audio, C]
            speaker_id: [B]
            text_global_embedding: [B, 512]
            text_token_embedding:  [B, 77, 512]
            audio_feat: optional precomputed [B, T_a, D]
            force_uncond: CFG 用，无条件分支
        Returns:
            pred_noise_motion: [B, F, all_motion_dim]
            pred_noise_expr:   [B, F, expression_dim]
        """
        device = all_motion.device
        B, F, _ = all_motion.shape
        cond_expression = self.exp_time_emb(t)
        t = self._prepare_time(t, device, B)
        # classifier-free text dropout (train only)
        if self.training and (not ifInfer) and (not force_uncond) and self.use_cfg:
            if torch.rand(1).item() < self.text_drop_prob:
                force_uncond = True
        # encode conditions
        audio_feat = self._encode_audio(audio, target_frames=F, audio_feat=audio_feat)

        exp_audio_feat = kwargs.get("exp_audio_feat",None)
        if exp_audio_feat is None:
            if self.use_dual_audio_encoder:
                exp_audio_feat = self.exp_wav_encoder(audio)        # [B,t,wav_out_dim]
            else:
                exp_audio_feat = self.wav_encoder(audio)
            exp_audio_feat = self.exp_audio_proj(exp_audio_feat)    # [B,t,latent_size]


        text_global, text_tokens = self._encode_text(
            text_global_embedding,
            text_token_embedding,
            batch_size=B,
            device=device,
            force_uncond=force_uncond,
            emotion_id=emotion_id,
        )
        global_cond = self._build_global_cond(t, speaker_id, text_global)  # [B, D]

        # input embedding (只初始化一次)
        motion_feat = self.motion_emb(all_motion)       # [B, F, D]
        motion_feat = self.pe(motion_feat)
        # 先注入一次序列条件
        motion_feat = self.motion_audio_attn(motion_feat, audio_feat)
        if (self.use_ket and self.use_lea) or ((not self.use_ket) and self.use_label_as_ket):
            motion_feat = self.motion_text_attn(motion_feat, text_tokens)

        expression_feat = self.pe(self.expression_emb(expression))
        expression_feat = expression_feat + exp_audio_feat
        expression_feat = self.cross_attn_expr(expression_feat, exp_audio_feat)

        # DiT stacks
        for block in self.motion_dits:
            motion_feat = block(motion_feat, global_cond)

        for block in self.expression_dits:
            expression_feat = block(expression_feat, cond_expression)

        # heads
        pred_motion = self.motion_out(self.motion_out_norm(motion_feat))
        pred_expr = self.expression_out(self.expression_out_norm(expression_feat))
        return pred_motion, pred_expr

    # -----------------------------------------------------
    # DDPM q_sample
    # -----------------------------------------------------
    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise, noise

    # -----------------------------------------------------
    # Inference
    # -----------------------------------------------------
    @torch.no_grad()
    def inference(
        self,
        audio: torch.Tensor,
        speaker_id: torch.Tensor,
        num_frames: int,
        text_global_embedding: Optional[torch.Tensor] = None,
        text_token_embedding: Optional[torch.Tensor] = None,
        emotion_id: Optional[torch.Tensor] = None,
        guidance_scale: float = 1,
        ddim_steps: Optional[int] = None,
        ddim_eta: float = 0.0,
    ):
        """
        推理:
            audio -> motion, expression
        """
        device = audio.device
        B = audio.shape[0]

        motion_t = torch.randn(B, num_frames, self.all_motion_dim, device=device)
        expression_t = torch.randn(B, num_frames, self.expression_dim, device=device)

        # precompute audio feature once
        audio_feat = self.wav_encoder(audio)
        audio_feat = self.audio_proj(audio_feat)
        audio_feat = align_seq_len(audio_feat, num_frames)

        if self.use_dual_audio_encoder:
            exp_audio_feat = self.exp_wav_encoder(audio)        # [B,t,wav_out_dim]
        else:
            exp_audio_feat = self.wav_encoder(audio)
        exp_audio_feat = self.exp_audio_proj(exp_audio_feat)    # [B,t,latent_size]

        if ddim_steps is None or ddim_steps >= self.T:
            timesteps = list(reversed(range(self.T)))
            prev_timesteps = [t - 1 for t in timesteps]
        else:
            steps = torch.linspace(0, self.T - 1, steps=ddim_steps, device=device).long().unique()
            timesteps = steps.flip(0).tolist()
            prev_timesteps = steps[:-1].flip(0).tolist() + [-1]

        for t_step, prev_t_step in zip(timesteps, prev_timesteps):
            t_batch = torch.full((B,), t_step, device=device, dtype=torch.long)

            if self.use_cfg and guidance_scale is not None and guidance_scale > 1.0 and text_global_embedding is not None:
                # conditional
                pred_motion_cond, pred_expr_cond = self.forward(
                    motion_t, expression_t, t_batch, audio, speaker_id,
                    text_global_embedding=text_global_embedding,
                    text_token_embedding=text_token_embedding,
                    emotion_id=emotion_id,
                    audio_feat=audio_feat,
                    ifInfer=True,
                    force_uncond=False,
                    exp_audio_feat=exp_audio_feat
                )
                # unconditional
                pred_motion_uncond, pred_expr_uncond = self.forward(
                    motion_t, expression_t, t_batch, audio, speaker_id,
                    text_global_embedding=None,
                    text_token_embedding=None,
                    emotion_id=None,
                    audio_feat=audio_feat,
                    ifInfer=True,
                    force_uncond=True,
                    exp_audio_feat=exp_audio_feat
                )

                pred_motion = pred_motion_uncond + guidance_scale * (pred_motion_cond - pred_motion_uncond)
                pred_expr = pred_expr_uncond + guidance_scale * (pred_expr_cond - pred_expr_uncond)
            else:
                pred_motion, pred_expr = self.forward(
                    motion_t, expression_t, t_batch, audio, speaker_id,
                    text_global_embedding=text_global_embedding,
                    text_token_embedding=text_token_embedding,
                    emotion_id=emotion_id,
                    audio_feat=audio_feat,
                    ifInfer=True,
                    force_uncond=False,
                    exp_audio_feat=exp_audio_feat
                )

            if ddim_steps is None or ddim_steps >= self.T:
                alpha_t = self.alphas[t_step]
                alpha_cumprod_t = self.alphas_cumprod[t_step]
                beta_t = self.betas[t_step]

                model_mean_motion = (1.0 / torch.sqrt(alpha_t)) * (
                    motion_t - (beta_t / torch.sqrt(1.0 - alpha_cumprod_t)) * pred_motion
                )
                model_mean_expr = (1.0 / torch.sqrt(alpha_t)) * (
                    expression_t - (beta_t / torch.sqrt(1.0 - alpha_cumprod_t)) * pred_expr
                )

                if t_step > 0:
                    noise_motion = torch.randn_like(motion_t)
                    noise_expr = torch.randn_like(expression_t)

                    var = torch.sqrt(self.posterior_variance[t_step])
                    motion_t = model_mean_motion + var * noise_motion
                    expression_t = model_mean_expr + var * noise_expr
                else:
                    motion_t = model_mean_motion
                    expression_t = model_mean_expr
            else:
                alpha_t = self.alphas_cumprod[t_step]
                alpha_prev = (
                    self.alphas_cumprod[prev_t_step]
                    if prev_t_step >= 0
                    else torch.tensor(1.0, device=device, dtype=alpha_t.dtype)
                )

                pred_x0_motion = (motion_t - torch.sqrt(1.0 - alpha_t) * pred_motion) / torch.sqrt(alpha_t)
                pred_x0_expr = (expression_t - torch.sqrt(1.0 - alpha_t) * pred_expr) / torch.sqrt(alpha_t)

                sigma = ddim_eta * torch.sqrt((1.0 - alpha_prev) / (1.0 - alpha_t)) * torch.sqrt(1.0 - alpha_t / alpha_prev)
                sigma = torch.clamp(sigma, min=0.0)
                dir_scale = torch.sqrt(torch.clamp(1.0 - alpha_prev - sigma ** 2, min=0.0))

                motion_t = torch.sqrt(alpha_prev) * pred_x0_motion + dir_scale * pred_motion
                expression_t = torch.sqrt(alpha_prev) * pred_x0_expr + dir_scale * pred_expr
                if prev_t_step >= 0 and ddim_eta > 0:
                    motion_t = motion_t + sigma * torch.randn_like(motion_t)
                    expression_t = expression_t + sigma * torch.randn_like(expression_t)

        return motion_t, expression_t

    # -----------------------------------------------------
    # Save / Load
    # -----------------------------------------------------
    def save_pretrained(self, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(save_dir, "pytorch_model.bin"))

    def load_pretrained(self, ckpt_path: str, device):
        state_dict = torch.load(ckpt_path, map_location=device)
        self.load_state_dict(state_dict, strict=False)
        print(f"✅ Loaded pretrained DiT from {ckpt_path}")


# =========================================================
# Example
# =========================================================
# if __name__ == "__main__":
#     B = 2
#     F = 250
#     audio_len = 34112

#     model = DiT(
#         motion_dim=165,
#         expression_dim=100,
#         trans_dim=3,
#         foot_dim=4,
#         latent_size=512,
#         dit_num=6,
#         head=8,
#         diffusion_steps=100,
#         num_speakers=32,
#         text_dim=512,
#         text_drop_prob=0.1,
#         use_cfg=True,
#     ).cuda()

#     all_motion = torch.randn(B, F, 165 + 3 + 4).cuda()
#     expression = torch.randn(B, F, 100).cuda()
#     audio = torch.randn(B, audio_len).cuda()
#     speaker_id = torch.randint(0, 32, (B,)).cuda()
#     t = torch.randint(0, 100, (B,)).cuda()

#     # CLIP text features
#     text_global = torch.randn(B, 512).cuda()      # [B,512]
#     text_tokens = torch.randn(B, 77, 512).cuda()  # [B,77,512]

#     pred_motion, pred_expr = model(
#         all_motion=all_motion,
#         expression=expression,
#         t=t,
#         audio=audio,
#         speaker_id=speaker_id,
#         text_global_embedding=text_global,
#         text_token_embedding=text_tokens,
#     )

#     print("pred_motion:", pred_motion.shape)   # [B, F, 172]
#     print("pred_expr:", pred_expr.shape)       # [B, F, 100]
