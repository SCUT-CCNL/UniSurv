import torch
import torch.nn as nn
import numpy as np
import math
import sys
from timm.models.vision_transformer import Attention, Mlp
from models.model_utils import RMSNorm
from models.model_utils import *

def modulate(x, shift, scale):
    """
    对输入特征进行自适应层归一化调制
    :param x: 输入特征 [B, seq_len, dim]
    :param shift: 偏移参数 [B, dim]
    :param scale: 缩放参数 [B, dim]
    :return: 调制后的特征 [B, seq_len, dim]
    """
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

#################################################################################
#                             时间步嵌入层                                      #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    将标量时间步嵌入为向量表示
    """
    def __init__(self, model_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, model_size, bias=True),
            nn.SiLU(),
            nn.Linear(model_size, model_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        创建正弦时间步嵌入
        :param t: 一个1-D张量，包含N个索引，每个批次元素一个，可以是分数
        :param dim: 输出的维度
        :param max_period: 控制嵌入的最小频率
        :return: 一个(N, D)形状的位置嵌入张量
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        """
        :param t: [B] 扩散时间步
        :return: [B, model_size] 时间步嵌入
        """
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


#################################################################################
#                                 核心DiT模型                                   #
#################################################################################

class DiTBlock(nn.Module):
    """
    带有自适应层归一化零(adaLN-Zero)条件控制的DiT块
    """
    def __init__(self, model_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(model_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(model_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=model_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_size, 6 * model_size, bias=True)
        )

    def forward(self, x, t, wsi_features):
        """
        :param x: [B, seq_len, model_size] 输入特征
        :param t: [B, model_size] 时间步嵌入
        :param wsi_features: [B, seq_len_wsi, model_size] WSI特征，在标准DiT块中不使用
        :return: [B, seq_len, model_size] 处理后的特征
        """
        # 将WSI特征与时间步t融合，形成统一的条件嵌入c
        if wsi_features.dim() > 2:
            wsi_pooled = torch.mean(wsi_features, dim=1)
        else:
            wsi_pooled = wsi_features
        c = t + wsi_pooled

        # 使用融合后的条件c生成调制参数
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        # 仅在推理模式下打印调制参数
        if not self.training and False:
            print(f"shift_msa: {shift_msa}")
            print(f"scale_msa: {scale_msa}")
            print(f"gate_msa: {gate_msa}")
            print(f"shift_mlp: {shift_mlp}")
            print(f"scale_mlp: {scale_mlp}")
            print(f"gate_mlp: {gate_mlp}")
        
        # 标准DiT流程
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x

class HDiTBlock(nn.Module):
    """
    混合DiT块，结合了adaLN-Zero和交叉注意力机制
    adaLN-Zero参数由时间步嵌入生成，WSI特征通过交叉注意力与输入交互
    """
    def __init__(self, model_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        # 自注意力部分
        self.norm1 = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        self.self_attn = Attention(model_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        
        # 交叉注意力部分
        self.norm2 = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        self.cross_attn = MultiheadAttention(embed_dim=model_size, num_heads=num_heads)
        
        # MLP部分
        self.norm3 = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(model_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU()
        self.mlp = Mlp(in_features=model_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        
        # adaLN-Zero调制层
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_size, 6 * model_size, bias=True)
        )

    def forward(self, x, t, wsi_features):
        """
        :param x: [B, seq_len, model_size] 输入token序列
        :param t: [B, model_size] 时间步嵌入
        :param wsi_features: [B, seq_len_wsi, model_size] WSI特征
        :return: [B, seq_len, model_size] 处理后的特征
        """
        # 混合DiT块同时使用时间步嵌入和WSI特征
        # 将时间步嵌入作为条件信息
        c = t
        '''
        # 与 GenTron 中的 cross attention DiT 块设计保持一致
        # 对所有token进行平均池化 [B, seq_len_wsi, model_size] -> [B, model_size]
        wsi_pooled = torch.mean(wsi_features, dim=1)
        c = t + wsi_pooled
        '''
        # 从时间步嵌入生成adaLN-Zero参数
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        
        # 1. 自注意力 (带adaLN-Zero调制)
        x = x + gate_msa.unsqueeze(1) * self.self_attn(modulate(self.norm1(x), shift_msa, scale_msa))
        
        # 2. 交叉注意力 (WSI特征与输入序列交互)
        norm_x = self.norm2(x)
        query = norm_x.transpose(0, 1)  # [seq_len, B, model_size]
        key = wsi_features.transpose(0, 1)  # [seq_len_wsi, B, model_size]
        value = wsi_features.transpose(0, 1)  # [seq_len_wsi, B, model_size]
        
        cross_attn_out, _ = self.cross_attn(query, key, value, need_weights=False)
        cross_attn_out = cross_attn_out.transpose(0, 1)  # [B, seq_len, model_size]
        x = x + cross_attn_out
        
        # 3. 前馈网络 (带adaLN-Zero调制)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm3(x), shift_mlp, scale_mlp))
        
        return x

class MoEMlp(nn.Module):
    """
    增强版MoE-MLP层，支持密集和稀疏门控。
    """
    def __init__(self, model_size, mlp_ratio=4.0, num_experts=4, group_embed_dim=128, 
                 gating_type='sparse', top_k=2):
        super().__init__()
        from .model_utils import SNN_Block

        self.num_experts = num_experts
        self.gating_type = gating_type
        self.top_k = top_k

        mlp_hidden_dim = int(model_size * mlp_ratio)

        from .model_utils import SNN_Block

        self.experts = nn.ModuleList([
            nn.Sequential(
                SNN_Block(model_size, mlp_hidden_dim, dropout=0.0),
                SNN_Block(mlp_hidden_dim, model_size, dropout=0.0)
            )
            for _ in range(self.num_experts)
        ])

        gating_input_dim = model_size + group_embed_dim
        gating_hidden_dim = int(gating_input_dim / 2)
        self.gating_network = nn.Sequential(
            nn.Linear(gating_input_dim, gating_hidden_dim),
            nn.GELU(),
            nn.Linear(gating_hidden_dim, self.num_experts)
        )

    def forward(self, x, g_emb):
        gating_input = torch.cat([x, g_emb], dim=-1)
        logits = self.gating_network(gating_input)

        if self.gating_type == 'dense':
            weights = torch.softmax(logits, dim=-1)
            expert_outputs = torch.stack([expert(x) for expert in self.experts])
            final_output = torch.sum(weights.unsqueeze(-1) * expert_outputs.permute(1, 2, 0, 3), dim=2)
            return final_output, torch.tensor(0.0, device=x.device)

        elif self.gating_type == 'sparse':
            top_k_weights, top_k_indices = torch.topk(logits, self.top_k, dim=-1)
            mask = torch.zeros_like(logits).scatter_(-1, top_k_indices, 1)
            
            masked_logits = logits.masked_fill(mask == 0, -1e9)
            sparse_weights = torch.softmax(masked_logits, dim=-1)

            tokens_per_expert = torch.mean(mask.float(), dim=[0, 1])
            router_prob_per_expert = torch.mean((sparse_weights * mask).float(), dim=[0, 1])
            aux_loss = self.num_experts * torch.sum(tokens_per_expert * router_prob_per_expert)

            expert_outputs = torch.stack([expert(x) for expert in self.experts])
            final_output = torch.sum((sparse_weights * mask).unsqueeze(-1) * expert_outputs.permute(1, 2, 0, 3), dim=2)
            #print(f"final_output: {final_output.shape}")
            #print(f"aux_loss: {aux_loss}")
            return final_output, aux_loss


class UniDiTBlock(nn.Module):
    """
    高级版Uni-DiT块，集成了上下文感知MoE和统一注意力。
    """
    def __init__(self, model_size, num_heads, mlp_ratio=4.0, num_experts=4, use_moe=True, max_groups=6, group_embed_dim=128, 
                 gating_type='sparse', top_k=2, **block_kwargs):
        super().__init__()
        approx_gelu = lambda: nn.GELU()
        self.use_moe = use_moe

        self.norm1 = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        self.attn = MultiheadAttention(embed_dim=model_size, num_heads=num_heads)
        
        self.norm2 = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        if self.use_moe:
            self.group_embedding = nn.Embedding(max_groups, group_embed_dim)
            self.mlp = MoEMlp(model_size, mlp_ratio=mlp_ratio, num_experts=num_experts, group_embed_dim=group_embed_dim,
                              gating_type=gating_type, top_k=top_k)
        else:
            #print(f"use mlp !!!")
            #self.mlp = Mlp(in_features=model_size, hidden_features=int(model_size * mlp_ratio), act_layer=approx_gelu, drop=0)
            self.mlp = nn.Sequential(
                SNN_Block(model_size, int(model_size * mlp_ratio), dropout=0.0),
                SNN_Block(int(model_size * mlp_ratio), model_size, dropout=0.0)
            )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_size, 4 * model_size, bias=True)
        )

    def forward(self, x, t, wsi_features):
        shift_attn, scale_attn, shift_mlp, scale_mlp = self.adaLN_modulation(t).chunk(4, dim=1)

        x_norm1 = self.norm1(x)
        x_modulated_attn = modulate(x_norm1, shift_attn, scale_attn)
        wsi_norm = self.norm1(wsi_features)
        context = torch.cat([x_modulated_attn, wsi_norm], dim=1)

        query = x_modulated_attn.transpose(0, 1)
        key = context.transpose(0, 1)
        value = context.transpose(0, 1)

        attn_out, _ = self.attn(query, key, value, need_weights=False)
        attn_out = attn_out.transpose(0, 1)
        x_attn = x + attn_out

        x_norm2 = self.norm2(x_attn)
        x_modulated_mlp = modulate(x_norm2, shift_mlp, scale_mlp)
        
        aux_loss = torch.tensor(0.0, device=x.device)
        if self.use_moe:
            B, G, _ = x.shape
            group_ids = torch.arange(G, device=x.device).unsqueeze(0).expand(B, -1)
            g_emb = self.group_embedding(group_ids)
            mlp_out, aux_loss = self.mlp(x_modulated_mlp, g_emb)
        else:
            mlp_out = self.mlp(x_modulated_mlp)
        
        x_final = x_attn + mlp_out
        return x_final, aux_loss


class DiTBlockWithCrossAttention(nn.Module):
    """
    带有交叉注意力的DiT块，结构如图所示：自注意力->交叉注意力->前馈网络
    """
    def __init__(self, model_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        self.self_attn = Attention(model_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        self.cross_attn = MultiheadAttention(embed_dim=model_size, num_heads=num_heads)
        self.norm3 = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(model_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=model_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)

    def forward(self, x, t, wsi_features):
        """
        :param x: [B, seq_len, model_size] 输入token序列
        :param t: [B, model_size] 时间步嵌入
        :param wsi_features: [B, seq_len_wsi, model_size] WSI特征
        :return: [B, seq_len, model_size]
        """
        # 交叉注意力块使用拼接的时间步嵌入与 WSI 特征作为条件信息
        # 升维 t，使其形状为 [B, 1, model_size]
        t = t.unsqueeze(1)  # [B, 1, model_size]
        c = torch.cat((t, wsi_features), dim=1)
        # 2. 交叉注意力
        norm_x = self.norm2(x)
        query = norm_x.transpose(0, 1)  # [seq_len, B, model_size]
        key = c.transpose(0, 1)  # [seq_len_wsi + 1, B, model_size]
        value = c.transpose(0, 1)  # [seq_len_wsi + 1, B, model_size]
        
        cross_attn_out, _ = self.cross_attn(query, key, value, need_weights=False)
        cross_attn_out = cross_attn_out.transpose(0, 1)  # [B, seq_len, model_size]
        x = x + cross_attn_out
        
        self.norm2 = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(model_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=model_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)

    def forward(self, x, t, wsi_features):
        """
        :param x: [B, seq_len, model_size] input token sequence
        :param t: [B, model_size] time step embedding
        :param wsi_features: [B, seq_len_wsi, model_size] WSI features
        :return: [B, seq_len, model_size]
        """
        seq_len_x = x.shape[1]
        t = t.unsqueeze(1)  # [B, 1, model_size]

        # Concatenate x, t, and wsi_features along the sequence dimension
        full_seq = torch.cat((x, t, wsi_features), dim=1)
        #print(f"full_Seq.shape: {full_seq.shape}")

        # Self-attention on the full sequence
        full_seq = full_seq + self.self_attn(self.norm1(full_seq))

        # Remove the parts corresponding to t and wsi_features from the output
        x = full_seq[:, :seq_len_x, :]

        # Feed-forward network
        x = x + self.mlp(self.norm2(x))
        return x


class MMDiTBlock(nn.Module):
    """
    多模态DiT块 (MM-DiT Block)，同时处理组学特征和WSI特征两种模态
    按照图中结构设计：每个模态都有独立的处理分支，通过注意力机制进行交互
    """
    def __init__(self, model_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        
        # 两个模态共享的调制层，用于生成条件参数
        self.adaLN_modulation_x = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_size, 6 * model_size, bias=True)
        )
        self.adaLN_modulation_wsi = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_size, 6 * model_size, bias=True)
        )
        
        # x模态的处理分支
        self.norm1_x = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        self.linear_x = nn.Linear(model_size, model_size, bias=True)
        self.norm2_x = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(model_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU()
        self.mlp_x = Mlp(in_features=model_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        
        # wsi_features模态的处理分支
        self.norm1_wsi = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        self.linear_wsi = nn.Linear(model_size, model_size, bias=True)
        self.norm2_wsi = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        self.mlp_wsi = Mlp(in_features=model_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        
        # 注意力机制
        self.attention = MultiheadAttention(embed_dim=model_size, num_heads=num_heads)
        
        # RMSNorm用于注意力输入的归一化
        self.rms_norm = RMSNorm(model_size, eps=1e-6)

    def forward(self, x, t, wsi_features):
        """
        :param x: [B, seq_len_x, model_size] 组学特征
        :param t: [B, model_size] 时间步嵌入
        :param wsi_features: [B, seq_len_wsi, model_size] WSI特征
        :return: 处理后的x和wsi_features
        """
        '''
        # 1. 获取条件信息c（按照DiTBlock的逻辑）
        if wsi_features.dim() > 2:
            wsi_pooled = torch.mean(wsi_features, dim=1)  # [B, model_size]
        else:
            wsi_pooled = wsi_features
        '''
        #print(f"x shape: {x.shape}")
        #print(f"t shape: {t.shape}")
        #print(f"wsi_features shape: {wsi_features.shape}")
        c = t  # [B, model_size]
        
        # 2. 生成两套调制参数
        # x模态的调制参数
        shift_msa_x, scale_msa_x, gate_msa_x, shift_mlp_x, scale_mlp_x, gate_mlp_x = self.adaLN_modulation_x(c).chunk(6, dim=1)
        # wsi模态的调制参数  
        shift_msa_wsi, scale_msa_wsi, gate_msa_wsi, shift_mlp_wsi, scale_mlp_wsi, gate_mlp_wsi = self.adaLN_modulation_wsi(c).chunk(6, dim=1)
        
        # 3. 两个模态的并行处理 - 第一阶段：LayerNorm -> 调制 -> Linear
        # x模态处理
        x_norm1 = self.norm1_x(x)  # [B, seq_len_x, model_size]
        x_modulated = modulate(x_norm1, shift_msa_x, scale_msa_x)  # [B, seq_len_x, model_size]
        x_linear = self.linear_x(x_modulated)  # [B, seq_len_x, model_size]
        
        # wsi模态处理
        wsi_norm1 = self.norm1_wsi(wsi_features)  # [B, seq_len_wsi, model_size]
        wsi_modulated = modulate(wsi_norm1, shift_msa_wsi, scale_msa_wsi)  # [B, seq_len_wsi, model_size]
        wsi_linear = self.linear_wsi(wsi_modulated)  # [B, seq_len_wsi, model_size]
        
        # 4. 注意力交互
        # 拼接两个模态的特征
        combined_features = torch.cat([x_linear, wsi_linear], dim=1)  # [B, seq_len_x + seq_len_wsi, model_size]
        
        #print(f"combined_features shape: {combined_features.shape}")
        # 应用RMSNorm得到query和key
        qk_input = self.rms_norm(combined_features)  # [B, seq_len_x + seq_len_wsi, model_size]
        
        # 准备注意力输入：query=key=归一化后的拼接特征，value=原始拼接特征
        qk_input_t = qk_input.transpose(0, 1)  # [seq_len_x + seq_len_wsi, B, model_size]
        combined_features_t = combined_features.transpose(0, 1)  # [seq_len_x + seq_len_wsi, B, model_size]
        
        # 应用多头注意力
        attn_output, _ = self.attention(qk_input_t, qk_input_t, combined_features_t, need_weights=False)
        attn_output = attn_output.transpose(0, 1)  # [B, seq_len_x + seq_len_wsi, model_size]
        
        # 5. 分离注意力输出
        seq_len_x = x.shape[1]
        seq_len_wsi = wsi_features.shape[1]
        
        attn_x = attn_output[:, :seq_len_x, :]  # [B, seq_len_x, model_size]
        attn_wsi = attn_output[:, seq_len_x:, :]  # [B, seq_len_wsi, model_size]
        
        # 6. 第二阶段处理：残差连接 -> LayerNorm -> 调制 -> MLP -> 残差连接
        # x模态处理
        x_after_attn = x + gate_msa_x.unsqueeze(1) * attn_x  # 残差连接
        x_norm2 = self.norm2_x(x_after_attn)  # LayerNorm
        x_modulated2 = modulate(x_norm2, shift_mlp_x, scale_mlp_x)  # 调制
        x_mlp = self.mlp_x(x_modulated2)  # MLP
        x_out = x_after_attn + gate_mlp_x.unsqueeze(1) * x_mlp  # 残差连接
        
        # wsi模态处理
        wsi_after_attn = wsi_features + gate_msa_wsi.unsqueeze(1) * attn_wsi  # 残差连接
        wsi_norm2 = self.norm2_wsi(wsi_after_attn)  # LayerNorm
        wsi_modulated2 = modulate(wsi_norm2, shift_mlp_wsi, scale_mlp_wsi)  # 调制
        wsi_mlp = self.mlp_wsi(wsi_modulated2)  # MLP
        wsi_out = wsi_after_attn + gate_mlp_wsi.unsqueeze(1) * wsi_mlp  # 残差连接
        
        return x_out, wsi_out

class FinalLayer(nn.Module):
    """
    RobustDiT的最终输出层
    修改为输出与输入基因特征相同形状的特征
    """
    def __init__(self, model_size, feature_dim):
        super().__init__()
        self.norm_final = nn.LayerNorm(model_size, elementwise_affine=False, eps=1e-6)
        # 输出维度为feature_dim * 2，分别对应噪声和协方差
        self.linear = nn.Linear(model_size, feature_dim * 2, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_size, 2 * model_size, bias=True)
        )

    def forward(self, x, c):
        """
        :param x: [B, seq_len, model_size] 输入特征
        :param c: [B, model_size] 条件信息
        :return: [B, seq_len, feature_dim * 2] 输出特征
        """
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)  # [B, seq_len, model_size]
        x = self.linear(x)  # [B, seq_len, feature_dim * 2]
        B, seq_len, feature_dim_times_2 = x.shape
        feature_dim = feature_dim_times_2 // 2
        x = x.view(B, seq_len * 2, feature_dim)  # [B, seq_len * 2, feature_dim]
        return x


class RobustDiT(nn.Module):
    """
    用于基因特征生成的改进DiT模型，以WSI特征作为条件
    使用不同类型的DiT块处理输入
    """
    def __init__(
        self,
        feature_dim=256,      # 基因特征的维度
        model_size=256,       # 模型隐藏层维度
        depth=12,             # Transformer块的数量
        num_heads=12,         # 注意力头的数量
        mlp_ratio=4.0,        # MLP隐藏层的扩展比例
        learn_sigma=True,     # 是否学习协方差
        block_type='hybrid',  # 块类型: 'standard', 'hybrid', 或 'cross_attn'
        norm_type='layer',
        **block_kwargs,
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.feature_dim = feature_dim
        self.model_size = model_size
        self.num_heads = num_heads
        self.block_type = block_type
        self.norm_type = norm_type

        # 可学习的“无条件”WSI embedding，用于Classifier-Free Guidance
        self.unconditional_wsi_embedding = nn.Parameter(torch.randn(1, 32, model_size)) # cluster
        #self.unconditional_wsi_embedding = nn.Parameter(torch.randn(1, 256, model_size))
        # 时间步嵌入层
        self.t_embedder = TimestepEmbedder(model_size)
        
        # 根据block_type选择不同类型的DiT块
        if block_type == 'standard':
            print("using standard block!!")
            self.blocks = nn.ModuleList([
                DiTBlock(model_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
            ])
        elif block_type == 'hybrid':
            self.blocks = nn.ModuleList([
                HDiTBlock(model_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
            ])
        elif block_type == 'cross_attn':
            self.blocks = nn.ModuleList([
                DiTBlockWithCrossAttention(model_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
            ])
        elif block_type == 'in_context':
            self.blocks = nn.ModuleList([
                DiTBlockWithInContextConditioning(model_size, num_heads, mlp_ratio=mlp_ratio, **block_kwargs) for _ in range(depth)
            ])
        elif block_type == 'uni_dit':
            # 在这里可以为 UniDiTBlock 设置特定的超参数，例如 num_experts
            # 为了简单起见，我们可以在这里硬编码或通过 block_kwargs 传递
            self.blocks = nn.ModuleList([
                UniDiTBlock(model_size, num_heads, mlp_ratio=mlp_ratio, **block_kwargs) for _ in range(depth)
            ])
        elif block_type == 'mmdit':
            print(f"Using MMDiTBlock with model_size: {model_size}, num_heads: {num_heads}, mlp_ratio: {mlp_ratio}")
            self.blocks = nn.ModuleList([
                MMDiTBlock(model_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
            ])
        elif block_type == 'mmdit_bicoattn':
            print(f"Using MMDiTBlock_bicoattn with model_size: {model_size}, num_heads: {num_heads}, mlp_ratio: {mlp_ratio}, norm_type: {norm_type}")
            self.blocks = nn.ModuleList([
                MMDiTBlock_bicoattn(model_size, num_heads, mlp_ratio=mlp_ratio, norm_type=norm_type) for _ in range(depth)
            ])
        else:
            raise ValueError(f"未知的块类型: {block_type}，请选择 'standard', 'hybrid', 'cross_attn', 'mmdit', 'maskeddit', 'ssdit', 或 'uni_dit_plus'")
        
        # 最终输出层
        self.final_layer = FinalLayer(model_size, feature_dim)
        
        self.initialize_weights()

    def initialize_weights(self):
        """
        初始化模型权重
        """
        # 初始化Transformer层
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # 初始化时间步嵌入MLP
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # 将adaLN调制层的权重置零
        '''
        for block in self.blocks:
            if hasattr(block, 'adaLN_modulation'):
                nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
            # 对于MMDiTBlock，初始化两个调制层
            if hasattr(block, 'adaLN_modulation_x'):
                nn.init.constant_(block.adaLN_modulation_x[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation_x[-1].bias, 0)
            if hasattr(block, 'adaLN_modulation_wsi'):
                nn.init.constant_(block.adaLN_modulation_wsi[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation_wsi[-1].bias, 0)

        # 将输出层的权重置零
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)
        '''
    def forward(self, x, t, wsi_features, guidance_scale=1.0, use_unconditional_wsi=False):
        """
        RobustDiT的前向传播，采用高效的“批次加倍”策略实现 Classifier-Free Guidance (CFG).
        :param x: [B, N, D] 基因功能组特征序列
        :param t: [B] 扩散时间步
        :param wsi_features: [B, L, D] WSI特征
        :param guidance_scale: (float) CFG指导强度. 1.0表示禁用.
        :param use_unconditional_wsi: (bool) 训练时是否强制使用无条件embedding.
        :return: 预测的噪声.
        """
        # 训练时的标准前向传播 (包括有条件和随机的无条件情况)
        if guidance_scale == 1.0:
            pred = self._forward_impl(x, t, wsi_features, use_unconditional_wsi)
            if self.learn_sigma:
                return pred
            else:
                return pred, None

        #print(f"guidance_scale: {guidance_scale}")
        # 启用CFG：执行高效的“批次加倍”策略
        # 1. 复制输入x和t，创建[2*B, ...]的批次
        x_double = x.repeat(2, 1, 1)
        t_double = t.repeat(2)

        # 2. 准备条件和无条件WSI特征，创建[2*B, L, D]的批次
        unconditional_wsi = self.unconditional_wsi_embedding.expand(x.size(0), -1, -1)

        #   看一下 conditional_wsi 和 unconditional_wsi 的具体值,只看前10个
        #print(f"unconditional_wsi: {unconditional_wsi[:, :, :10]}")
        #print(f"wsi_features: {wsi_features[:, :, :10]}")
        #print(f"wsi_features.shape: {wsi_features.shape}")
        #print(f"unconditional_wsi.shape: {unconditional_wsi.shape}")
        wsi_double = torch.cat([wsi_features, unconditional_wsi], dim=0)

        # 3. 在[2*B]的大批次上执行一次模型前向传播
        model_out, aux_loss = self._forward_impl(x_double, t_double, wsi_double)

        # 4. 将输出拆分为条件预测和无条件预测
        conditional_pred, unconditional_pred = model_out.chunk(2, dim=0)
        
        # 仅在测试模式下看一下 conditional_pred, unconditional_pred 的具体值,只看前10个
        if False and not self.training:
            similarity = torch.cosine_similarity(conditional_pred[:, :, :10], unconditional_pred[:, :, :10], dim=2)
            print(f"similarity: {similarity}")
            print(f"conditional_pred - unconditional_pred: {conditional_pred[:, :, :10] - unconditional_pred[:, :, :10]}")
            #sys.exit()
        # 5. 应用CFG公式
        final_pred = unconditional_pred + guidance_scale * (conditional_pred - unconditional_pred)
        
        if self.learn_sigma:
            return final_pred, aux_loss
        else:
            return final_pred, None

    def _forward_impl(self, x, t, wsi_features, use_unconditional_wsi=False):
        """
        模型的单次前向传播实现.
        """
        # 根据标志决定是否使用无条件embedding
        if use_unconditional_wsi:
            wsi_features = self.unconditional_wsi_embedding.expand(x.size(0), -1, -1)

        # 时间步嵌入
        t_emb = self.t_embedder(t)  # [B, model_size]
        
        # 对WSI特征进行平均池化，用于最终层
        if wsi_features.dim() > 2:
            wsi_pooled = torch.mean(wsi_features, dim=1)
        else:
            wsi_pooled = wsi_features
        
        # 将时间步嵌入和WSI特征相加作为最终层的条件
        c = t_emb + wsi_pooled  # [B, model_size]
        
        total_aux_loss = torch.tensor(0.0, device=x.device)
        for block in self.blocks:
            if isinstance(block, UniDiTBlock):
                x, aux_loss = block(x, t_emb, wsi_features)
                total_aux_loss += aux_loss
            elif self.block_type in ['mmdit']:
                x, wsi_features = block(x, t_emb, wsi_features)
            else:
                x = block(x, t_emb, wsi_features)
        
        x = self.final_layer(x, c)  # [B, seq_len, feature_dim*2]
        #print(f"x.shape: {x.shape}")
        # 分离噪声预测和协方差预测
        
        return x, total_aux_loss
