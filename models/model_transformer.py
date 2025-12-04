from cmath import log
import re
from urllib.parse import _ResultMixinStr
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.model_utils import *
#from models.nys_transformer import NystromAttention

class PerceiverResamplerLayer(nn.Module):
    """Perceiver Resampler的单层实现，使用交叉注意力机制处理输入序列"""
    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, dropout=0.25):
        super(PerceiverResamplerLayer, self).__init__()
        
        self.cross_attn = MultiheadAttention(embed_dim=dim, num_heads=num_heads)
        self.norm1 = nn.LayerNorm(dim)
        
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(dim)
        
    def forward(self, latents, inputs, mask=None):

        # 调整输入维度以匹配MultiheadAttention的要求 [seq_len, batch_size, embed_dim]
        query = self.norm1(latents).transpose(0, 1)
        key = inputs.transpose(0, 1)
        value = inputs.transpose(0, 1)
        
        # 应用交叉注意力，获取输出和注意力权重
        attn_output, A_coattn = self.cross_attn(query, key, value, key_padding_mask=None, 
                                          need_weights=True, attn_mask=mask)
        
        # 调整输出维度并添加残差连接
        latents = latents + attn_output.transpose(0, 1)
        
        # 应用前馈网络
        latents = latents + self.mlp(self.norm2(latents))
        
        return latents, A_coattn
        
class PerceiverResampler(nn.Module):
    def __init__(self, embed_dim=512, num_layers=1, num_latents=6, num_heads=8, mlp_ratio=4.0, dropout=0.25):
        super(PerceiverResampler, self).__init__()
        
        self.latent_queries = nn.Parameter(torch.randn(1, num_latents, embed_dim))
        nn.init.normal_(self.latent_queries, std=0.02)  
        
        self.input_proj = nn.Linear(embed_dim, embed_dim)
        
        self.layers = nn.ModuleList([
            PerceiverResamplerLayer(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
    def forward(self, features, mask=None):
        B = features.shape[0]
        
        x = self.input_proj(features)
        
        latents = self.latent_queries.expand(B, -1, -1)
        
        A_coattn = None
        for layer in self.layers:
            latents, A_coattn = layer(latents, x, mask)
        
        # 最终归一化
        output = self.norm(latents)
        
        return output, A_coattn


class KMeansGuidedPerceiver(nn.Module):
    def __init__(self, embed_dim=512, num_clusters=8, num_latents_per_cluster=8, 
                 num_layers=1, num_heads=8, mlp_ratio=4.0, dropout=0.25):

        super(KMeansGuidedPerceiver, self).__init__()
        self.num_clusters = num_clusters
        self.num_latents_per_cluster = num_latents_per_cluster
        self.embed_dim = embed_dim

        self.resamplers = nn.ModuleList([
            PerceiverResampler(
                embed_dim=embed_dim,
                num_layers=num_layers,
                num_latents=num_latents_per_cluster,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout
            ) for _ in range(num_clusters)
        ])
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=int(embed_dim * mlp_ratio), 
            dropout=dropout, 
            activation='relu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, x, cluster_ids):
        
        B, N, D = x.shape
        assert D == self.embed_dim, "Input feature dimension must match embed_dim"
        assert cluster_ids.shape == (B, N), "Shape of cluster_ids must be [B, N]"

        batch_outputs = []

        for i in range(B):
            current_x = x[i]  # [N, D]
            current_cluster_ids = cluster_ids[i]  # [N]
            
            cluster_latents_list = []
            
            for j in range(self.num_clusters):
                indices = (current_cluster_ids == j).nonzero(as_tuple=True)[0]
                
                if len(indices) == 0:
                    empty_latents = torch.zeros(self.num_latents_per_cluster, self.embed_dim, device=x.device)
                    cluster_latents_list.append(empty_latents)
                    continue

                cluster_patches = current_x[indices]  # [num_patches, D]
                
                cluster_patches = cluster_patches.unsqueeze(0)  # [1, num_patches, D]
                
                resampled_latents, _ = self.resamplers[j](cluster_patches) # [1, n, D]
                
                cluster_latents_list.append(resampled_latents.squeeze(0)) # [n, D]
            
            all_latents_for_sample = torch.cat(cluster_latents_list, dim=0) # [k*n, D]
            batch_outputs.append(all_latents_for_sample)

        
        final_latents = torch.stack(batch_outputs, dim=0) # [B, k*n, D]
        
        final_latents_transposed = final_latents.transpose(0, 1) # [k*n, B, D]
        
        interacted_latents = self.transformer_encoder(final_latents_transposed) # [k*n, B, D]

        output = interacted_latents.transpose(0, 1)
        
        return output, None


