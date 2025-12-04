import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_utils import MultiheadAttention, LoRAMultiheadAttention, Attn_Net_Gated, BilinearFusion
from utils.utils import NLLSurvLoss
from .encoders import WSIEncoder, OmicEncoder
from .model_transformer import KMeansGuidedPerceiver, PerceiverResampler, KMeansClusterCompressor
import loralib as lora

class MCAT_Surv(nn.Module):
    def __init__(self, fusion='concat', omic_sizes=[100, 200, 300, 400, 500, 600], n_classes=4,
                 model_size_wsi: str='small', model_size_omic: str='small', dropout=0.25,
                 wsi_compressor_type='km_perceiver', num_latents=256, num_clusters=32, perceiver_depth=2, dis_metric="cosine", alpha_surv=0.0,
                 use_lora=True, lora_r=4, lora_alpha=16):
        super(MCAT_Surv, self).__init__()
        self.fusion = fusion
        self.n_classes = n_classes
        
        self.wsi_encoder = WSIEncoder(model_size_wsi=model_size_wsi)
        self.omic_encoder = OmicEncoder(omic_sizes=omic_sizes, model_size_omic=model_size_omic)

        size_dict_WSI = {"small": [1024, 256, 256], "big": [1024, 512, 384]}
        size = size_dict_WSI[model_size_wsi]

        ### Multihead Attention (conditionally with LoRA)
        if use_lora:
            self.coattn = LoRAMultiheadAttention(
                embed_dim=256, 
                num_heads=1,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.1, # default: 0.1
                enable_lora=[True, False, True],  # Q, K, V - 只对 Q 和 V 应用 LoRA
                merge_weights=False
            )
        else:
            self.coattn = MultiheadAttention(embed_dim=256, num_heads=1)

        ### Path Transformer + Attention Head
        path_encoder_layer = nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=512, dropout=dropout, activation='relu')
        self.path_transformer = nn.TransformerEncoder(path_encoder_layer, num_layers=2)
        self.path_attention_head = Attn_Net_Gated(L=size[2], D=size[2], dropout=dropout, n_classes=1)
        self.path_rho = nn.Sequential(*[nn.Linear(size[2], size[2]), nn.ReLU(), nn.Dropout(dropout)])
        
        ### Omic Transformer + Attention Head
        omic_encoder_layer = nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=512, dropout=dropout, activation='relu')
        self.omic_transformer = nn.TransformerEncoder(omic_encoder_layer, num_layers=2)
        self.omic_attention_head = Attn_Net_Gated(L=size[2], D=size[2], dropout=dropout, n_classes=1)
        self.omic_rho = nn.Sequential(*[nn.Linear(size[2], size[2]), nn.ReLU(), nn.Dropout(dropout)])
        
        ### Fusion Layer
        if self.fusion == 'concat':
            self.mm = nn.Sequential(*[nn.Linear(256*2, size[2]), nn.ReLU(), nn.Linear(size[2], size[2]), nn.ReLU()])
        elif self.fusion == 'bilinear':
            self.mm = BilinearFusion(dim1=256, dim2=256, scale_dim1=8, scale_dim2=8, mmhid=256)
        else:
            self.mm = None
        
        ### Classifier
        self.classifier = nn.Linear(size[2], n_classes)

        # 3. WSI Compressor and Auxiliary Head
        self.wsi_compressor_type = wsi_compressor_type
        if wsi_compressor_type == 'km_perceiver':
            self.wsi_compressor = KMeansGuidedPerceiver(
                embed_dim=size[1],
                num_layers=perceiver_depth,
                num_clusters=num_clusters,
                num_latents_per_cluster=num_latents // num_clusters,
                dropout=dropout
        )
        elif wsi_compressor_type == 'perceiver':
            self.wsi_compressor = PerceiverResampler(
                embed_dim=size[1],
                num_layers=perceiver_depth,
                num_latents=num_latents,
            )
        elif wsi_compressor_type == 'km_cluster':
            self.wsi_compressor = KMeansClusterCompressor(
                dim=size[1],
                num_clusters=num_clusters
            )
        else:
            self.wsi_compressor = None
        #print(f"WSI Compressor Type: {wsi_compressor_type}")

        self.dis_metric = dis_metric
        self.num_clusters = num_clusters
        
        self.wsi_classifier = nn.Linear(size[1], n_classes)
        self.wsi_aux_loss_fn = NLLSurvLoss(alpha=alpha_surv)

    def set_trainable_params(self, stage):
        """
        Args:
            stage: 'base', 'generator', 或 'lora'
        """
        if stage == 'base':
            # lora 参数标记为不可训练

            for param in self.parameters():
                param.requires_grad = True
                
            for n, p in self.named_parameters():
                if "lora_" in n:
                    p.requires_grad = False

            print("[Stage: Base]")
        elif stage == 'ft':
            for param in self.parameters():
                param.requires_grad = True

            # 使用 loralib 把非 LoRA 参数标记为不可训练
            lora.mark_only_lora_as_trainable(self)
            
            for n, p in self.named_parameters():
                if p.requires_grad and False:
                    print(f"{n} is trainable")

            print("[Stage: Lora]")

    def forward(self, **kwargs):
        x_path = kwargs['x_path']
        x_omic = [kwargs['x_omic%d' % i] for i in range(1,7)]
        cluster_ids_dict, label, c = kwargs['cluster_ids_dict'], kwargs['label'], kwargs['c']

        h_path_uncompressed = self.wsi_encoder(x_path).unsqueeze(1) # [N, 1, 256]
        h_omic_bag = self.omic_encoder(x_omic).unsqueeze(1) # [6, 1, 256]
        #print(f"h_path_uncompressed.shape: {h_path_uncompressed.shape}")
        #print(f"h_omic_bag.shape: {h_omic_bag.shape}")
        # 2. WSI Compressor for Auxiliary Task
        # h_path_compressed: [B, k*n, 256]
        if self.wsi_compressor_type == 'km_perceiver' or self.wsi_compressor_type == 'km_cluster':
            dict_key = f'k{self.num_clusters}_{self.dis_metric}'
            cluster_ids = cluster_ids_dict[dict_key].unsqueeze(0)
            h_path_compressed, _ = self.wsi_compressor(h_path_uncompressed.transpose(0, 1), cluster_ids)
        elif self.wsi_compressor_type == 'perceiver':
            h_path_compressed, _ = self.wsi_compressor(h_path_uncompressed.transpose(0, 1))
        
        h_path_pooled = h_path_compressed.mean(dim=1)
        logits_wsi_aux = self.wsi_classifier(h_path_pooled)
        hazards_wsi_aux = torch.sigmoid(logits_wsi_aux)
        S_wsi_aux = torch.cumprod(1 - hazards_wsi_aux, dim=1)
        wsi_aux_loss = self.wsi_aux_loss_fn(hazards=hazards_wsi_aux, S=S_wsi_aux, Y=label, c=c)

        # h_path_bag for co-attention: [N, B, 256]
        h_path_bag = h_path_uncompressed
        #print("h_path_bag.shape: ", h_path_bag.shape)
        #print("h_omic_bag.shape: ", h_omic_bag.shape)
        # Co-attention
        h_path_coattn, A_coattn = self.coattn(h_omic_bag, h_path_bag, h_path_bag)

        ### Path Transformer + Attention Head
        h_path_trans = self.path_transformer(h_path_coattn)
        A_path, h_path = self.path_attention_head(h_path_trans.squeeze(1))
        A_path = torch.transpose(A_path, 1, 0)
        h_path = torch.mm(F.softmax(A_path, dim=1), h_path)
        h_path = self.path_rho(h_path).squeeze()
        
        ### Omic Transformer + Attention Head
        h_omic_trans = self.omic_transformer(h_omic_bag)
        A_omic, h_omic = self.omic_attention_head(h_omic_trans.squeeze(1))
        A_omic = torch.transpose(A_omic, 1, 0)
        h_omic = torch.mm(F.softmax(A_omic, dim=1), h_omic)
        h_omic = self.omic_rho(h_omic).squeeze()
        
        ### Fusion Layer
        if self.fusion == 'bilinear':
            h = self.mm(h_path.unsqueeze(dim=0), h_omic.unsqueeze(dim=0)).squeeze()
        elif self.fusion == 'concat':
            h = self.mm(torch.cat([h_path, h_omic], axis=0))
                
        ### Survival Layer
        logits = self.classifier(h).unsqueeze(0)
        Y_hat = torch.topk(logits, 1, dim=1)[1]
        hazards = torch.sigmoid(logits)
        S = torch.cumprod(1 - hazards, dim=1)
        
        attention_scores = {'coattn': A_coattn, 'path': A_path, 'omic': A_omic}
        
        return hazards, S, Y_hat, attention_scores, wsi_aux_loss, h_path_compressed

    def forward_generative(self, **kwargs):
        """A forward pass for stage 3 fine-tuning, using generated omic features."""
        x_path = kwargs['x_path']
        h_omic_bag = kwargs['h_omic_bag']
        # 1. Encode WSI data only
        # h_path_bag for co-attention: [N, B, 256]
        h_path_bag = self.wsi_encoder(x_path).unsqueeze(1)

        # 2. Main Task (Co-attention, Transformers, Fusion)
        #print("h_omic_bag.shape: ", h_omic_bag.shape)
        #print("h_path_bag.shape: ", h_path_bag.shape)
        h_path_coattn, A_coattn = self.coattn(h_omic_bag, h_path_bag, h_path_bag)

        ### Path Transformer + Attention Head
        h_path_trans = self.path_transformer(h_path_coattn)
        A_path, h_path = self.path_attention_head(h_path_trans.squeeze(1))
        A_path = torch.transpose(A_path, 1, 0)
        h_path = torch.mm(F.softmax(A_path, dim=1), h_path)
        h_path = self.path_rho(h_path).squeeze()
        
        ### Omic Transformer + Attention Head
        h_omic_trans = self.omic_transformer(h_omic_bag)
        A_omic, h_omic = self.omic_attention_head(h_omic_trans.squeeze(1))
        A_omic = torch.transpose(A_omic, 1, 0)
        h_omic = torch.mm(F.softmax(A_omic, dim=1), h_omic)
        h_omic = self.omic_rho(h_omic).squeeze()
        
        ### Fusion Layer
        if self.fusion == 'bilinear':
            h = self.mm(h_path.unsqueeze(dim=0), h_omic.unsqueeze(dim=0)).squeeze()
        elif self.fusion == 'concat':
            h = self.mm(torch.cat([h_path, h_omic], axis=0))
                
        ### Survival Layer
        logits = self.classifier(h).unsqueeze(0)
        Y_hat = torch.topk(logits, 1, dim=1)[1]
        hazards = torch.sigmoid(logits)
        S = torch.cumprod(1 - hazards, dim=1)
        
        attention_scores = {'coattn': A_coattn, 'path': A_path, 'omic': A_omic}
        
        # In this mode, we don't compute the aux loss or return compressed features
        return hazards, S, Y_hat, attention_scores, torch.tensor(0.0), None
