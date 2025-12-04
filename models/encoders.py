import torch
import torch.nn as nn
from .model_utils import SNN_Block

class WSIEncoder(nn.Module):
    def __init__(self, model_size_wsi: str='small'):
        super(WSIEncoder, self).__init__()
        self.size_dict_WSI = {"small": [1024, 256, 256], "big": [1024, 512, 384]}
        
        size = self.size_dict_WSI[model_size_wsi]
        fc = [nn.Linear(size[0], size[1]), nn.ReLU()]
        fc.append(nn.Dropout(0.25))
        self.wsi_net = nn.Sequential(*fc)

    def forward(self, x_path):
        """
        Args:
            x_path (torch.Tensor): WSI patch features, shape [B, N, 1024]

        Returns:
            torch.Tensor: Encoded WSI features, shape [B, N, 256]
        """
        return self.wsi_net(x_path)

class OmicEncoder(nn.Module):
    def __init__(self, omic_sizes=[100, 200, 300, 400, 500, 600], model_size_omic: str='small'):
        super(OmicEncoder, self).__init__()
        self.size_dict_omic = {'small': [256, 256], 'big': [1024, 1024, 1024, 256]}
        
        hidden = self.size_dict_omic[model_size_omic]
        sig_networks = []
        for input_dim in omic_sizes:
            fc_omic = [SNN_Block(dim1=input_dim, dim2=hidden[0])]
            for i, _ in enumerate(hidden[1:]):
                fc_omic.append(SNN_Block(dim1=hidden[i], dim2=hidden[i+1], dropout=0.25))
            sig_networks.append(nn.Sequential(*fc_omic))
        self.sig_networks = nn.ModuleList(sig_networks)

    def forward(self, x_omic):
        """
        Args:
            x_omic (list of torch.Tensor): List of 6 omic features.

        Returns:
            torch.Tensor: Stacked omic features, shape [6, B, 256]
        """
        h_omic = [self.sig_networks[idx].forward(sig_feat) for idx, sig_feat in enumerate(x_omic)]
        return torch.stack(h_omic)
