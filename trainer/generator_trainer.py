import torch
import numpy as np
from tqdm import tqdm
import os

def train_loop_generator(epoch, mcat_model, dit_model, diffusion, loader, optimizer, gc, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    mcat_model.eval()
    for param in mcat_model.parameters():
        param.requires_grad = False

    dit_model.train()
    
    total_loss = 0.
    #pbar = tqdm(loader, desc=f'Epoch {epoch} [Generator Training]')

    optimizer.zero_grad()
    for batch_idx, (data_WSI, cluster_ids_dict, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, label, event_time, c) in enumerate(loader):
        # 获取 cluster_ids
        cluster_ids_dict = {k: v.to(device) for k, v in cluster_ids_dict.items()}
        dict_key = f'k{mcat_model.num_clusters}_{mcat_model.dis_metric}'
        cluster_ids = cluster_ids_dict[dict_key].unsqueeze(0)

        data_WSI = data_WSI.to(device)
        data_omic1 = data_omic1.type(torch.FloatTensor).to(device)
        data_omic2 = data_omic2.type(torch.FloatTensor).to(device)
        data_omic3 = data_omic3.type(torch.FloatTensor).to(device)
        data_omic4 = data_omic4.type(torch.FloatTensor).to(device)
        data_omic5 = data_omic5.type(torch.FloatTensor).to(device)
        data_omic6 = data_omic6.type(torch.FloatTensor).to(device)
        label = label.type(torch.LongTensor).to(device)
        c = c.type(torch.FloatTensor).to(device)

        x_omic = [data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6]
        
        with torch.no_grad():
            h_path_uncompressed = mcat_model.wsi_encoder(data_WSI).unsqueeze(0)
            if mcat_model.wsi_compressor_type == 'km_perceiver' or mcat_model.wsi_compressor_type == 'km_cluster':
                wsi_features_compressed, _ = mcat_model.wsi_compressor(h_path_uncompressed, cluster_ids)
            elif mcat_model.wsi_compressor_type == 'perceiver':
                wsi_features_compressed, _ = mcat_model.wsi_compressor(h_path_uncompressed)
            
            true_omic_features = mcat_model.omic_encoder(x_omic).unsqueeze(0)

        t = torch.randint(0, diffusion.num_timesteps, (true_omic_features.shape[0],), device=device)


        model_kwargs = {
            'wsi_features': wsi_features_compressed,
            'use_unconditional_wsi': torch.rand(1).item() < args.cfg_drop_prob
        }

        losses = diffusion.training_losses(dit_model, true_omic_features, t, model_kwargs)
        
        main_loss = losses["loss"].mean()
        aux_loss = losses.get("aux_loss", torch.tensor(0.0, device=main_loss.device)).mean()
        loss = main_loss + args.moe_aux_weight * aux_loss
        #print(f"main_loss: {main_loss}, aux_loss: {aux_loss}, loss: {loss}")
        loss = loss / gc
        loss.backward()

        if (batch_idx + 1) % gc == 0:
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * gc 
        #pbar.set_postfix({'loss': f'{total_loss / (batch_idx + 1):.4f}'})

    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch} Generator Training Finished. Average Loss: {avg_loss:.4f}")
    return avg_loss

def validate_generator(dit_model, mcat_model, diffusion, loader):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dit_model.eval()
    total_loss = 0.

    with torch.no_grad():
        for batch_idx, (data_WSI, cluster_ids_dict, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, label, event_time, c) in enumerate(loader):

            cluster_ids_dict = {k: v.to(device) for k, v in cluster_ids_dict.items()}
            data_WSI = data_WSI.to(device)
            x_omic = [d.type(torch.FloatTensor).to(device) for d in [data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6]]

            mcat_model.eval()
            dict_key = f'k{mcat_model.num_clusters}_{mcat_model.dis_metric}'
            cluster_ids = cluster_ids_dict[dict_key].unsqueeze(0)
            h_path_uncompressed = mcat_model.wsi_encoder(data_WSI).unsqueeze(0)
            if mcat_model.wsi_compressor_type == 'km_perceiver':
                wsi_features_compressed, _ = mcat_model.wsi_compressor(h_path_uncompressed, cluster_ids)
            elif mcat_model.wsi_compressor_type == 'perceiver':
                wsi_features_compressed, _ = mcat_model.wsi_compressor(h_path_uncompressed)
            true_omic_features = mcat_model.omic_encoder(x_omic).unsqueeze(0)

            t = torch.randint(0, diffusion.num_timesteps, (true_omic_features.shape[0],), device=device)
            model_kwargs = {'wsi_features': wsi_features_compressed}
            loss_dict = diffusion.training_losses(dit_model, true_omic_features, t, model_kwargs)
            loss = loss_dict["loss"].mean()

            total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    return avg_loss


def generate_and_cache_features(dit_model, diffusion, mcat_model, loader=[], saved_path=None, sampling_steps=50, cfg_scale=1.5):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dit_model.to(device)
    mcat_model.to(device)
    dit_model.eval()
    mcat_model.eval()

    cached_features = {}

    def _generate_for_loader(loader, cfg_scale=1.5, description=None):
        case_ids = loader.dataset.slide_data['case_id']
        with torch.no_grad():                
            for batch_idx, (data_WSI, cluster_ids_dict, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, label, event_time, c) in enumerate(loader):
                case_id = case_ids.iloc[batch_idx]

                cluster_ids_dict = {k: v.to(device) for k, v in cluster_ids_dict.items()}
                dict_key = f'k{mcat_model.num_clusters}_{mcat_model.dis_metric}'
                cluster_ids = cluster_ids_dict[dict_key].unsqueeze(0)

                data_WSI = data_WSI.to(device)

                generated_omic = sample_omic_features(
                    dit_model=dit_model,
                    diffusion=diffusion,
                    mcat_model=mcat_model,
                    data_WSI=data_WSI,
                    cluster_ids=cluster_ids,
                    batch_size=1,
                    cfg_scale=cfg_scale
                )
                cached_features[case_id] = generated_omic.cpu()

    for loader in loader:
        _generate_for_loader(loader, cfg_scale=cfg_scale)

    return cached_features

def validate_generator_survival(dit_model, mcat_model, diffusion, val_loader, loss_fn, args):
    """
    Generates features for the validation set and evaluates them on the downstream survival task.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dit_model.eval()
    mcat_model.eval()

    # 1. Generate features for the entire validation set in memory
    #saved_path = os.path.join(args.results_dir, 'val_features.pt')
    gen_features = generate_and_cache_features(dit_model, diffusion, mcat_model, [val_loader], None, args.sampling_steps, args.cfg_scale)
    from trainer.finetune_trainer import validate_finetune
    _, val_cindex = validate_finetune(
        epoch=-1, mcat_model=mcat_model, loader=val_loader, cached_features=gen_features, loss_fn=loss_fn, early_stopping=None,
        results_dir=args.results_dir
    )

    return val_cindex, gen_features

def sample_omic_features(dit_model, diffusion, mcat_model, data_WSI, cluster_ids, batch_size=1, cfg_scale=1.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 冻结所有模型
    mcat_model.eval()
    dit_model.eval()
    
    with torch.no_grad():
        h_path_uncompressed = mcat_model.wsi_encoder(data_WSI).unsqueeze(0)
        if mcat_model.wsi_compressor_type == 'km_perceiver' or mcat_model.wsi_compressor_type == 'km_cluster':
            wsi_features_compressed, _ = mcat_model.wsi_compressor(h_path_uncompressed, cluster_ids)
        elif mcat_model.wsi_compressor_type == 'perceiver':
            wsi_features_compressed, _ = mcat_model.wsi_compressor(h_path_uncompressed)
        
        z = torch.randn(batch_size, 6, dit_model.model_size, device=device)
        #print(f"z.shape: {z.shape}")
        model_kwargs = {
            'wsi_features': wsi_features_compressed,
            'guidance_scale': cfg_scale
        }

        samples = diffusion.p_sample_loop(
            dit_model,
            z.shape,
            z,
            clip_denoised=False,
            model_kwargs=model_kwargs,
            #progress=True,
            device=device
        )

    return samples
