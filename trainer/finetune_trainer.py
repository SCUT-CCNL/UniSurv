import numpy as np
import torch
#from tqdm import tqdm

def train_loop_finetune(epoch, mcat_model, loader, optimizer, cached_features, loss_fn, gc=16):
    """
    Stage 3: Fine-tuning loop for the LoRA-enabled MCAT model.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    mcat_model.train() # Set MCAT to train mode (but only LoRA layers will be updated)
    mcat_model.set_trainable_params('ft')
    total_loss = 0
    #pbar = tqdm(loader, desc=f'Epoch {epoch} [Stage 3 Fine-tuning]')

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

        # 1. Retrieve pre-generated omic features from cache
        case_id = loader.dataset.slide_data['case_id'].iloc[batch_idx]
        generated_omic = cached_features[case_id].to(device)
        
        # 2. Train MCAT model with real WSI and generated omics
        # The forward_generative method takes pre-encoded features
        hazards, S, Y_hat, _, _, _ = mcat_model.forward_generative(
            x_path=data_WSI,
            h_omic_bag=generated_omic.transpose(0, 1),
            cluster_ids=cluster_ids, 
            label=label, 
            c=c
        )

        # 3. Calculate loss and perform backpropagation
        loss = loss_fn(hazards=hazards, S=S, Y=label, c=c)
        loss = loss / gc
        loss.backward()

        if (batch_idx + 1) % gc == 0:
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * gc

    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch} Fine-tuning Finished. Average Loss: {avg_loss:.4f}")
    return avg_loss

def validate_finetune(epoch, mcat_model, loader, loss_fn, cached_features, early_stopping=None, monitor_cindex=None, results_dir=None):
    """
    Validation loop for Stage 3 fine-tuning.
    Similar to coattn_trainer's validate function with early stopping and monitor support.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mcat_model.eval()

    all_risk_scores = np.zeros((len(loader)))
    all_censorships = np.zeros((len(loader)))
    all_event_times = np.zeros((len(loader)))
    total_loss = 0
    
    # case-id
    case_ids = loader.dataset.slide_data['case_id']
    
    with torch.no_grad():
        for batch_idx, (data_WSI, cluster_ids_dict, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, label, event_time, c) in enumerate(loader):
            case_id = case_ids.iloc[batch_idx]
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

            # Retrieve pre-generated omic features from cache
            case_id = loader.dataset.slide_data['case_id'].iloc[batch_idx]
            generated_omic = cached_features[case_id].to(device)

            # Get predictions
            hazards, S, Y_hat, _, _, _ = mcat_model.forward_generative(
                x_path=data_WSI, h_omic_bag=generated_omic.transpose(0, 1),
                cluster_ids=cluster_ids, label=label, c=c
            )
            
            loss = loss_fn(hazards=hazards, S=S, Y=label, c=c)
            total_loss += loss.item()

            risk = -torch.sum(S, dim=1).cpu().numpy()
            
            all_risk_scores[batch_idx] = risk
            all_censorships[batch_idx] = c.item()
            all_event_times[batch_idx] = event_time.item()

    # Calculate metrics
    val_loss = total_loss / len(loader)
    
    from sksurv.metrics import concordance_index_censored
    c_index = concordance_index_censored(
        (1-all_censorships).astype(bool), 
        all_event_times, 
        all_risk_scores
    )[0]

    # Print validation results
    if epoch >= 0:
        val_epoch_str = 'Epoch: {}, val_loss: {:.4f}, c_index: {:.4f}'.format(epoch, val_loss, c_index)
        print(val_epoch_str)

    # Monitor C-Index and save best model
    '''
    if monitor_cindex:
        monitor_cindex(c_index, mcat_model, ckpt_name=os.path.join(results_dir, f"s_{cur}_stage3_best_lora.pt"))
    '''
    # Early stopping based on validation loss
    stop = False
    '''
    if early_stopping:
        assert results_dir
        early_stopping(epoch, val_loss, mcat_model, ckpt_name=os.path.join(results_dir, f"s_{cur}_stage3_earlystop_lora.pt"))
        
        if early_stopping.early_stop:
            print("Early stopping")
            stop = True
    '''
    return stop, c_index


from sksurv.metrics import concordance_index_censored

def validate_partial_missing(loader, model_complete, model_missing, missing_mask_df, cached_features, loss_fn, args):
    """
    Validation loop for partial missing data scenarios.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_complete.eval()
    model_missing.eval()

    all_risk_scores = np.zeros((len(loader)))
    all_censorships = np.zeros((len(loader)))
    all_event_times = np.zeros((len(loader)))
    
    case_ids = loader.dataset.slide_data['case_id']
    
    with torch.no_grad():
        for batch_idx, (data_WSI, cluster_ids_dict, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, label, event_time, c) in enumerate(loader):
            case_id = case_ids.iloc[batch_idx]
            # Check if the current sample is marked as missing
            is_missing = missing_mask_df.loc[missing_mask_df['case_id'] == case_id, 'is_missing'].values[0]

            # Move common data to device
            data_WSI = data_WSI.to(device)
            cluster_ids_dict = {k: v.to(device) for k, v in cluster_ids_dict.items()}
            label = label.type(torch.LongTensor).to(device)
            c = c.type(torch.FloatTensor).to(device)

            if is_missing:
                # Use model_missing for missing data
                dict_key = f'k{model_missing.num_clusters}_{model_missing.dis_metric}'
                cluster_ids = cluster_ids_dict[dict_key].unsqueeze(0)
                generated_omic = cached_features[case_id].to(device)
                
                hazards, S, _, _, _, _ = model_missing.forward_generative(
                    x_path=data_WSI, h_omic_bag=generated_omic.transpose(0, 1),
                    cluster_ids=cluster_ids, label=label, c=c
                )
            else:
                # Use model_complete for complete data
                data_omic1 = data_omic1.type(torch.FloatTensor).to(device)
                data_omic2 = data_omic2.type(torch.FloatTensor).to(device)
                data_omic3 = data_omic3.type(torch.FloatTensor).to(device)
                data_omic4 = data_omic4.type(torch.FloatTensor).to(device)
                data_omic5 = data_omic5.type(torch.FloatTensor).to(device)
                data_omic6 = data_omic6.type(torch.FloatTensor).to(device)

                hazards, S, _, _, _, _ = model_complete(
                    label=label, c=c, 
                    x_path=data_WSI, cluster_ids_dict=cluster_ids_dict,
                    x_omic1=data_omic1, x_omic2=data_omic2, x_omic3=data_omic3, 
                    x_omic4=data_omic4, x_omic5=data_omic5, x_omic6=data_omic6
                )

            risk = -torch.sum(S, dim=1).cpu().numpy()
            all_risk_scores[batch_idx] = risk
            all_censorships[batch_idx] = c.item()
            all_event_times[batch_idx] = event_time.item()

    # Calculate C-Index
    c_index = concordance_index_censored(
        (1 - all_censorships).astype(bool), 
        all_event_times, 
        all_risk_scores
    )[0]

    return c_index
