from argparse import Namespace
from collections import OrderedDict
import os
import pickle 

from lifelines.utils import concordance_index
import numpy as np
from sksurv.metrics import concordance_index_censored

import torch
from models.model_mmdit import RobustDiT
from dataset.dataset_generic import save_splits
#from models.model_genomic import SNN
#from models.model_set_mil import MIL_Sum_FC_surv, MIL_Attention_FC_surv, MIL_Cluster_FC_surv
from models.model_base import MCAT_Surv
from utils.utils import *
from diffusion import create_diffusion

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, warmup=5, patience=15, stop_epoch=20, verbose=False):
        self.warmup = warmup
        self.patience = patience
        self.stop_epoch = stop_epoch
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf

    def __call__(self, epoch, val_loss, model, ckpt_name='checkpoint.pt'):
        score = -val_loss

        if epoch < self.warmup:
            pass
        elif self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, ckpt_name)
        elif score < self.best_score:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience and epoch > self.stop_epoch:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, ckpt_name)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, ckpt_name):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        
        # Check if this is a LoRA checkpoint (Stage 3)
        if 'lora' in ckpt_name.lower():
            import loralib as lora
            torch.save(lora.lora_state_dict(model), ckpt_name)
        else:
            torch.save(model.state_dict(), ckpt_name)
        
        self.val_loss_min = val_loss




class EMA:
    """Exponential Moving Average"""
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

    def register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data
                param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


def test(datasets: tuple, cur: int, args: Namespace):
    pass

def train(datasets: tuple, cur: int, args: Namespace):
    """Main training function that supports both single-stage and three-stage training."""
    print(f'\n{"="*60}')
    print(f'Training Fold {cur}!')
    print(f'{"="*60}')
    
    # Setup directories

    writer_dir = os.path.join(args.results_dir, str(cur))
    os.makedirs(writer_dir, exist_ok=True)
    
    # Setup tensorboard writer
    if args.log_data:
        from tensorboardX import SummaryWriter
        writer = SummaryWriter(writer_dir, flush_secs=15)
    else:
        writer = None
    
    # Setup datasets
    print('\nInit train/val splits...', end=' ')
    train_split, val_split = datasets[:2]
    save_splits(datasets[:2], ['train', 'val'], os.path.join(args.results_dir, str(cur), 'splits_{}.csv'.format(cur)))
    print('Done!')
    print("Training on {} samples".format(len(train_split)))
    print("Validating on {} samples".format(len(val_split)))
    
    # Setup loss function
    print('\nInit loss function...', end=' ')
    if args.task_type == 'survival':
        if args.bag_loss == 'ce_surv':
            loss_fn = CrossEntropySurvLoss(alpha=args.alpha_surv)
        elif args.bag_loss == 'nll_surv':
            loss_fn = NLLSurvLoss(alpha=args.alpha_surv)
        elif args.bag_loss == 'cox_surv':
            loss_fn = CoxSurvLoss()
        else:
            raise NotImplementedError
    else:
        raise NotImplementedError
    
    # Setup regularization
    if args.reg_type == 'omic':
        reg_fn = l1_reg_all
    elif args.reg_type == 'pathomic':
        reg_fn = l1_reg_modules
    else:
        reg_fn = None
    print('Done!')
    
    # Setup data loaders
    print('\nInit Loaders...', end=' ')
    train_loader = get_split_loader(train_split, training=True, testing=False, 
        weighted=args.weighted_sample, mode=args.mode, batch_size=args.batch_size)
    val_loader = get_split_loader(val_split, testing=False, mode=args.mode, batch_size=args.batch_size)
    print('Done!')
    
    # Setup model
    print('\nInit Model...', end=' ')
    model_dict = {"dropout": args.drop_out, 'n_classes': args.n_classes}
    args.fusion = None if args.fusion == 'None' else args.fusion

    if args.model_type == 'snn':
        model_dict = {'omic_input_dim': args.omic_input_dim, 'model_size_omic': args.model_size_omic, 'n_classes': args.n_classes}
        model = SNN(**model_dict)
    elif args.model_type == 'amil':
        model_dict = {'omic_input_dim': args.omic_input_dim, 'fusion': args.fusion, 'n_classes': args.n_classes}
        model = MIL_Attention_FC_surv(**model_dict)
    elif args.model_type == 'mcat':
        model_dict = {'fusion': args.fusion, 'omic_sizes': args.omic_sizes, \
                    'n_classes': args.n_classes, 'alpha_surv': args.alpha_surv, \
                    'model_size_wsi': args.model_size_wsi, \
                    'model_size_omic': args.model_size_omic, \
                    'num_latents': args.num_latents,
                    'wsi_compressor_type': args.wsi_compressor_type, \
                    'num_clusters': args.num_clusters, \
                    'perceiver_depth': args.perceiver_depth, \
                    'dis_metric': args.dis_metric, \
                    'lora_r': args.lora_r, \
                    'lora_alpha': args.lora_alpha, \
                    }
        model = MCAT_Surv(**model_dict)
    else:
        raise NotImplementedError
    
    if hasattr(model, "relocate"):
        model.relocate()
    else:
        model = model.to(torch.device('cuda'))
    print('Done!')
    #print_network(model)

    # Setup optimizer
    print('\nInit optimizer ...', end=' ')
    optimizer = get_optim(model, args)
    print('Done!')
    
    # Setup monitoring
    print('\nSetup EarlyStopping...', end=' ')
    early_stopping = EarlyStopping(warmup=0, patience=10, stop_epoch=20, verbose=True) if args.early_stopping else None
    print('Done!')

    # Check training mode
    training_mode = getattr(args, 'training_mode', 'stage1_only')
    
    print(f"Running {training_mode} Training Pipeline")
    stage1_cindex = 0
    #stage2_cindex = 0
    stage3_cindex = 0
    stage3_start_cindex = 0
    # Create fold subdirectory but don't modify args.results_dir
    fold_results_dir = os.path.join(args.results_dir, str(cur))
    os.makedirs(fold_results_dir, exist_ok=True)
    
    if '1' in training_mode:
        print(f"\n{'-'*20} STAGE 1 (Fold {cur}) {'-'*20}")
        stage1_cindex, stage1_best_epoch = train_stage1(model, train_loader, val_loader, optimizer, early_stopping, 
                                                        writer, loss_fn, reg_fn, cur, args)
        print(f"Stage 1 completed. Best C-Index: {stage1_cindex:.4f} at epoch {stage1_best_epoch}")


    if '2' in training_mode:
    # Stage 2: Train DiT generator
        print(f"\n{'-'*20} STAGE 2 (Fold {cur}) {'-'*20}")
        dit_model, gen_features, val_diffusion = train_stage2(model, train_loader, val_loader, loss_fn, args, cur)
        print("Stage 2 completed. DiT generator trained.")
        
        # Re-generate features for both train and val sets using the best DiT and the same diffusion scheduler
        
        print("\n--- Re-generating features for train/val sets with the best DiT model ---")
        s1_results_dir = args.s1_results_dir if args.s1_results_dir else args.results_dir
        stage1_ckpt_path = os.path.join(s1_results_dir, str(cur), 's1_checkpoint.pt')
        model.load_state_dict(torch.load(stage1_ckpt_path))
        from trainer.generator_trainer import generate_and_cache_features
        path = os.path.join(args.results_dir, str(cur), f"s2_gen_omics_best.pt")
        if os.path.exists(path):
            all_gen_features = torch.load(path)
        else:
            all_gen_features = {}
        
        if '3' in training_mode and args.ft_epochs > 0:
            new_gen_features = generate_and_cache_features(dit_model, val_diffusion, model, [train_loader], None, args.sampling_steps, args.cfg_scale)
            all_gen_features.update(new_gen_features)
            torch.save(all_gen_features, path)
        
    # Stage 3: LoRA fine-tuning
    if '3' in training_mode:
        cached_features_path = os.path.join(args.results_dir, str(cur), f"s2_gen_omics_best.pt")
        print(f"\n{'-'*20} STAGE 3 (Fold {cur}) {'-'*20}")
        stage3_cindex, best_epoch, stage3_start_cindex = train_stage3(model, train_loader, val_loader, loss_fn, args, cached_features_path, cur)
        print(f"Stage 3 completed. Best missing modality C-Index: {stage3_cindex:.4f} at epoch {best_epoch}")
        
    
    # Final summary for this fold
    print(f"\n{'='*60}")
    print(f"FOLD {cur} TRAINING COMPLETED")
    print(f"{'='*60}")
    print(f"Stage 1 (Complete Modality) - Best C-Index: {stage1_cindex:.4f}")
    print(f"Stage 2 (Generator Training) - Completed")
    print(f"Stage 3 (Missing Modality) - Best C-Index: {stage3_cindex:.4f}")
    print(f"{'='*60}")
        
    if writer:
        writer.close()
    return stage1_cindex, stage3_cindex, stage3_start_cindex

def train_stage1(model, train_loader, val_loader, optimizer, early_stopping, 
                writer, loss_fn, reg_fn, cur, args):
    best_cindex = 0.0
    best_epoch = 0
    
    for epoch in range(args.base_epochs):
        if args.task_type == 'survival':
            if args.mode == 'coattn':
                from trainer.coattn_trainer import train_loop_survival_coattn, validate_survival_coattn
                train_loop_survival_coattn(epoch, model, train_loader, optimizer, args.n_classes, 
                                         writer, loss_fn, reg_fn, args.lambda_reg, args.gc, args)
                stop, val_cindex = validate_survival_coattn(cur, epoch, model, val_loader, args.n_classes, 
                                                           early_stopping, writer, 
                                                           loss_fn, reg_fn, args.lambda_reg, os.path.join(args.results_dir, str(cur)), args)
                
                # Update best model
                if val_cindex > best_cindex:
                    best_cindex = val_cindex
                    best_epoch = epoch
                    torch.save(model.state_dict(), os.path.join(args.results_dir, str(cur), "s1_checkpoint.pt"))
                    print(f"Saved best model with C-Index: {best_cindex:.4f} at epoch {best_epoch}")
        
        if stop:
            break
    
    # Load best model
    model.load_state_dict(torch.load(os.path.join(args.results_dir, str(cur), "s1_checkpoint.pt")))
    
    return best_cindex, best_epoch


def train_stage2(base_model, train_loader, val_loader, loss_fn, args, cur):
    from models.model_mmdit import RobustDiT
    from diffusion import create_diffusion
    from trainer.generator_trainer import train_loop_generator, validate_generator_survival
    from torch.optim import AdamW
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load pretrained MCAT model
    base_model = base_model.to(device)
    s1_results_dir = args.s1_results_dir if args.s1_results_dir else args.results_dir
    stage1_ckpt_path = os.path.join(s1_results_dir, str(cur), 's1_checkpoint.pt')
    print(f"Loading Stage 1 checkpoint from: {stage1_ckpt_path}")
    base_model.load_state_dict(torch.load(stage1_ckpt_path))

    # Build DiT model
    if args.dit_type == "uni_dit":
        dit_model = RobustDiT(
            model_size=args.model_size, depth=args.dit_depth, 
            num_heads=args.dit_num_heads, block_type=args.dit_type, 
            use_moe=args.use_moe, num_experts=args.num_experts,
            gating_type=args.gating_type, top_k=args.top_k
        ).to(device)
    else:
        dit_model = RobustDiT(
            model_size=args.model_size,
            depth=args.dit_depth, num_heads=args.dit_num_heads,
            block_type=args.dit_type, norm_type=args.norm_type
        ).to(device)

    ema = EMA(dit_model)
    ema.register()

    train_diffusion = create_diffusion(
        timestep_respacing="", diffusion_steps=args.dif_steps,
        noise_schedule=args.noise_schedule, learn_sigma=True
    )
    val_diffusion = create_diffusion(
        timestep_respacing=str(args.sampling_steps), diffusion_steps=args.dif_steps,
        noise_schedule=args.noise_schedule, learn_sigma=True
    )
    optimizer = AdamW(dit_model.parameters(), lr=args.gen_lr, weight_decay=0)

    best_val_cindex = float('-inf')
    best_epoch = -1
    best_model_path = os.path.join(args.results_dir, str(cur), 's2_mmdit_best.pt')
    best_gen_features_path = os.path.join(args.results_dir, str(cur), 's2_gen_omics_best.pt')
    for epoch in range(args.gen_epochs):
        train_loss = train_loop_generator(epoch, base_model, dit_model, train_diffusion, train_loader, optimizer, args.gc, args)
        
        # Use EMA weights for validation
        ema.apply_shadow()
        val_cindex, gen_features = validate_generator_survival(dit_model, base_model, val_diffusion, val_loader, loss_fn, args)
        ema.restore()

        print(f"Epoch {epoch} Generator Validation Finished. Downstream C-Index: {val_cindex:.3f}")
        
        if val_cindex > best_val_cindex:
            best_val_cindex = val_cindex
            best_epoch = epoch
            # Save a checkpoint dictionary with both model and EMA weights
            torch.save({
                'model': dit_model.state_dict(),
                'ema': ema.shadow,
                'args': args,
                'epoch': epoch
            }, best_model_path)
            torch.save(gen_features, best_gen_features_path)
            print(f"Saved best DiT checkpoint and features at epoch {best_epoch} with validation c-index: {best_val_cindex:.3f}")
        
        ema.update()
        '''
        # Save EMA checkpoint periodically
        if (epoch + 1) % args.ckpt_every == 0:
            ema.apply_shadow()
            torch.save({
                'model': dit_model.state_dict(),
                'ema': ema.shadow,
                'args': args,
                'epoch': epoch
            }, os.path.join(args.results_dir, f's2_dit_epoch_{epoch+1}.pt'))
            ema.restore()
        '''
    # Save final model with EMA

    ema.apply_shadow()
    
    print(f"Loading best DiT model (EMA) from epoch {best_epoch}")
    best_checkpoint = torch.load(best_model_path, map_location='cpu')
    dit_model.load_state_dict(best_checkpoint['ema'])
    gen_features = torch.load(best_gen_features_path)
    return dit_model, gen_features, val_diffusion

def train_stage3(base_model, train_loader, val_loader, loss_fn, args, cached_features_path, cur):
    from trainer.finetune_trainer import train_loop_finetune, validate_finetune
    
    cached_features = torch.load(cached_features_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load Stage 1 MCAT model with LoRA
    base_model = base_model.to(device)
    
    s1_results_dir = args.s1_results_dir if args.s1_results_dir else args.results_dir
    stage1_ckpt_path = os.path.join(s1_results_dir, str(cur), 's1_checkpoint.pt')
    print(f"Loading Stage 1 checkpoint for LoRA fine-tuning from: {stage1_ckpt_path}")
    base_model.load_state_dict(torch.load(stage1_ckpt_path), strict=False)

    # Setup optimizer and monitoring
    optimizer = torch.optim.AdamW(base_model.parameters(), lr=args.ft_lr)
    early_stopping = EarlyStopping(warmup=0, patience=args.ft_patience if hasattr(args, 'ft_patience') else 10, 
                                   stop_epoch=5, verbose=True) if hasattr(args, 'early_stopping') and args.early_stopping else None
    
    best_cindex = 0.0
    best_epoch = 0
    start_cindex = 0.0
    # Training loop
    ft_epochs = getattr(args, 'ft_epochs', 10)
    
    for epoch in range(ft_epochs + 1):
        # Training from epoch 1 - ft_epochs
        if epoch > 0:
            train_loss = train_loop_finetune(
                epoch=epoch - 1, mcat_model=base_model, loader=train_loader, optimizer=optimizer, cached_features=cached_features, loss_fn=loss_fn, gc=args.gc
            )
        # Validation from epoch 0 - ft_epochs
        early_stop, val_cindex = validate_finetune(
            epoch=epoch - 1, mcat_model=base_model, loader=val_loader, cached_features=cached_features, loss_fn=loss_fn, early_stopping=early_stopping,
            results_dir=os.path.join(args.results_dir, str(cur))
        )
        if epoch == 0:
            start_cindex = val_cindex
        
        # Update best model
        import loralib as lora
        if val_cindex > best_cindex:
            best_cindex = val_cindex
            best_epoch = epoch - 1
            torch.save(lora.lora_state_dict(base_model), os.path.join(args.results_dir, str(cur), "s3_lora_best.pt"))
            print(f"Saved best LoRA model with C-Index: {best_cindex:.3f} at epoch {best_epoch}")
        
        if early_stop:
            break
    
    # Load best LoRA weights
    lora_state_dict = torch.load(os.path.join(args.results_dir, str(cur), "s3_lora_best.pt"))
    base_model.load_state_dict(lora_state_dict, strict=False)

    return best_cindex, best_epoch, start_cindex


import pandas as pd
from trainer.finetune_trainer import validate_partial_missing

def test(datasets: tuple, cur: int, args: Namespace):
    print(f'\n--- Testing Fold {cur} ---')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Setup datasets and dataloader
    _, val_split = datasets
    val_loader = get_split_loader(val_split, testing=False, mode=args.mode, batch_size=args.batch_size)
    print("Validating on {} samples".format(len(val_split)))

    # Load models
    model_dict = {'fusion': args.fusion, 'omic_sizes': args.omic_sizes, 'n_classes': args.n_classes, 'model_size_wsi': args.model_size_wsi, 'model_size_omic': args.model_size_omic, 'num_latents': args.num_latents, 'wsi_compressor_type': args.wsi_compressor_type, 'num_clusters': args.num_clusters, 'perceiver_depth': args.perceiver_depth, 'dis_metric': args.dis_metric, 'lora_r': args.lora_r, 'lora_alpha': args.lora_alpha}
    model_complete = MCAT_Surv(**model_dict).to(device)
    model_missing = MCAT_Surv(**model_dict).to(device)

    # Define directory for loading pretrained models and features
    load_dir_s1 = args.s1_results_dir if args.s1_results_dir else args.results_dir
    load_dir_s23 = args.s23_results_dir if args.s23_results_dir else args.results_dir

    # Load weights
    s1_ckpt_path = os.path.join(load_dir_s1, str(cur), "s1_checkpoint.pt")
    s23_lora_path = os.path.join(load_dir_s23, str(cur), "s3_lora_best.pt")

    print(f"Loading Stage 1 checkpoint from: {s1_ckpt_path}")
    model_complete.load_state_dict(torch.load(s1_ckpt_path))
    
    print(f"Loading Stage 1 checkpoint for missing model from: {s1_ckpt_path}")
    model_missing.load_state_dict(torch.load(s1_ckpt_path))
    import loralib as lora
    print(f"Loading LoRA weights from: {s23_lora_path}")
    lora_state_dict = torch.load(s23_lora_path)
    model_missing.load_state_dict(lora_state_dict, strict=False)

    # Load cached features
    cached_features_path = os.path.join(load_dir_s23, str(cur), f"s2_gen_omics_best.pt")
    print(f"Loading cached features from: {cached_features_path}")
    cached_features = torch.load(cached_features_path)

    # Load missing masks
    csv_path = f"../AMFM/splits/5foldcv_new/tcga_{args.dataset}/splits_{cur}.csv"
    mask_path = csv_path.replace('.csv', '_missing_masks.csv')
    print(f"Loading missing masks from: {mask_path}")
    missing_masks_df = pd.read_csv(mask_path)

    # Loss function
    if args.bag_loss == 'nll_surv':
        loss_fn = NLLSurvLoss(alpha=args.alpha_surv)
    else:
        raise NotImplementedError

    fold_results = {'fold': cur}
    # Construct column names based on the provided test_missing_rates
    missing_rate_cols = [f'missing_rate_{rate}' for rate in args.test_missing_rates]

    for rate_col in missing_rate_cols:
        if rate_col not in missing_masks_df.columns:
            print(f'  - Warning: Column {rate_col} not found in mask file. Skipping.')
            continue

        print(f'  - Testing with {rate_col}')
        current_mask = missing_masks_df[['case_id', rate_col]].rename(columns={rate_col: 'is_missing'})
        
        c_index = validate_partial_missing(
            loader=val_loader, 
            model_complete=model_complete, 
            model_missing=model_missing, 
            missing_mask_df=current_mask, 
            cached_features=cached_features, 
            loss_fn=loss_fn, 
            args=args
        )
        print(f'    - C-Index: {c_index:.4f}')
        fold_results[rate_col] = c_index
    
    return fold_results



