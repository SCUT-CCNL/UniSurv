from __future__ import print_function

import argparse
import pdb
import os
import math
import sys
from timeit import default_timer as timer

import numpy as np
import pandas as pd

### Internal Imports
from dataset.dataset_survival import Generic_WSI_Survival_Dataset, Generic_MIL_Survival_Dataset
from utils.file_utils import save_pkl, load_pkl
from utils.core_utils import train, test
from utils.utils import get_custom_exp_code

### PyTorch Imports
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, sampler


def main(args):
	#### Create Results Directory
	if not os.path.isdir(args.results_dir):
		os.mkdir(args.results_dir)

	if args.k_start == -1:
		start = 0
	else:
		start = args.k_start
	if args.k_end == -1:
		end = args.k
	else:
		end = args.k_end

	fold_results = []
	folds = np.arange(start, end)
	print(f"folds: {folds}")

	### Start 5-Fold CV Evaluation.
	for i in folds:
		fold_start = timer()
		seed_torch(args.seed)
		results_pkl_path = os.path.join(args.results_dir, 'split_latest_val_{}_results.pkl'.format(i)) 
		if False and os.path.isfile(results_pkl_path) and not args.overwrite:
			print("Skipping Split %d" % i)
			continue

		### Gets the Train + Val Dataset Loader.
		csv_path = f"../AMFM/splits/5foldcv_new/tcga_{args.dataset}/splits_{i}.csv"
		train_dataset, val_dataset = dataset.return_splits(from_id=False, csv_path=csv_path)
		
		print('training: {}, validation: {}'.format(len(train_dataset), len(val_dataset)))
		datasets = (train_dataset, val_dataset)
		
		### Specify the input dimension size if using genomic features.
		if 'omic' in args.mode or args.mode == 'cluster' or args.mode == 'graph' or args.mode == 'pyramid':
			args.omic_input_dim = train_dataset.genomic_features.shape[1]
			print("Genomic Dimension", args.omic_input_dim)
		elif 'coattn' in args.mode:
			args.omic_sizes = train_dataset.omic_sizes
			print('Genomic Dimensions', args.omic_sizes)
		else:
			args.omic_input_dim = 0

		### Run Train-Val or Test on Survival Task.
		if args.task_type == 'survival':
			if args.run_mode == 'train':
				fold_result = train(datasets, i, args)
			else:
				fold_result = test(datasets, i, args)
			fold_results.append(fold_result)

		### Write Results for Each Split to PKL
		save_pkl(results_pkl_path, fold_result)
		fold_end = timer()
		print('Fold %d Time: %f seconds' % (i, fold_end - fold_start))

	### Calculate and display statistics
	if args.task_type == 'survival' and fold_results:
		if args.run_mode == 'test':
			results_df = pd.DataFrame(fold_results)
			# Calculate mean and std, and add them as new rows
			summary = results_df.drop(columns='fold').agg(['mean', 'std']).round(3)
			summary['fold'] = ['mean', 'std'] # Add labels for the summary rows
			results_df = pd.concat([results_df, summary], ignore_index=True)
			
			# Save results
			save_path = os.path.join(args.results_dir, f'{args.dataset}_test_summary.csv')
			results_df.to_csv(save_path, index=False)
			print(f'\nTest results saved to {save_path}')
			
			mean_df = results_df.loc[results_df['fold'] == 'mean']   
			print(mean_df.to_string(index=False))                    
			
			return # End of script for test mode

		
		# Extract stage1 and stage3 C-indices
		stage1_cindices = [result[0] for result in fold_results]
		stage3_cindices = [result[1] for result in fold_results]
		stage3_start_cindices = [result[2] for result in fold_results]
		
		# Calculate statistics
		stage1_mean, stage1_std = np.mean(stage1_cindices), np.std(stage1_cindices)
		stage3_mean, stage3_std = np.mean(stage3_cindices), np.std(stage3_cindices)
		stage3_start_mean, stage3_start_std = np.mean(stage3_start_cindices), np.std(stage3_start_cindices)		
		
		# Print results
		print(f"\n{'='*80}")
		print("K-FOLD CROSS VALIDATION RESULTS")
		print(f"{'='*80}")
		print(f"Stage 1 (Complete Modality):")
		print(f"  Mean C-Index: {stage1_mean:.3f} ± {stage1_std:.3f}")
		print(f"  Individual folds: {[f'{c:.3f}' for c in stage1_cindices]}")
		
		print(f"\nStage 3 (Missing Modality):")
		print(f"  Start C-Index: {stage3_start_mean:.3f} ± {stage3_start_std:.3f}")
		print(f"  Individual folds: {[f'{c:.3f}' for c in stage3_start_cindices]}")
		print(f"  Mean C-Index: {stage3_mean:.3f} ± {stage3_std:.3f}")
		print(f"  Individual folds: {[f'{c:.3f}' for c in stage3_cindices]}")
		print(f"{'='*80}")
		
		# Save detailed results
		results_df = pd.DataFrame({
			'folds': folds[:len(fold_results)],
			'stage1_cindex': stage1_cindices,
			'stage3_cindex': stage3_cindices,
			'stage3_start_cindex': stage3_start_cindices
		})

		# Save results
		if len(folds) != args.k:
			save_name = 'summary_partial_{}_{}.csv'.format(start, end)
		else:
			save_name = 'summary.csv'

		results_df.to_csv(os.path.join(args.results_dir, save_name), index=False)

### Training settings
parser = argparse.ArgumentParser(description='Configurations for Survival Analysis on TCGA Data.')
### Checkpoint + Misc. Pathing Parameters
parser.add_argument('--data_root_dir',   type=str, default='/data_20/yinwendong/CLAM_NEW/FEATURES_DIRECTORY/', help='Data directory to WSI features (extracted via CLAM')
parser.add_argument('--dataset',         type=str, default='blca', help='Dataset to use (default: blca)')
parser.add_argument('--dataset_path',    type=str, default='./dataset_csv', help='Path to dataset CSV files')
parser.add_argument('--seed', 			 type=int, default=2025, help='Random seed for reproducible experiment (default: 1)')
parser.add_argument('--k', 			     type=int, default=5, help='Number of folds (default: 5)')
parser.add_argument('--k_start',		 type=int, default=-1, help='Start fold (Default: -1, last fold)')
parser.add_argument('--k_end',			 type=int, default=-1, help='End fold (Default: -1, first fold)')
parser.add_argument('--results_dir',     type=str, default='./results', help='Results directory (Default: ./results)')
parser.add_argument('--which_splits',    type=str, default='5foldcv_new', help='Which splits folder to use in ./splits/ (Default: ./splits/5foldcv')
parser.add_argument('--split_dir',       type=str, default='tcga_blca_100', help='Which cancer type within ./splits/<which_splits> to use for training. Used synonymously for "task" (Default: tcga_blca_100)')
parser.add_argument('--log_data',        action='store_true', default=True, help='Log data using tensorboard')
parser.add_argument('--overwrite',     	 action='store_true', default=False, help='Whether or not to overwrite experiments (if already ran)')
parser.add_argument('--s1_results_dir', type=str, default=None, help='Root directory of pre-trained Stage 1 models for s23 mode.')
parser.add_argument('--s23_results_dir', type=str, default=None, help='Root directory of pre-trained Stage 2/3 models for s23 mode.')
parser.add_argument('--test_missing_rates', type=float, nargs='+', default=[0.25, 0.5, 0.75], help='List of missing rates to test (e.g., 0.25 0.5 0.75).')

### Model Parameters.
parser.add_argument('--model_type',      type=str, choices=['snn', 'deepset', 'amil', 'mi_fcn', 'mcat'], default='mcat', help='Type of model (Default: mcat)')
parser.add_argument('--mode',            type=str, choices=['omic', 'path', 'pathomic', 'cluster', 'coattn'], default='coattn', help='Specifies which modalities to use / collate function in dataloader.')
parser.add_argument('--fusion',          type=str, choices=['None', 'concat', 'bilinear'], default='concat', help='Type of fusion. (Default: concat).')
parser.add_argument('--apply_sig',		 action='store_true', default=False, help='Use genomic features as signature embeddings.')
parser.add_argument('--apply_sigfeats',  action='store_true', default=False, help='Use genomic features as tabular features.')
parser.add_argument('--drop_out',        action='store_true', default=True, help='Enable dropout (p=0.25)')
parser.add_argument('--model_size_wsi',  type=str, default='small', help='Network size of AMIL model')
parser.add_argument('--model_size_omic', type=str, default='small', help='Network size of SNN model')

### Optimizer Parameters + Survival Loss Function
parser.add_argument('--opt',             type=str, choices = ['adam', 'sgd'], default='adam')
parser.add_argument('--batch_size',      type=int, default=1, help='Batch Size (Default: 1, due to varying bag sizes)')
parser.add_argument('--gc',              type=int, default=16, help='Gradient Accumulation Step.')
#parser.add_argument('--max_epochs',      type=int, default=20, help='Maximum number of epochs to train (default: 20)')
parser.add_argument('--lr',				 type=float, default=2e-4, help='Learning rate (default: 0.0001)')
parser.add_argument('--bag_loss',        type=str, choices=['svm', 'ce', 'ce_surv', 'nll_surv', 'cox_surv'], default='nll_surv', help='slide-level classification loss function (default: ce)')
parser.add_argument('--label_frac',      type=float, default=1.0, help='fraction of training labels (default: 1.0)')
parser.add_argument('--bag_weight',      type=float, default=0.7, help='clam: weight coefficient for bag-level loss (default: 0.7)')
parser.add_argument('--reg', 			 type=float, default=1e-5, help='L2-regularization weight decay (default: 1e-5)')
parser.add_argument('--alpha_surv',      type=float, default=0.0, help='How much to weigh uncensored patients')
parser.add_argument('--reg_type',        type=str, choices=['None', 'omic', 'pathomic'], default='None', help='Which network submodules to apply L1-Regularization (default: None)')
parser.add_argument('--lambda_reg',      type=float, default=1e-4, help='L1-Regularization Strength (Default 1e-4)')
parser.add_argument('--weighted_sample', action='store_true', default=True, help='Enable weighted sampling')
parser.add_argument('--early_stopping',  action='store_true', default=False, help='Enable early stopping')

### Three-Stage Training Parameters
parser.add_argument('--run_mode', type=str, choices=['train', 'test'], default='train', help='Run mode: train or test (default: train)')
parser.add_argument('--training_mode',   type=str, choices=['s1', 's2', 's3','s123', 's23', 's12'], default='s123', help='Training mode: s1, s2, s3, s123(default: s123)')
parser.add_argument('--base_epochs', type=int, default=20, help='Number of epochs for base model training (default: 10)')
parser.add_argument('--gen_epochs', type=int, default=10, help='Number of epochs for DiT generator training (default: 10)')
parser.add_argument('--ft_epochs', type=int, default=10, help='Number of epochs for Stage 3 LoRA fine-tuning (default: 50)')
parser.add_argument('--ft_patience', type=int, default=10, help='Early stopping patience for Stage 3 (default: 10)')
parser.add_argument('--ft_lr', type=float, default=1e-4, help='Learning rate for Stage 3 LoRA fine-tuning (default: 1e-4)')
parser.add_argument('--gen_lr', type=float, default=1e-4, help='Learning rate for DiT generator training (default: 1e-4)')


### DiT Generator Parameters (Stage 2)
parser.add_argument('--model_size', type=int, default=256, help='Hidden size for DiT generator (default: 256)')
parser.add_argument('--dit_depth',       type=int, default=2, help='Depth of DiT generator (default: 12)')
parser.add_argument('--dit_num_heads',   type=int, default=8, help='Number of attention heads in DiT (default: 16)')
parser.add_argument('--dit_type',  type=str, default='hybrid',
                    choices=['fcdit', 'standard', 'mmdit', 'hybrid', 'cross_attn', 'uni_dit', 'uni_dit_plus', 'unet', 'in_context'], help='Block type for DiT generator (default: hybrid)')
parser.add_argument('--norm_type',       type=str, choices=['rms', 'layer'], default='rms', help='Normalization type for DiT (default: rmsnorm)')
parser.add_argument('--dif_steps', type=int, default=1000, help='Number of diffusion steps (default: 1000)')
parser.add_argument('--sampling_steps',    type=int, default=250, help='Number of sampling steps (default: 250)')	
parser.add_argument('--noise_schedule',  type=str, default='linear', help='Noise schedule for diffusion (default: linear)')
parser.add_argument('--ckpt_every',      type=int, default=10, help='Checkpoint saving interval (default: 2)')

# moe_mlp
parser.add_argument('--use_moe', action='store_true', help='Use MoE in DiT (default: False)')
parser.add_argument('--num_experts', type=int, default=4, help='Number of experts for MoE (default: 4)')
parser.add_argument('--gating_type', type=str, default='sparse', help='Gating type for MoE (default: sparse)')
parser.add_argument('--top_k', type=int, default=2, help='Number of experts to activate for Sparse MoE (default: 2)')
parser.add_argument('--moe_aux_weight', type=float, default=0.1, help='Auxiliary loss weight (default: 0.1)')

# classifier free guidance
parser.add_argument('--cfg_scale', type=float, default=2.0, help='Classifier-free guidance scale (default: 1.5)')
parser.add_argument('--cfg_drop_prob', type=float, default=0.1, help='Classifier-free guidance drop probability (default: 0.1)')

### LoRA Parameters (Stage 3)
parser.add_argument('--lora_r',          type=int, default=8, help='LoRA rank (default: 8)')
parser.add_argument('--lora_alpha',      type=int, default=32, help='LoRA alpha scaling factor (default: 16)')

### km_perceiver Parameters
parser.add_argument('--wsi_compressor_type', type=str, default='km_perceiver',
                    choices=['km_perceiver', 'perceiver', 'km_cluster'],
                    help='WSI compressor type (default: km_perceiver)')
parser.add_argument('--perceiver_depth', type=int, default=2, help='Depth of Perceiver (default: 2)')
parser.add_argument('--num_clusters',    type=int, default=32, help='Number of clusters for WSI compressor (default: 16)')
parser.add_argument('--num_latents', type=int, default=256, help='Number of latents in total (default: 256)')
parser.add_argument('--dis_metric',  type=str, default='cosine',
                    help='Distance metric for the KMeansGuidedPerceiver encoder.')
					
args = parser.parse_args()
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
args.split_dir = f'tcga_{args.dataset}'
### Creates Experiment Code from argparse + Folder Name to Save Results
args = get_custom_exp_code(args)
args.task = '_'.join(args.split_dir.split('_')[:2]) + '_survival'
print("Experiment Name:", args.exp_code)

### Sets Seed for reproducible experiments.
def seed_torch(seed=7):
	import random
	random.seed(seed)
	os.environ['PYTHONHASHSEED'] = str(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if device.type == 'cuda':
		torch.cuda.manual_seed(seed)
		torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
	torch.backends.cudnn.benchmark = False
	torch.backends.cudnn.deterministic = True

seed_torch(args.seed)

encoding_size = 1024
settings = {'num_splits': args.k, 
			'k_start': args.k_start,
			'k_end': args.k_end,
			'task': args.task,
			#'max_epochs': args.max_epochs,
			'base_epochs': args.base_epochs,
			'gen_epochs': args.gen_epochs,
			'ft_epochs': args.ft_epochs,
			'results_dir': args.results_dir, 
			'lr': args.lr,
			'experiment': args.exp_code,
			'reg': args.reg,
			'label_frac': args.label_frac,
			'bag_loss': args.bag_loss,
			'bag_weight': args.bag_weight,
			'seed': args.seed,
			'model_type': args.model_type,
			'model_size_wsi': args.model_size_wsi,
			'model_size_omic': args.model_size_omic,
			"use_drop_out": args.drop_out,
			'weighted_sample': args.weighted_sample,
			'gc': args.gc,
			'opt': args.opt,
			'training_mode': args.training_mode,
			'ft_lr': args.ft_lr,
			'lora_r': args.lora_r,
			'lora_alpha': args.lora_alpha,
			'moe_aux_weight': args.moe_aux_weight,
			'gating_type': args.gating_type,
			'top_k': args.top_k,
			'num_experts': args.num_experts,
			}
print('\nLoad Dataset')

if 'survival' in args.task:
	args.n_classes = 4
	csv_path= f"../AMFM/datasets_csv_new/tcga_{args.dataset}_all_clean_three_class.csv"
	dataset = Generic_MIL_Survival_Dataset(csv_path=csv_path,
                                           mode=args.mode,
                                           apply_sig=args.apply_sig,
                                           data_dir=os.path.join(args.data_root_dir, f"tcga-{args.dataset}".upper()),
                                           shuffle=False,
                                           seed=args.seed,
                                           print_info=True,
                                           patient_strat=False,
                                           n_bins=4,
                                           label_col='survival_months',
                                           ignore=[])   
else:
	raise NotImplementedError

if isinstance(dataset, Generic_MIL_Survival_Dataset):
	args.task_type = 'survival'
else:
	raise NotImplementedError

### Creates results_dir Directory.
if not os.path.isdir(args.results_dir):
	os.mkdir(args.results_dir)

args.results_dir = os.path.join(args.results_dir)
if not os.path.isdir(args.results_dir):
	os.makedirs(args.results_dir)
print("logs saved at ", args.results_dir)

if ('summary_latest.csv' in os.listdir(args.results_dir)) and (not args.overwrite):
	print("Exp Code <%s> already exists! Exiting script." % args.exp_code)
	sys.exit()

### Sets the absolute path of split_dir
args.split_dir = os.path.join('./splits', args.which_splits, args.split_dir)
print("split_dir", args.split_dir)
#assert os.path.isdir(args.split_dir)
settings.update({'split_dir': args.split_dir})

with open(args.results_dir + '/experiment_{}.txt'.format(args.exp_code), 'w') as f:
	print(settings, file=f)
f.close()

print("################# Settings ###################")
for key, val in settings.items():
	print("{}:  {}".format(key, val))        

if __name__ == "__main__":
	start = timer()
	results = main(args)
	end = timer()
	print("finished!")
	print("end script")
	print('Script Time: %f seconds' % (end - start))