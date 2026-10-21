import os
import wandb
import torch
import monai
import psutil
import random
import argparse
import numpy as np
import pandas as pd
import torch.nn.functional as F

from tqdm import tqdm
from peft import get_peft_model
from torch.amp import autocast
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from generative.inferers import DiffusionInferer
from generative.networks.schedulers import DDPMScheduler

from src import const
from src.utils import log_metrics
from src.model import save_lora_checkpoint
from src.networks import init_latent_diffusion
from src.lora import build_lora_config, LORA_TARGET_MODULES
from src.data import get_dataset_from_pd, latent_transforms

# This script executes the first training stage of MC-LDM.
# It fine-tunes the Latent Diffusion Model (LDM) through Low-Rank Adaptation (LoRA).
# The pre-trained LDM checkpoint and the latents extracted by the autoencoder are required.
# Parts of this code are derived from the original BrLP repository (https://github.com/LemuelPuglisi/BrLP).
# Author: Antonio Scardace

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_name',      type=str,   required=True, help='Name of the experiment for logging and saving checkpoints.')
    parser.add_argument('--dataset_csv',   type=str,   required=True, help='Path to the CSV file containing dataset metadata and splits.')
    parser.add_argument('--diff_ckpt',     type=str,   required=True, help='Path to the pre-trained Latent Diffusion Model checkpoint.')
    parser.add_argument('--dropout_prob',  type=float, default=1e-1,   help='Dropout probability for the LoRA layers.')
    parser.add_argument('--weight_decay',  type=float, default=1e-2,  help='Weight decay (L2 penalty) for the optimizer.')
    parser.add_argument('--lr',            type=float, default=5e-4,  help='Learning rate for the optimizer.')
    parser.add_argument('--rank',          type=int,   default=32,    help='Rank (r) parameter for the Low-Rank Adaptation (LoRA) matrices.')
    parser.add_argument('--alpha',         type=int,   default=64,    help='Scaling factor (alpha) for the LoRA modules.')
    parser.add_argument('--n_epochs',      type=int,   default=50,    help='Total number of training epochs.')
    parser.add_argument('--batch_size',    type=int,   default=8,     help='Number of samples per training batch.')
    parser.add_argument('--scale_batches', type=int,   default=16,    help='Number of batches used to estimate the scale factor of the latents.')
    parser.add_argument('--num_workers',   type=int,   default=psutil.cpu_count(logical=False), help='Number of subprocesses for data loading.')
    args = parser.parse_args()

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    EXP_DIR = os.path.abspath(os.path.join(BASE_DIR, '..', 'runs', args.exp_name))
    OUTPUT_PATH = os.path.join(EXP_DIR, 'checkpoints')
    CACHE_PATH = os.path.join(EXP_DIR, 'unet_cache')
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    os.makedirs(CACHE_PATH, exist_ok=True)

    include = {'dropout_prob', 'weight_decay', 'lr', 'rank', 'alpha', 'n_epochs', 'batch_size', 'scale_batches'}
    config = {k: v for k, v in vars(args).items() if k in include}
    wandb.init(
        project='MC-LDM',
        name=args.exp_name,
        config=config,
        settings=wandb.Settings(x_disable_stats=True, x_disable_meta=True)
    )

    wandb.define_metric('epoch', hidden=True)
    wandb.define_metric('train/*', step_metric='epoch')
    wandb.define_metric('valid/*', step_metric='epoch')

    # Sets fixed seeds to ensure reproducibility.
    # This removes randomness and ensures consistent results across runs.

    monai.utils.set_determinism(42)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    # Splits the dataset into training and validation subsets based on the CSV metadata.
    # Initializes the corresponding DataLoaders, shuffling the training phase only.
    # Every transform is deterministic, so both subsets share the same on-disk cache.

    LATENT_COLUMNS = ['latent_path']
    transforms_fn = latent_transforms(LATENT_COLUMNS)

    dataset_df = pd.read_csv(args.dataset_csv)
    train_df = dataset_df[dataset_df.split == 'train']
    valid_df = dataset_df[dataset_df.split == 'valid']
    train_dataset = get_dataset_from_pd(train_df, transforms_fn, CACHE_PATH)
    valid_dataset = get_dataset_from_pd(valid_df, transforms_fn, CACHE_PATH)

    loader_kwargs = {
        'num_workers': args.num_workers,
        'batch_size': args.batch_size,
        'persistent_workers': args.num_workers > 0,
        'pin_memory': True
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    valid_loader = DataLoader(valid_dataset, shuffle=False, **loader_kwargs)
    loaders = { 'train': train_loader, 'valid': valid_loader }

    # Allocates the model on the selected hardware and configures the loss function.
    # Integrates LoRA via PEFT, injecting trainable low-rank matrices into the target modules.
    # The base weights are left frozen.
    # Initializes the optimizer and the AMP GradScaler.
    # The optimization step is restricted to the added LoRA parameters.

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    diffusion = init_latent_diffusion(const.CROSS_ATTENTION_DIM, args.diff_ckpt).to(DEVICE)

    lora_config = build_lora_config(args.rank, args.alpha, args.dropout_prob, LORA_TARGET_MODULES)
    diffusion = get_peft_model(diffusion, lora_config)
    diffusion.print_trainable_parameters()

    scheduler = DDPMScheduler(schedule='scaled_linear_beta', beta_start=0.0015, beta_end=0.0205)
    inferer = DiffusionInferer(scheduler=scheduler)
    params = [param for param in diffusion.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, args.lr, weight_decay=args.weight_decay)

    use_amp = DEVICE.type == 'cuda'
    scaler = GradScaler(DEVICE.type, enabled=use_amp)

    # Estimates the overall scale of the training latents over a few batches.
    # They are standardized to unit variance, the magnitude the noise schedule assumes.
    # The per-batch deviations are pooled quadratically rather than averaged.
    # The mean of several standard deviations underestimates that of the whole sample.

    stds = [batch['latent'].std().item() for _, batch in zip(range(args.scale_batches), train_loader)]
    scale_factor = float(1.0 / np.sqrt(np.mean(np.square(stds))))
    print('Scale factor estimated over', len(stds), 'batches:', scale_factor)

    # Executes the main loop, alternating between optimization and validation phases.
    # Applies gradient scaling and clipping during backpropagation.
    # A fixed generator draws the noise and the timesteps during validation.
    # The validation loss is therefore comparable across epochs.
    # Logs the results to WandB and saves the LoRA weights if the validation loss improves.

    best_valid_loss = float('inf')

    for epoch in range(args.n_epochs):
        for mode in ['train', 'valid']:

            diffusion.train(mode == 'train')
            generator = None if mode == 'train' else torch.Generator(device=DEVICE).manual_seed(0)
            epoch_loss = 0

            description = 'Epoch [%d] in [%s]' % (epoch, mode)
            for batch in tqdm(loaders[mode], description, unit='batch'):
                latents = batch['latent'].to(DEVICE) * scale_factor
                context = batch['context'].to(DEVICE)

                with autocast(DEVICE.type, enabled=use_amp), torch.set_grad_enabled(mode == 'train'):
                    noise = torch.randn(latents.shape, device=DEVICE, generator=generator)
                    timesteps = torch.randint(0, scheduler.num_train_timesteps, (latents.shape[0],), device=DEVICE, generator=generator).long()
                    noise_pred = inferer(inputs=latents, diffusion_model=diffusion, noise=noise, timesteps=timesteps, condition=context, mode='crossattn')
                    loss = F.mse_loss(noise.float(), noise_pred.float())

                if mode == 'train':
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()

                epoch_loss += loss.item()

            mean_loss = epoch_loss / len(loaders[mode])
            log_metrics(mode, epoch, mean_loss)

            if mode == 'valid' and mean_loss < best_valid_loss:
                best_valid_loss = mean_loss
                filepath = save_lora_checkpoint(diffusion, args.rank, args.alpha, args.dropout_prob, LORA_TARGET_MODULES, scale_factor, OUTPUT_PATH)
                print('New best model saved at epoch', epoch, 'with MSE', best_valid_loss, 'in', filepath)

    wandb.finish()