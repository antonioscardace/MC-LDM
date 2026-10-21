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
from torch.amp import autocast
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from generative.networks.schedulers import DDPMScheduler

from src import const
from src.utils import log_metrics
from src.lora import load_lora_diffusion
from src.networks import init_controlnet
from src.model import save_controlnet_checkpoint
from src.data import get_dataset_from_pd, latent_transforms

# This script executes the second training stage of MC-LDM.
# It trains the ControlNet that conditions the Latent Diffusion Model (LDM) on the baseline MRI.
# The pre-trained LDM and the LoRA checkpoint of the previous stage are required.
# Both are kept frozen during execution.
# Parts of this code are derived from the original BrLP repository (https://github.com/LemuelPuglisi/BrLP).
# Author: Antonio Scardace

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_name',     type=str,   required=True, help='Name of the experiment for logging and saving checkpoints.')
    parser.add_argument('--dataset_csv',  type=str,   required=True, help='Path to the CSV file containing the paired (baseline and follow-up) dataset metadata and splits.')
    parser.add_argument('--diff_ckpt',    type=str,   required=True, help='Path to the pre-trained Latent Diffusion Model checkpoint.')
    parser.add_argument('--lora_ckpt',    type=str,   required=True, help='Path to the LoRA checkpoint produced by the Latent Diffusion Model training stage.')
    parser.add_argument('--weight_decay', type=float, default=0.01,  help='Weight decay (L2 penalty) for the optimizer.')
    parser.add_argument('--lr',           type=float, default=2e-5,  help='Learning rate for the optimizer.')
    parser.add_argument('--n_epochs',     type=int,   default=100,   help='Total number of training epochs.')
    parser.add_argument('--batch_size',   type=int,   default=8,     help='Number of samples per training batch.')
    parser.add_argument('--num_workers',  type=int,   default=psutil.cpu_count(logical=False), help='Number of subprocesses for data loading.')
    args = parser.parse_args()

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    EXP_DIR = os.path.abspath(os.path.join(BASE_DIR, '..', 'runs', args.exp_name))
    OUTPUT_PATH = os.path.join(EXP_DIR, 'checkpoints')
    CACHE_PATH = os.path.join(EXP_DIR, 'cnet_cache')
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    os.makedirs(CACHE_PATH, exist_ok=True)

    include = {'weight_decay', 'lr', 'n_epochs', 'batch_size'}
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

    # Defines the data pipeline over the pre-computed latents of the baseline and follow-up MRIs.
    # The conditioning context is built from the covariates of the follow-up visit.
    # That is the visit the model has to synthesize.
    # Every transform is deterministic, so the records can be safely cached on disk.
    # Initializes the corresponding DataLoaders, shuffling the training phase only.

    LATENT_COLUMNS = ['starting_latent_path', 'followup_latent_path']
    transforms_fn = latent_transforms(LATENT_COLUMNS, prefix='followup_')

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

    # Allocates the LDM on the selected hardware.
    # Its LoRA adapters are rebuilt from the configuration stored in the checkpoint.
    # The adapters are then merged into the base weights and the resulting model is frozen.
    # The scale factor is read from the same checkpoint.
    # The latents must be scaled exactly as they were in the previous stage, otherwise the frozen model receives inputs it has never seen.
    # Initializes the ControlNet from the merged LDM weights.
    # The optimization step is restricted to the ControlNet parameters.

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    lora_ckpt = torch.load(args.lora_ckpt, map_location=DEVICE, weights_only=True)
    scale_factor = lora_ckpt['scale_factor']
    diffusion = load_lora_diffusion(args.diff_ckpt, lora_ckpt, DEVICE)
    print('Scale factor read from the LoRA checkpoint:', scale_factor)

    controlnet = init_controlnet(const.CROSS_ATTENTION_DIM).to(DEVICE)
    controlnet.load_state_dict(diffusion.state_dict(), strict=False)
    print('ControlNet initialized from the weights of the merged LDM.')

    scheduler = DDPMScheduler(schedule='scaled_linear_beta', beta_start=0.0015, beta_end=0.0205)
    params = [param for param in controlnet.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, args.lr, weight_decay=args.weight_decay)

    use_amp = DEVICE.type == 'cuda'
    scaler = GradScaler(DEVICE.type, enabled=use_amp)

    # Executes the main loop, alternating between optimization and validation phases.
    # The ControlNet receives the baseline latent and age as the control signal.
    # Its residuals are injected into the frozen LDM.
    # Applies gradient scaling and clipping during backpropagation.
    # A fixed generator draws the noise and the timesteps during validation.
    # Logs the results to WandB and saves the ControlNet weights if the validation loss improves.

    best_valid_loss = float('inf')

    for epoch in range(args.n_epochs):
        for mode in ['train', 'valid']:

            controlnet.train(mode == 'train')
            generator = None if mode == 'train' else torch.Generator(device=DEVICE).manual_seed(0)
            epoch_loss = 0

            description = 'Epoch [%d] in [%s]' % (epoch, mode)
            for batch in tqdm(loaders[mode], description, unit='batch'):
                starting_z = batch['starting_latent'].to(DEVICE) * scale_factor
                followup_z = batch['followup_latent'].to(DEVICE) * scale_factor
                starting_a = batch['starting_age'].to(DEVICE).float()
                context = batch['context'].to(DEVICE)
                n = starting_z.shape[0]

                with autocast(DEVICE.type, enabled=use_amp), torch.set_grad_enabled(mode == 'train'):
                    noise = torch.randn(followup_z.shape, device=DEVICE, generator=generator)
                    timesteps = torch.randint(0, scheduler.num_train_timesteps, (n,), device=DEVICE, generator=generator).long()
                    noisy_z = scheduler.add_noise(followup_z, noise=noise, timesteps=timesteps)

                    age_channel = starting_a.view(n, 1, 1, 1, 1).expand(n, 1, *starting_z.shape[-3:])
                    controlnet_cond = torch.cat([starting_z, age_channel], dim=1)
                    down_h, mid_h = controlnet(x=noisy_z, timesteps=timesteps, context=context, controlnet_cond=controlnet_cond)
                    noise_pred = diffusion(x=noisy_z, timesteps=timesteps, context=context, down_block_additional_residuals=down_h, mid_block_additional_residual=mid_h)
                    loss = F.mse_loss(noise_pred.float(), noise.float())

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
                filepath = save_controlnet_checkpoint(controlnet, scale_factor, OUTPUT_PATH)
                print('New best model saved at epoch', epoch, 'with MSE', best_valid_loss, 'in', filepath)

    wandb.finish()