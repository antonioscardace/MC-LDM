import torch
import torch.nn as nn

from tqdm import tqdm
from torch.amp import autocast
from generative.networks.schedulers import DDIMScheduler

from src import const, utils

# Synthesizes the follow-up MRI of a subject at the age described by the context vector.
# It takes the latent of the baseline scan and returns a volume in the MNI152 space at 1.5 mm.
# The baseline latent and its age condition the ControlNet, the covariates condition the UNet.
# DDIM adds no noise along the way, so the starting noise alone decides the outcome.
# average_over_n samples are drawn in a single batch, so memory grows linearly with it.
# Averaging them in the latent space suppresses the noise of an individual trajectory.

@torch.no_grad()
def sample_using_controlnet_and_z(
    autoencoder: nn.Module,
    diffusion: nn.Module,
    controlnet: nn.Module,
    starting_z: torch.Tensor,
    starting_a: float,
    context: torch.Tensor,
    device: torch.device,
    scale_factor: float = 1.0,
    average_over_n: int = 1,
    num_training_steps: int = 1000,
    num_inference_steps: int = 50,
    schedule: str = 'scaled_linear_beta',
    beta_start: float = 0.0015,
    beta_end: float = 0.0205,
    verbose: bool = True
) -> torch.Tensor:

    # Builds the DDIM scheduler over the same noise schedule the model was trained on.
    # clip_sample stays off because the latents are scaled, not bounded to [-1, 1] like an image.

    scheduler = DDIMScheduler(
        num_train_timesteps=num_training_steps,
        schedule=schedule,
        beta_start=beta_start,
        beta_end=beta_end,
        clip_sample=False
    )
    scheduler.set_timesteps(num_inference_steps=num_inference_steps)

    # Builds the control signal: the baseline latent plus one constant channel with its age.
    # It is assembled exactly as it was during the ControlNet training.

    starting_z = starting_z.unsqueeze(0).to(device)
    age_channel = torch.full((1, 1, *starting_z.shape[-3:]), float(starting_a), device=device)
    controlnet_cond = torch.cat([starting_z, age_channel], dim=1)

    # Moves the context to the device and gives it the batch dimension.
    # A flat vector is reshaped first, so both a packed and an already shaped context are accepted.

    context = context.to(device)
    if context.dim() == 1: context = context.view(const.CONTEXT_TOKENS, const.CROSS_ATTENTION_DIM)
    context = context.unsqueeze(0)

    # Repeats the conditioning once per sample, so the whole average runs as a single batch.
    # The starting noise differs across that batch, the conditioning does not.

    if average_over_n > 1:
        context = context.repeat(average_over_n, 1, 1)
        controlnet_cond = controlnet_cond.repeat(average_over_n, 1, 1, 1, 1)

    # Draws the starting noise, one independent sample per average_over_n.
    # Runs the reverse process: the ControlNet produces the residuals, the UNet predicts the noise.
    # The scheduler then takes the latent one step back towards the data distribution.

    z = torch.randn(average_over_n, *starting_z.shape[1:], device=device)
    progress_bar = tqdm(scheduler.timesteps, desc='Sampling', unit='step') if verbose else scheduler.timesteps
    use_amp = torch.device(device).type == 'cuda'

    for t in progress_bar:
        with autocast(torch.device(device).type, enabled=use_amp):
            timesteps = torch.full((average_over_n,), t, device=device, dtype=torch.long)
            down_h, mid_h = controlnet(x=z.float(), timesteps=timesteps, context=context.float(), controlnet_cond=controlnet_cond.float())
            noise_pred = diffusion(x=z.float(), timesteps=timesteps, context=context.float(), down_block_additional_residuals=down_h, mid_block_additional_residual=mid_h)
            z, _ = scheduler.step(noise_pred, t, z)

    # Averages the samples, undoes the scaling and removes the padding.
    # Only the averaged latent crosses to the autoencoder, not all average_over_n of them.
    # Decoding a full volume is the heaviest step of the pipeline, hence the single decode.
    # The result is restored to the dimensions of the MNI152 space at 1.5 mm.

    z = z.mean(dim=0) / scale_factor
    z = utils.unpad_latent(z).to(next(autoencoder.parameters()).device)
    x = autoencoder.decode_stage_2_outputs(z.unsqueeze(0))
    return utils.to_mni_1p5mm(x.squeeze(0)).squeeze(0)