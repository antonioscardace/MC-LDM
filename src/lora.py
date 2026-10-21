import torch

from peft import (
    LoraConfig,
    get_peft_model,
    set_peft_model_state_dict
)

from src import const, networks

# Builds the adapter configuration from the three hyperparameters the first stage exposes.
# The remaining options are fixed: plain LoRA, frozen biases, and B initialized at zero.
# The adapted model therefore starts out identical to the base one.

LORA_TARGET_MODULES = ['to_k', 'to_v', 'to_q', 'to_out.0']

def build_lora_config(rank: int, alpha: int, dropout: float, target_modules: list = LORA_TARGET_MODULES) -> LoraConfig:
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=target_modules,
        lora_dropout=dropout,
        bias='none',
        init_lora_weights='gaussian'
    )

# Returns the diffusion model with the adapters already merged into the base weights.
# That is how the second training stage and the inference pipeline consume it.
# The merged model has no adapter overhead and behaves like a plain UNet.

def _config_from_checkpoint(lora_ckpt: dict) -> LoraConfig:
    if 'lora_config' not in lora_ckpt: raise ValueError("Missing 'lora_config' in checkpoint (older training script).")
    saved_config = lora_ckpt['lora_config']
    print('LoRA configuration read from the checkpoint:', saved_config)
    return build_lora_config(
        rank=saved_config['r'],
        alpha=saved_config['lora_alpha'],
        dropout=saved_config['lora_dropout'],
        target_modules=saved_config['target_modules']
    )

def _attach_lora(diffusion: torch.nn.Module, lora_ckpt: dict) -> torch.nn.Module:
    diffusion = get_peft_model(diffusion, _config_from_checkpoint(lora_ckpt))
    set_peft_model_state_dict(diffusion, lora_ckpt['lora_state_dict'])
    zeroed = [name for name, param in diffusion.named_parameters() if 'lora_B' in name and not param.any()]
    if zeroed: raise ValueError('LoRA B matrices are still zero after loading: the checkpoint was not applied.')
    return diffusion

def load_lora_diffusion(diff_ckpt: str, lora_ckpt: dict, device: torch.device) -> torch.nn.Module:
    diffusion = networks.init_latent_diffusion(const.CROSS_ATTENTION_DIM, diff_ckpt).to(device)
    diffusion = _attach_lora(diffusion, lora_ckpt)
    diffusion = diffusion.merge_and_unload()
    diffusion.eval()
    diffusion.requires_grad_(False)
    return diffusion