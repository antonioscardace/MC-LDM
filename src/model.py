import os
import torch

from peft import get_peft_model_state_dict

from src import const

# Stores the adapters alone, not the whole UNet.
# The base weights are the public BrLP ones and are reloaded from their own checkpoint.
# The scale factor is saved alongside them.
# The latents of every later stage have to be scaled exactly as they were here.

def save_lora_checkpoint(
    diffusion: torch.nn.Module,
    rank: int,
    alpha: int,
    dropout: float,
    target_modules: list,
    scale_factor: float,
    output_dir: str,
    filename: str = 'best_unet_lora.pth'
) -> str:
    
    checkpoint = {
        'lora_state_dict': get_peft_model_state_dict(diffusion),
        'lora_config': { 'r': rank, 'lora_alpha': alpha, 'target_modules': list(target_modules), 'lora_dropout': dropout },
        'scale_factor': scale_factor,
        'conditioning_variables': list(const.CONDITIONING_VARIABLES),
        'new_biomarker_vars': list(const.NEW_BIOMARKER_VARS),
        'sentinel': const.SENTINEL
    }

    filepath = os.path.join(output_dir, filename)
    torch.save(checkpoint, filepath)
    return filepath

# The ControlNet is saved as a plain state dict.
# It can therefore be reloaded without depending on PEFT.
# The scale factor is carried over from the LoRA checkpoint and repeated here.
# This file alone is therefore enough to run the inference pipeline.

def save_controlnet_checkpoint(controlnet: torch.nn.Module, scale_factor: float, output_dir: str, filename: str = 'best_controlnet.pth') -> str:
    checkpoint = { 'state_dict': controlnet.state_dict(), 'scale_factor': scale_factor }
    filepath = os.path.join(output_dir, filename)
    torch.save(checkpoint, filepath)
    return filepath

# Accepts both the checkpoint written above and a bare state dict.
# A ControlNet produced by an older version of the training script can still be loaded.

def load_controlnet_state(checkpoint_path: str, controlnet: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = checkpoint.get('state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    controlnet.load_state_dict(state_dict)
    return controlnet