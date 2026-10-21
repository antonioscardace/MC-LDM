import torch

from typing import List
from monai import transforms

from src import const
from src.data import pack_context

# Loads the baseline MRI through the same steps used to build the training latents.
# Any mismatch in resampling, cropping or intensity scaling shifts what the autoencoder sees.

load_volume_tensor = transforms.Compose([
    transforms.CopyItemsD(keys=['image_path'], names=['image']),
    transforms.LoadImageD(image_only=True, keys=['image']),
    transforms.EnsureChannelFirstD(keys=['image']),
    transforms.SpacingD(pixdim=const.RESOLUTION, keys=['image']),
    transforms.ResizeWithPadOrCropD(spatial_size=const.INPUT_SHAPE_AE, mode='minimum', keys=['image']),
    transforms.ScaleIntensityD(minv=0, maxv=1, keys=['image'])
])

# Rescales the multimodal covariates in the order declared by NEW_BIOMARKER_VARS.
# Iterating over that list, rather than over the dictionary, is what preserves the training order.
# A permutation would normalize each value with the wrong range and leave no trace in the output.

def normalize_new_covariates(raw_values: dict) -> List[float]:
    minmax = const.NEW_COVARIATES_MINMAX
    return [(float(raw_values[n]) - minmax[n][0]) / (minmax[n][1] - minmax[n][0]) for n in const.NEW_BIOMARKER_VARS]

# Assembles the context vector of the target visit.
# It holds the demographics, the forecast structural trajectory and the imputed biomarkers.
# The packing is shared with the training pipeline, so only the source of the values differs.

def build_context(
    target_age: float,
    sex: float,
    base_diagnosis: float,
    diffusion_features: List[float],
    new_values: List[float],
    device: torch.device
) -> torch.Tensor:
    
    base_values = [
        (target_age - const.AGE_MIN) / const.AGE_DELTA,
        (sex - const.SEX_MIN) / const.SEX_DELTA,
        (base_diagnosis - const.DIA_MIN) / const.DIA_DELTA
    ] + [float(v) for v in diffusion_features]
    
    if len(base_values) != len(const.CONDITIONING_VARIABLES): raise ValueError('Invalid structural covariates count.')
    if len(new_values) != len(const.NEW_BIOMARKER_VARS): raise ValueError('Invalid multimodal covariates count.')
    return pack_context(base_values + list(new_values), device=device)