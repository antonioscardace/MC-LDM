import torch
import wandb
import numpy as np
import nibabel as nib

from monai import transforms
from monai.data.meta_tensor import MetaTensor
from nibabel.processing import resample_from_to

from src import const

# Logs the epoch loss of a single phase.
# The training and the validation phases log through two separate calls.
# Both share the same 'epoch' step metric.

def log_metrics(mode: str, epoch: int, loss: float) -> None:
    wandb.log({'epoch': epoch, f'{mode}/loss': loss})

# The latent produced by the autoencoder is not divisible by 4, which the UNet requires.
# It is zero-padded before entering the diffusion model.
# This removes that padding by replaying the transform on a zero tensor and inverting it.

def unpad_latent(z: torch.Tensor, unpadded_shape: tuple = const.LATENT_SHAPE_AE) -> torch.Tensor:
    padder = transforms.DivisiblePad(k=4)
    z = padder(MetaTensor(torch.zeros(unpadded_shape, device=z.device, dtype=z.dtype))) + z
    return padder.inverse(z)

# The volume is cropped to a shape divisible by 8 before being encoded.
# This restores the dimensions of the MNI152 space at 1.5 mm.
# The saved NIfTI then matches the reference affine.

def to_mni_1p5mm(x: torch.Tensor, spatial_size: tuple = const.INPUT_SHAPE_1P5MM) -> torch.Tensor:
    resizer = transforms.ResizeWithPadOrCrop(spatial_size=spatial_size, mode='minimum')
    return resizer(x)

# Clips the intensities outside the given percentiles, in the spirit of Tukey's fences.
# This removes the few extreme voxels the decoder occasionally produces.
# Returns a new image rather than editing the one received.

def percnorm_nifti(mri: nib.Nifti1Image, lperc: float = 1.0, uperc: float = 99.0) -> nib.Nifti1Image:
    arr = mri.get_fdata()
    lowerbound, upperbound = np.percentile(arr, [lperc, uperc])
    return nib.Nifti1Image(np.clip(arr, lowerbound, upperbound), mri.affine, mri.header)

# Performs brain extraction by zeroing every voxel the segmentation labels as background.
# The segmentation is resampled onto the grid of the generated volume.
# Nearest-neighbour interpolation keeps the discrete labels intact.

def apply_mask(mri: nib.Nifti1Image, segm: nib.Nifti1Image) -> nib.Nifti1Image:
    segm = resample_from_to(segm, mri, order=0)
    mri_arr = mri.get_fdata().copy()
    mri_arr[segm.get_fdata() <= 0] = 0
    return nib.Nifti1Image(mri_arr, mri.affine, mri.header)