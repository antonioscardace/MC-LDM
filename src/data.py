import os
import torch
import pandas as pd

from monai import transforms
from monai.data.image_reader import NumpyReader
from monai.data import Dataset, PersistentDataset
from monai.transforms.transform import Transform
from typing import List, Optional, Union

from src import const

# In the paired CSV of the ControlNet every column carries a 'starting_' or a 'followup_' prefix.
# The few attributes that do not change between the two visits are stored once, without a prefix.

UNPREFIXED_COLUMNS = ('subject_id', 'sex', 'split')

def resolve_column(name: str, prefix: str) -> str:
    return name if name in UNPREFIXED_COLUMNS else prefix + name

# Packs the ordered covariates into the tensor the cross-attention blocks expect.
# The unused slots are filled with the sentinel.
# The result is reshaped into CONTEXT_TOKENS tokens of CROSS_ATTENTION_DIM features each.
# Both the training and the inference pipeline go through here, so neither can drift from the other.

def pack_context(values: List[float], device: Optional[torch.device] = None) -> torch.Tensor:

    if len(values) > const.CONTEXT_LEN: raise ValueError('Too many conditioning variables.')
    padded = list(values) + [const.SENTINEL] * (const.CONTEXT_LEN - len(values))
    context = torch.tensor(padded, dtype=torch.float32, device=device)
    if not torch.isfinite(context).all(): raise ValueError('Non-finite conditioning value.')
    return context.view(const.CONTEXT_TOKENS, const.CROSS_ATTENTION_DIM)

# Reads the covariates of one record, in the order declared by the model contract.
# The resulting context tensor is stored into the record itself.

def concat_covariates(sample: dict, prefix: str = '') -> dict:

    names = const.CONDITIONING_VARIABLES + const.NEW_BIOMARKER_VARS
    values = [float(sample[resolve_column(name, prefix)]) for name in names]
    sample['context'] = pack_context(values)
    return sample

# Builds the transform pipeline of a training stage.
# It takes one path column per latent to load and the prefix of the covariate columns.
# Every step is deterministic, so the transformed records can be safely cached on disk.

def latent_transforms(path_columns: List[str], prefix: str = '') -> Transform:

    keys = [column.removesuffix('_path') for column in path_columns]
    return transforms.Compose([
        transforms.CopyItemsD(keys=path_columns, names=keys),
        transforms.LoadImageD(keys=keys, reader=NumpyReader(npz_keys=['data'])),
        transforms.EnsureChannelFirstD(keys=keys, channel_dim=0),
        transforms.DivisiblePadD(keys=keys, k=4, mode='constant'),
        transforms.Lambda(lambda sample: concat_covariates(sample, prefix=prefix))
    ])

# Wraps the records in the MONAI dataset the DataLoader iterates over.
# With a cache directory the transformed latents are written to disk and reused across epochs.
# Without one every epoch loads and pads each latent again.
# The cache is keyed on the record alone, not on the transforms that produced it.
# A change to the transform chain therefore needs the cache directory emptied by hand.
# The directory has to exist already, so a mistyped path is caught here.

def get_dataset_from_pd(df: pd.DataFrame, transforms_fn: Transform, cache_dir: Optional[str]) -> Union[Dataset, PersistentDataset]:

    assert cache_dir is None or os.path.exists(cache_dir), 'Invalid cache directory path'
    data = df.to_dict(orient='records')
    return Dataset(data=data, transform=transforms_fn) if cache_dir is None \
        else PersistentDataset(data=data, transform=transforms_fn, cache_dir=cache_dir)