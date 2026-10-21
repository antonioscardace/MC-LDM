import torch
import torch.nn as nn

from typing import Optional
from generative.networks.nets import AutoencoderKL, DiffusionModelUNet, ControlNet

from src import const

# Hyperparameters shared by the UNet and the ControlNet.
# The two have to describe the same block topology.
# Otherwise the residuals produced by the ControlNet cannot be injected into the UNet.
# Declaring them once rules out a change applied to one constructor and forgotten in the other.

BACKBONE_KWARGS = dict(
    spatial_dims=3,
    in_channels=3,
    num_res_blocks=2,
    num_channels=(256, 512, 768),
    attention_levels=(False, True, True),
    norm_num_groups=32,
    norm_eps=1e-6,
    resblock_updown=True,
    num_head_channels=(0, 512, 768),
    transformer_num_layers=1,
    with_conditioning=True,
    num_class_embeds=None,
    upcast_attention=True,
    use_flash_attention=False
)

# Loads a checkpoint into a network, keeping only the entries whose name and shape match.
# This tolerance is required when a ControlNet is initialized from the weights of the UNet.
# The two share most of their blocks, but not all of them.

def load_if(checkpoints_path: Optional[str], network: nn.Module) -> nn.Module:
    if checkpoints_path is None:
        return network

    device = next(network.parameters()).device
    ckpt = torch.load(checkpoints_path, map_location=device, weights_only=True)
    model_state_dict = network.state_dict()
    filtered_state_dict = { k: v for k, v in ckpt.items() if k in model_state_dict and v.shape == model_state_dict[k].shape }
    network.load_state_dict(filtered_state_dict, strict=False)
    return network

# The autoencoder has its own topology and shares nothing with BACKBONE_KWARGS.
# It is never trained here: it only encodes the baseline scan and decodes the generated latent.

def init_autoencoder(checkpoints_path: Optional[str] = None) -> nn.Module:
    return load_if(checkpoints_path, AutoencoderKL(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        latent_channels=3,
        num_channels=(64, 128, 128, 128),
        num_res_blocks=2,
        norm_num_groups=32,
        norm_eps=1e-06,
        attention_levels=(False, False, False, False),
        with_decoder_nonlocal_attn=False,
        with_encoder_nonlocal_attn=False)
    )

# The UNet adds its output channels to the shared topology.
# dim is the width of the cross-attention context, and has to match the packed context vector.

def init_latent_diffusion(dim: int = const.CROSS_ATTENTION_DIM, checkpoints_path: Optional[str] = None) -> nn.Module:
    return load_if(checkpoints_path, DiffusionModelUNet(
        out_channels=3,
        cross_attention_dim=dim,
        **BACKBONE_KWARGS)
    )

# The ControlNet adds the embedding that turns the control signal into its first feature map.
# It takes four channels: the three of the baseline latent, plus one constant channel with its age.

def init_controlnet(dim: int = const.CROSS_ATTENTION_DIM, checkpoints_path: Optional[str] = None) -> nn.Module:
    return load_if(checkpoints_path, ControlNet(
        cross_attention_dim=dim,
        conditioning_embedding_in_channels=4,
        conditioning_embedding_num_channels=(256,),
        **BACKBONE_KWARGS)
    )