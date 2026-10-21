import numpy as np

# Geometry of the volumes and of the latent space.
# The autoencoder produces a latent whose dimensions are not divisible by 4, as the UNet requires.
# It is therefore zero-padded on the way in and unpadded on the way out.

RESOLUTION = 1.5
INPUT_SHAPE_1P5MM = (122, 146, 122)
INPUT_SHAPE_AE = (120, 144, 120)
LATENT_SHAPE_AE = (3, 15, 18, 15)

MNI152_1P5MM_AFFINE = np.array([
    [-1.5, 0.0, 0.0,   90.0],
    [ 0.0, 1.5, 0.0, -126.0],
    [ 0.0, 0.0, 1.5,  -72.0],
    [ 0.0, 0.0, 0.0,    1.0]
])

# Dimensionality of the cross-attention context expected by the UNet and by the ControlNet.
# The context vector is reshaped to (CONTEXT_TOKENS, CROSS_ATTENTION_DIM) before being injected.

CROSS_ATTENTION_DIM = 8
CONTEXT_TOKENS = 2
CONTEXT_LEN = CONTEXT_TOKENS * CROSS_ATTENTION_DIM

# Value assigned to the unused slots of the context vector.
# It falls outside the [0, 1] range of the normalized covariates.
# The model can therefore tell an empty slot apart from a legitimate measurement.

SENTINEL = -1.0

# Structural covariates inherited from BrLP, always available at inference time.
# They are either demographic or regional volumes.

CONDITIONING_REGIONS = [
    'cerebral_cortex_volume',
    'hippocampus_volume',
    'amygdala_volume',
    'cerebral_white_matter_volume',
    'lateral_ventricle_volume'
]

CONDITIONING_VARIABLES = ['age', 'sex', 'diagnosis'] + CONDITIONING_REGIONS

# Multimodal covariates introduced by MC-LDM.
# The order of this list is part of the model contract and must match NEW_COVARIATES_MINMAX.
# A permutation would normalize each value with the wrong range and leave no trace.

NEW_BIOMARKER_VARS = [
    'total_intracranial_volume',
    'hippocampus_mean_uptake',
    'amygdala_mean_uptake',
    'cdr_global',
    'apoe4_dose'
]

# Dataset-wide min-max ranges of the multimodal covariates, computed once on the training split.
# The training CSV is already normalized, whereas the imputed values are raw.
# These ranges bring the latter into the space the model was trained on.

NEW_COVARIATES_MINMAX = {
    'total_intracranial_volume': (1366056.6, 2112293.2),
    'hippocampus_mean_uptake': (0.3676, 2.7865),
    'amygdala_mean_uptake': (0.3040, 2.9885),
    'cdr_global': (0.0, 3.0),
    'apoe4_dose': (0.0, 2.0)
}

# Ranges of the demographic covariates, kept separate from the ones above.
# They are fixed by definition rather than estimated from the dataset.

AGE_MIN, AGE_MAX, AGE_DELTA = 0.0, 100.0, 100.0
SEX_MIN, SEX_MAX, SEX_DELTA = 0.0, 1.0, 1.0
DIA_MIN, DIA_MAX, DIA_DELTA = 0.0, 1.0, 1.0

# Structural regions forecast by the disease course map, in the order the Leaspy model returns them.
# The names match the keys of the SynthSeg code map after the left/right merge.

LEASPY_REGIONS = [
    'cerebral_cortex',
    'hippocampus',
    'amygdala',
    'cerebral_white_matter',
    'lateral_ventricle'
]

# Min-max ranges of the regional volumes fed to Leaspy.
# The same ranges restore the forecast values to cubic millimeters.

LEASPY_VOLUME_MINMAX = {
    'cerebral_cortex': (370876.0, 744801.0),
    'hippocampus': (5006.0, 13955.0),
    'amygdala': (1462.0, 5828.0),
    'cerebral_white_matter': (323328.0, 696723.0),
    'lateral_ventricle': (10404.0, 191374.0)
}

# Linear corrections (slope, intercept) in the order of LEASPY_REGIONS.
# They realign the Leaspy output of each region to the median trajectory of the training set.

LEASPY_MEDIAN_CORRECTIONS = [
    (0.5114, 0.1825),
    (0.6227, 0.1667),
    (1.0000, 0.0000),
    (0.6461, 0.2016),
    (0.4650, 0.0817)
]

# Bounds applied to the trajectory after the median correction.
# That correction divides by a slope below 1, which expands [0, 1] up to about [-0.36, 1.98].
# The diffusion model was conditioned on covariates normalized to [0, 1].
# The clip keeps the forecast feature within a 20% margin of the range it saw in training.

DIFFUSION_FEATURE_BOUNDS = (-0.2, 1.2)