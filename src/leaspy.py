import io
import json
import contextlib
import numpy as np
import pandas as pd
import nibabel as nib

from typing import Iterator, List
from leaspy import Leaspy, AlgorithmSettings, Data

from src import const

# Some Leaspy routines write directly to stdout instead of using logging.
# Raising the logger level is therefore not enough to keep the console readable.

@contextlib.contextmanager
def suppress_output() -> Iterator[None]:
    with contextlib.redirect_stdout(io.StringIO()):
        yield

# This class wraps the Leaspy disease course map that forecasts a structural trajectory.
# It measures regional volumes from the historical segmentations and personalizes the model.
# The trajectory is then projected to a target age.
# The projection comes back in cubic millimeters for the predictors, and normalized for the context.

class LeaspyProcessor:

    REGIONS: List[str] = const.LEASPY_REGIONS

    # Loads the disease course map of one diagnostic group, together with its code map.
    # The code map translates the SynthSeg labels into the regions the model was fitted on.

    def __init__(self, model_path: str, codemap_path: str):
        with suppress_output():
            self.model = Leaspy.load(model_path)
        with open(codemap_path, 'r') as f:
            self.codemap = {int(code): region for code, region in json.load(f).items()}

    # Switches a normalized score between the measurement direction and the atrophy direction.
    # The mapping is its own inverse, keeping the convention centralized in one place.

    @staticmethod
    def _orient(value: float, region: str) -> float:
        return value if region == 'lateral_ventricle' else 1.0 - value

    def _to_cubic_millimeters(self, value: float, region: str) -> float:
        low, high = const.LEASPY_VOLUME_MINMAX[region]
        return float(self._orient(value, region) * (high - low) + low)

    def _to_diffusion_feature(self, value: float, index: int) -> float:
        restored = self._orient(value, self.REGIONS[index])
        slope, intercept = const.LEASPY_MEDIAN_CORRECTIONS[index]
        return float(np.clip((restored - intercept) / slope, *const.DIFFUSION_FEATURE_BOUNDS))

    # Measures the volume of each region of interest from a SynthSeg segmentation in a single pass.
    # Parcellated cortical labels are summed into one cortex volume, and left/right structures are merged.

    def extract_volumes(self, segm_path: str) -> dict:
        img = nib.load(segm_path)
        voxel_volume = float(np.prod(img.header.get_zooms()))
        volumes = {r: 0.0 for r in self.REGIONS}
        counts = np.bincount(np.asarray(img.dataobj).round().astype(np.int32).ravel(), minlength=max(self.codemap) + 1)
        for code, label in self.codemap.items():
            region = self.canonical_region(label)
            if region in volumes and code < len(counts): volumes[region] += float(counts[code]) * voxel_volume
        return volumes

    # Collapses a SynthSeg label onto the canonical region the disease course map was fitted on.
    # Every parcellated cortical label becomes cerebral_cortex, and hemispheres are merged.

    @staticmethod
    def canonical_region(label: str) -> str:
        return 'cerebral_cortex' if label.startswith('ctx-') else label.replace('left_', '').replace('right_', '')

    # Maps each volume to [0, 1], oriented so that a larger value means a more advanced disease stage.
    # Ventricles expand with atrophy while every other region shrinks and is therefore inverted.

    def normalize_volumes(self, volumes: dict) -> dict:
        minmax = const.LEASPY_VOLUME_MINMAX
        return {r: self._orient((v - minmax[r][0]) / (minmax[r][1] - minmax[r][0]), r) for r, v in volumes.items()}

    # Turns the longitudinal history of one subject into the Data object Leaspy personalizes on.
    # The frame is indexed by subject ID and age, with one row per visit segmentation.

    def build_history(self, rows: pd.DataFrame, subject_id: str) -> Data:
        records = [{'ID': subject_id, 'TIME': float(r['age'])} | self.normalize_volumes(self.extract_volumes(r['segm_path'])) for _, r in rows.iterrows()]
        df = pd.DataFrame(records).set_index(['ID', 'TIME']).sort_index()
        return Data.from_dataframe(df[self.REGIONS])

    # Fits the individual parameters of the subject against the group trajectory.
    # The optimizer prints its progress to stdout, which suppress_output hides.

    def personalize(self, data: Data, algorithm: str = 'scipy_minimize'):
        with suppress_output():
            return self.model.personalize(data, AlgorithmSettings(algorithm))

    # Returns the progression speed and onset parameters of the subject.
    # xi is the log progression speed, tau the estimated age of onset, and alpha the speed itself.

    def get_individual_parameters(self, individual_params, subject_id: str) -> dict:
        df = individual_params.to_dataframe()
        xi = float(df.loc[subject_id, 'xi'])
        return {'xi': xi, 'tau': float(df.loc[subject_id, 'tau']), 'alpha': float(np.exp(xi))}

    # Projects the personalized trajectory onto the requested ages, returning one row per age.
    # Stdout is suppressed, as in personalize.

    def infer_trajectory(self, individual_params, timepoints: np.ndarray, subject_id: str) -> np.ndarray:
        with suppress_output():
            return self.model.estimate({subject_id: timepoints}, individual_params)[subject_id]

    # Restores forecast scores to cubic millimeters, inverting normalize_volumes.
    # These raw volumes feed the auxiliary predictors, which were fitted on unnormalized measurements.

    def get_clinical_volumes(self, raw_estimates: np.ndarray) -> List[dict]:
        return [{r: self._to_cubic_millimeters(row[i], r) for i, r in enumerate(self.REGIONS)} for row in raw_estimates]

    # Rescales forecast scores onto the median trajectory of the training set.
    # That is the space the diffusion model was conditioned on.

    def get_diffusion_features(self, raw_estimates: np.ndarray) -> np.ndarray:
        return np.array([[self._to_diffusion_feature(v, j) for j, v in enumerate(row)] for row in raw_estimates])