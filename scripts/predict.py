import os
import torch
import logging
import argparse
import numpy as np
import pandas as pd
import nibabel as nib

from monai import transforms

from src import const, utils, networks
from src.leaspy import LeaspyProcessor
from src.lora import load_lora_diffusion
from src.model import load_controlnet_state
from src.predictors import ClinicalPredictor
from src.sampling import sample_using_controlnet_and_z
from src.inference import normalize_new_covariates, build_context, load_volume_tensor

# Suppresses the verbose internal logs from the Leaspy library.
# They would otherwise bury the output of the personalization and inference phases.

logging.getLogger('leaspy').setLevel(logging.ERROR)

# This script executes the standalone inference pipeline of MC-LDM.
# It predicts the future MRI of a single patient at a target age, from their clinical history.
# The predicted scan is saved as a NIfTI file (3D volume).
# Parts of this code are derived from the original BrLP repository (https://github.com/LemuelPuglisi/BrLP).
# Author: Antonio Scardace

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_csv',     type=str,   required=True,  help='Path to the CSV file containing the history MRIs for the single subject.')
    parser.add_argument('--output_path',     type=str,   required=True,  help='Path of the NIfTI file the generated volume will be written to.')
    parser.add_argument('--ae_ckpt',         type=str,   required=True,  help='Path to the pre-trained Autoencoder checkpoint.')
    parser.add_argument('--diff_ckpt',       type=str,   required=True,  help='Path to the base pre-trained Latent Diffusion Model checkpoint.')
    parser.add_argument('--lora_ckpt',       type=str,   required=True,  help='Path to the fine-tuned LoRA checkpoint for the diffusion model.')
    parser.add_argument('--cnet_ckpt',       type=str,   required=True,  help='Path to the pre-trained ControlNet checkpoint.')
    parser.add_argument('--svr_amygdala',    type=str,   required=True,  help='Path to the SVR model artifact for amygdala uptake prediction.')
    parser.add_argument('--svr_hippocampus', type=str,   required=True,  help='Path to the SVR model artifact for hippocampus uptake prediction.')
    parser.add_argument('--mlp_cdr',         type=str,   required=True,  help='Path to the classifier artifact for CDR global score prediction.')
    parser.add_argument('--dcm_cn',          type=str,   required=True,  help='Path to the Leaspy disease course map (DCM) for Cognitively Normal subjects.')
    parser.add_argument('--dcm_mci',         type=str,   required=True,  help='Path to the Leaspy disease course map (DCM) for MCI subjects.')
    parser.add_argument('--dcm_ad',          type=str,   required=True,  help="Path to the Leaspy disease course map (DCM) for Alzheimer's Disease subjects.")
    parser.add_argument('--atlas_map',       type=str,   required=True,  help='Path to the JSON code map translating SynthSeg labels into structural regions.')
    parser.add_argument('--target_age',      type=float, required=True,  help='Target age for the generated MRI.')
    parser.add_argument('--m',               type=int,   default=8,      help='Number of samples to average over during the inference process.')
    parser.add_argument('--seed',            type=int,   default=0,      help='Seed of the starting noise of the reverse diffusion process.')
    args = parser.parse_args()

    output_path = os.path.abspath(args.output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Loads the pre-trained autoencoder, the ControlNet, and the LDM with its adapted LoRA weights.
    # The latents are therefore scaled exactly as they were during training.
    # It also initializes the regressors and the classifier that estimate the missing features.

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    autoencoder = networks.init_autoencoder(args.ae_ckpt).to(DEVICE).eval()
    lora_ckpt = torch.load(args.lora_ckpt, map_location=DEVICE, weights_only=True)
    diffusion = load_lora_diffusion(args.diff_ckpt, lora_ckpt, DEVICE)
    controlnet = networks.init_controlnet(const.CROSS_ATTENTION_DIM).to(DEVICE)
    controlnet = load_controlnet_state(args.cnet_ckpt, controlnet, DEVICE)
    controlnet.eval()

    predictor = ClinicalPredictor(
        path_amygdala=args.svr_amygdala,
        path_hippocampus=args.svr_hippocampus,
        path_cdr=args.mlp_cdr
    )

    # Maps each baseline diagnosis to its disease course map (DCM), following the dataset encoding.
    # That is 0.0 for Cognitively Normal, 0.5 for MCI and 1.0 for Alzheimer's Disease.

    dcm_paths = {
        0.0: args.dcm_cn,
        0.5: args.dcm_mci,
        1.0: args.dcm_ad
    }

    # Reads the patient's longitudinal history from the provided CSV file.
    # It sorts the records chronologically to isolate the baseline visit.
    # The initial demographic and clinical variables are read from there.
    # TIV and the APOE4 dose are constant, so they come from the baseline visit.

    history_rows = pd.read_csv(args.subject_csv).sort_values('months_to_screening')
    baseline_row = history_rows.iloc[0]

    subject_id = str(baseline_row['subject_id'])
    base_diagnosis = float(baseline_row['diagnosis'])
    baseline_apoe4 = float(baseline_row['apoe4_dose'])
    baseline_tiv = float(baseline_row['total_intracranial_volume'])

    # Loads the specific DCM based on the patient's baseline diagnosis.
    # Excluding target diagnosis ensures realistic clinical forecasting (unknown at inference).
    # Including it enables counterfactual generation of how the same brain evolves under hypothetical diagnoses.
    # The volumes are normalized and formatted for Leaspy.
    # Runs the personalization algorithm to compute the patient-specific parameters (xi and tau).
    # Projects the structural trajectory to the target age.
    # This yields both the predicted clinical volumes and the diffusion features.

    processor = LeaspyProcessor(dcm_paths[base_diagnosis], args.atlas_map)

    leaspy_data = processor.build_history(history_rows, subject_id)
    individual_params = processor.personalize(leaspy_data)
    leaspy_params = processor.get_individual_parameters(individual_params, subject_id)
    xi, tau = leaspy_params['xi'], leaspy_params['tau']

    raw_estimates = processor.infer_trajectory(individual_params, np.array([args.target_age]), subject_id)
    diffusion_features = processor.get_diffusion_features(raw_estimates)[0]
    pred_vols = processor.get_clinical_volumes(raw_estimates)[0]

    # Aggregates the predicted volumes and the baseline demographics into one patient profile.
    # The auxiliary models then infer the tau-PET SUVRs and the cognitive score from that profile.
    # The inferred values are normalized and joined to the structural features.
    # Together they form the conditioning context vector.

    patient_data = {
        'age': args.target_age,
        'sex': float(baseline_row['sex']),
        'diagnosis': base_diagnosis,
        'apoe4_dose': baseline_apoe4,
        'hippocampus_volume': pred_vols['hippocampus'],
        'amygdala_volume': pred_vols['amygdala'],
        'cerebral_cortex_volume': pred_vols['cerebral_cortex'],
        'lateral_ventricle_volume': pred_vols['lateral_ventricle'],
        'cerebral_white_matter_volume': pred_vols['cerebral_white_matter'],
        'total_intracranial_volume': baseline_tiv,
        'leaspy_xi': xi,
        'leaspy_relative_stage': args.target_age - tau
    }

    raw_new_biomarkers = {
        'total_intracranial_volume': baseline_tiv,
        'hippocampus_mean_uptake': predictor.predict_hippocampus_uptake(patient_data),
        'amygdala_mean_uptake': predictor.predict_amygdala_uptake(patient_data),
        'cdr_global': predictor.predict_cdr_global(patient_data),
        'apoe4_dose': baseline_apoe4
    }

    context = build_context(
        target_age=args.target_age,
        sex=float(baseline_row['sex']),
        base_diagnosis=base_diagnosis,
        diffusion_features=diffusion_features.tolist(),
        new_values=normalize_new_covariates(raw_new_biomarkers),
        device=DEVICE
    )

    # Encodes the baseline MRI into the latent space to preserve the initial anatomical structure.
    # The LDM then synthesizes the future latent, conditioned on the predicted context.
    # It is finally decoded, post-processed and saved to disk as a NIfTI volume.

    input_image = load_volume_tensor({'image_path': baseline_row['image_path']})['image']
    input_image = input_image.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        input_latent = autoencoder.encode(input_image)[0]
        input_latent = transforms.DivisiblePad(k=4, mode='constant')(input_latent.squeeze(0))

    torch.manual_seed(args.seed)

    scale_factor = lora_ckpt['scale_factor']
    mri = sample_using_controlnet_and_z(
        autoencoder=autoencoder,
        diffusion=diffusion,
        controlnet=controlnet,
        starting_z=input_latent.float() * scale_factor,
        starting_a=float(baseline_row['age']) / const.AGE_DELTA,
        context=context,
        device=DEVICE,
        scale_factor=scale_factor,
        average_over_n=args.m
    )

    mri = nib.Nifti1Image(mri.detach().cpu().numpy(), affine=const.MNI152_1P5MM_AFFINE)
    mri = utils.percnorm_nifti(mri, 5, 99.5)
    mri = utils.apply_mask(mri, nib.load(baseline_row['segm_path']))

    tmp_path = output_path + '.tmp.nii.gz'
    mri.to_filename(tmp_path)
    os.replace(tmp_path, output_path)
    print('Predicted MRI at age', args.target_age, 'saved to', output_path)