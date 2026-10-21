<img src="docs/images/readme.png" alt="MC-LDM"/>

<p align="center">
    <strong>Multimodal-Conditioned Latent Diffusion Models for Spatiotemporal Brain MRI Forecasting</strong><br/>
    <a href="https://scholar.google.com/citations?user=VNQ6auUAAAAJ">Antonio Scardace</a>,
    <a href="https://scholar.google.com/citations?user=b9J6OG8AAAAJ">Silvia Ingala</a>,
    <a href="https://scholar.google.com/citations?user=OplbtHgAAAAJ">Sebastiano Battiato</a>, and
    <a href="https://scholar.google.com/citations?user=qh2Rr-cAAAAJ">Daniele Ravì</a>
</p>

<div align="center">
    <a href="https://img.shields.io/badge/Python-3.9+-blue?style=for-the-badge" alt="Python"><img src="https://img.shields.io/badge/Python-3.9+-blue?style=for-the-badge" alt="Python"></a>
    <a href="https://openaccess.thecvf.com/content/WACV2027/html/Scardace_Multimodal-Conditioned_Latent_Diffusion_Models_for_Spatiotemporal_Brain_MRI_Forecasting_WACV_2027_paper.html"><img src="https://img.shields.io/badge/wacv-pdf-green?style=for-the-badge&logo=adobeacrobatreader&logoWidth=20&logoColor=white&color=94DD15" alt="Paper PDF"></a>
    <a href="https://github.com/antonioscardace/MC-LDM/blob/master/LICENSE"><img src="https://img.shields.io/badge/License-MIT-lightgrey?style=for-the-badge" alt="License"></a>
</div>
<br/>

Alzheimer’s disease progresses non-linearly over decades, with marked inter-patient variability, making personalized spatiotemporal brain forecasting crucial for care planning and clinical trial design. Building on [BrLP](https://github.com/LemuelPuglisi/BrLP), **MC-LDM** extends latent diffusion-based MRI forecasting through multimodal conditioning. During training, the model learns from MRI volumes, patient metadata, regional tau-PET SUVRs, CDR global score, and APOE ε4 status. At inference, it requires only baseline MRI and patient metadata to generate personalized future MRI forecasts, without relying on additional PET scans or clinical assessments. MC-LDM achieves an **18% reduction** in regional volumetric MAE compared with the second-best baseline.

## Installation

We recommend using a dedicated virtual environment, such as [Anaconda](https://www.anaconda.com/), to avoid dependency conflicts. <br/>
The code has been tested with Python 3.9, but it is expected to work with newer versions as well.<br/>
Clone the repository and install the package in editable mode:

```console
git clone https://github.com/antonioscardace/MC-LDM.git
cd MC-LDM/
pip install -e .
```

## Training

<p align="center">
    <img src="docs/images/pipeline.png" alt="Pipeline overview" width="90%"/>
</p>

Training MC-LDM proceeds in three sequential stages: **(A)** fine-tuning the LDM via LoRA; **(B)** training ControlNet with the autoencoder, UNet, and LoRA weights frozen; and **(C)** fitting the auxiliary biomarker predictors. Train the model on your own multimodal dataset using the commands below, and monitor training progress with `Weights & Biases (W&B)`. The pre-trained BrLP models are available [here](https://github.com/LemuelPuglisi/BrLP).

```console
python scripts/train_diffusion_lora.py \
  --exp_name EXP_NAME \
  --dataset_csv data/dataset.csv \
  --diff_ckpt models/latentdiffusion.pth \
  [OPTIONS]
```

```console
python scripts/train_controlnet.py \
  --exp_name EXP_NAME \
  --dataset_csv data/dataset_longitudinal.csv \
  --diff_ckpt models/latentdiffusion.pth \
  --lora_ckpt models/lora.pth \
  [OPTIONS]
```

```console
python scripts/train_predictors.py \
  --dataset_csv data/dataset.csv \
  --output_dir models/ 
```

## Usage

To execute the standalone inference pipeline for the MC-LDM pipeline, run the following command. This script predicts the future MRI of a single patient at a specified target age based on their clinical history and saves the predicted scan as a NIfTI file (3D volume).

```console
python scripts/predict.py \
  --subject_csv data/subject/history.csv \
  --output_path results/forecast.nii.gz \
  --ae_ckpt models/autoencoder.pth \
  --diff_ckpt models/latentdiffusion.pth \
  --lora_ckpt models/lora.pth \
  --cnet_ckpt models/controlnet.pth \
  --svr_amygdala models/svr_amygdala_mean_uptake.pkl \
  --svr_hippocampus models/svr_hippocampus_mean_uptake.pkl \
  --mlp_cdr models/mlp_cdr_global.pkl \
  --dcm_cn models/dcm_cn.json \
  --dcm_mci models/dcm_mci.json \
  --dcm_ad models/dcm_ad.json \
  --atlas_map data/synthseg_code_map.json \
  --target_age 85 \
  --m 8
```

> [!IMPORTANT]
> Please, remember that this software is intended for research purposes only. It is not a medical device and must not be used for diagnosis, prognosis, or any clinical decision-making.

## Citation

WACV 2027 Proceedings:

```bib
@inproceedings{scardace2027mcldm,
    title={Multimodal-Conditioned Latent Diffusion Models for Spatiotemporal Brain MRI Forecasting},
    booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    author={Scardace, Antonio and Ingala, Silvia and Battiato, Sebastiano and Rav{\`\i}, Daniele},
    year={2027},
    pages={6410-6419}
}
```