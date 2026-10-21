import os
import random
import argparse
import numpy as np
import pandas as pd

from src.predictors import create_mlp_pipeline, train_mlp_and_save
from src.predictors import create_svr_pipeline, train_svr_and_save

# This script executes the third training stage of MC-LDM.
# It fits the auxiliary predictors that impute the biomarkers unavailable in routine care.
# Two Support Vector Regressors estimate the tau-PET uptake of hippocampus and amygdala.
# A Multi-Layer Perceptron classifies the global CDR.
# The hyperparameters are those selected by the nested cross-validation of the paper.
# Author: Antonio Scardace

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_csv', type=str, required=True, help='Path to the CSV file containing the dataset.')
    parser.add_argument('--output_dir',  type=str, required=True, help='Directory where the trained model artifacts will be saved.')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    cdr_model_output = os.path.join(args.output_dir, 'mlp_cdr_global.pkl')
    amygdala_model_output = os.path.join(args.output_dir, 'svr_amygdala_mean_uptake.pkl')
    hippocampus_model_output = os.path.join(args.output_dir, 'svr_hippocampus_mean_uptake.pkl')

    # Sets fixed seeds to ensure reproducibility.
    # This removes randomness and ensures consistent results across runs.

    np.random.seed(42)
    random.seed(42)

    # Keeps the training split only.
    # The validation and test subjects take no part in fitting the auxiliary models either.
    
    df = pd.read_csv(args.dataset_csv)
    df = df.loc[df['split'] == 'train'].reset_index(drop=True)
    print('Training auxiliary predictors on', len(df), 'samples.')

    # Defines the specific feature sets required for each clinical target.
    # They differ because each one was selected independently.
    # The hippocampal uptake proved predictable from the structural and genetic variables alone.

    cdr_features = [
        'diagnosis', 'age', 'sex', 'total_intracranial_volume',
        'lateral_ventricle_volume', 'amygdala_volume', 'hippocampus_volume',
        'leaspy_xi', 'leaspy_relative_stage', 'apoe4_dose'
    ]
    pet_amygdala_features = [
        'age', 'sex', 'diagnosis',
        'hippocampus_volume', 'amygdala_volume', 'lateral_ventricle_volume',
        'total_intracranial_volume', 'apoe4_dose', 'leaspy_xi', 'leaspy_relative_stage'
    ]
    pet_hippocampus_features = [
        'diagnosis', 'hippocampus_volume', 'amygdala_volume',
        'apoe4_dose', 'leaspy_xi', 'leaspy_relative_stage'
    ]

    # Initializes one pipeline per target, trains it with its own hyperparameters and saves it.
    # A separate pipeline object is built for each regressor.
    # Fitting the same estimator twice would overwrite the first model.

    train_mlp_and_save(
        df, 'cdr_global', cdr_features,
        create_mlp_pipeline(lr=0.005, alpha=0.005, hidden_layers_size=(64, 32)),
        cdr_model_output
    )
    train_svr_and_save(
        df, 'amygdala_mean_uptake', pet_amygdala_features,
        create_svr_pipeline(C=1.0, epsilon=0.05, gamma=0.01),
        amygdala_model_output
    )
    train_svr_and_save(
        df, 'hippocampus_mean_uptake', pet_hippocampus_features,
        create_svr_pipeline(C=0.1, epsilon=0.05, gamma=0.1),
        hippocampus_model_output
    )