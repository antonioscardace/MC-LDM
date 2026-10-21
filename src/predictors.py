import os
import joblib
import numpy as np
import pandas as pd

from typing import List, Union
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_regression, f_classif

# The uptake distribution is right-skewed, so the target is modelled in log space.
# The inverse transform maps the prediction back.
# Imputation and scaling sit inside the pipeline, so they are fitted on the training folds alone.
# The selector runs with k='all' and drops nothing: it is there so k can be tuned later.

def create_svr_pipeline(C: float, epsilon: float, gamma: Union[str, float], kernel: str = 'rbf') -> TransformedTargetRegressor:

    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('selector', SelectKBest(score_func=mutual_info_regression, k='all')),
        ('svr', SVR(C=C, epsilon=epsilon, gamma=gamma, kernel=kernel))
    ])

    return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)

# The CDR is an ordinal score with few distinct levels, so it is treated as a classification target.
# Early stopping keeps the network from overfitting the small training set.

def create_mlp_pipeline(lr: float, alpha: float, hidden_layers_size: tuple, max_iter: int = 300, seed: int = 42) -> Pipeline:

    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('selector', SelectKBest(score_func=f_classif, k='all')),
        ('mlp', MLPClassifier(
            hidden_layer_sizes=hidden_layers_size,
            learning_rate_init=lr,
            alpha=alpha,
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            random_state=seed
        ))
    ])

# The helpers below fit one auxiliary model and store it as a joblib artifact.
# Every artifact carries the full predictor list, which is what it is replayed with later.
# The classifier first drops the CDR levels that are too rare to be learnt.
# It can then never be predicted at inference time.
# Its label encoder is stored alongside the model, to map the predicted class back to a score.

def _selected_features(pipeline: Pipeline, predictors: List[str]) -> List[str]:
    selector = pipeline.named_steps['selector']
    return np.array(predictors)[selector.get_support()].tolist()

def _save_artifact(artifact: dict, filepath: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    joblib.dump(artifact, filepath)
    selected, all_features = artifact['selected_features'], artifact['all_features']
    print('Saved', filepath)
    print('Selected', len(selected), 'of', len(all_features), 'features:', selected)

def train_svr_and_save(df: pd.DataFrame, target: str, predictors: List[str], model: TransformedTargetRegressor, filepath: str) -> None:
    clean = df[predictors + [target]].dropna(subset=[target])
    model.fit(clean[predictors], clean[target])
    selected = _selected_features(model.regressor_, predictors)
    _save_artifact({'model_pipeline': model, 'all_features': predictors, 'selected_features': selected, 'target': target}, filepath)

def train_mlp_and_save(df: pd.DataFrame, target: str, predictors: List[str], model: Pipeline, filepath: str, min_class_size: int = 5) -> None:
    clean = df[predictors + [target]].dropna(subset=[target])
    counts = clean[target].value_counts()
    clean = clean[clean[target].isin(counts[counts >= min_class_size].index)]
    encoder = LabelEncoder()
    model.fit(clean[predictors], encoder.fit_transform(clean[target].astype(str)))
    selected = _selected_features(model, predictors)
    _save_artifact({'model_pipeline': model, 'label_encoder': encoder, 'all_features': predictors, 'selected_features': selected, 'target': target}, filepath)

# Loads the three fitted artifacts and exposes one method per imputed biomarker.
# All three are scikit-learn pipelines serialized with joblib.

class ClinicalPredictor:

    def __init__(self, path_amygdala: str, path_hippocampus: str, path_cdr: str):
        self.artifacts = {
            'amygdala': joblib.load(path_amygdala),
            'hippocampus': joblib.load(path_hippocampus),
            'cdr': joblib.load(path_cdr)
        }

    # Always replays the full predictor list the artifact was fitted on, never the selected subset.
    # Feature selection is a step inside the pipeline and expects the whole vector.

    def _as_frame(self, artifact: dict, patient_data: dict) -> pd.DataFrame:
        required = artifact['all_features']
        missing = [name for name in required if name not in patient_data]
        assert not missing, f'Missing predictors for the auxiliary model: {missing}'
        return pd.DataFrame([patient_data])[required]

    # Runs the regressor of one region.
    # The two public methods below are thin named entry points.

    def _predict_uptake(self, region: str, patient_data: dict) -> float:
        artifact = self.artifacts[region]
        return float(artifact['model_pipeline'].predict(self._as_frame(artifact, patient_data))[0])

    def predict_amygdala_uptake(self, patient_data: dict) -> float:
        return self._predict_uptake('amygdala', patient_data)

    def predict_hippocampus_uptake(self, patient_data: dict) -> float:
        return self._predict_uptake('hippocampus', patient_data)

    # The classifier was fitted on the string form of the score.
    # The predicted class is decoded back to its label and then read as a number.

    def predict_cdr_global(self, patient_data: dict) -> float:
        artifact = self.artifacts['cdr']
        encoded = artifact['model_pipeline'].predict(self._as_frame(artifact, patient_data))[0]
        return float(artifact['label_encoder'].inverse_transform([encoded])[0])