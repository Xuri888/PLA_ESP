import os
import io
import json
import uuid
import joblib
import traceback
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from flask import Flask, render_template, request, redirect, url_for, flash, send_file
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.stats import randint

try:
    from skopt import BayesSearchCV
    from skopt.space import Integer, Categorical
    SKOPT_AVAILABLE = True
except Exception:
    SKOPT_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

sns.set_style('whitegrid')

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / 'uploads'
DOWNLOAD_DIR = BASE_DIR / 'downloads'
RESULTS_DIR = BASE_DIR / 'static' / 'results'
STATE_PATH = BASE_DIR / 'latest_state.json'
MODEL_PATH = BASE_DIR / 'latest_model.joblib'
ALLOWED_EXTENSIONS = {'.xlsx', '.xls'}

for folder in [UPLOAD_DIR, DOWNLOAD_DIR, RESULTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    'Polymer_type', 'PLA_content', 'Polymer_form', 'Crystallinity',
    'Additive_flag', 'Additive', 'Enzyme_flag', 'Enzyme',
    'Pretreatment', 'Pretreatment_duration',
    'Exposure_time', 'Medium_type', 'Temperature', 'pH'
]
TARGET_COL = 'Mass_loss'

CONTINUOUS_FEATURES = [
    'PLA_content', 'Crystallinity', 'Pretreatment_duration',
    'Exposure_time', 'Temperature', 'pH'
]
CATEGORICAL_FEATURES = [
    'Polymer_type', 'Polymer_form', 'Additive_flag', 'Additive',
    'Enzyme_flag', 'Enzyme', 'Pretreatment', 'Medium_type'
]

app = Flask(__name__)
app.secret_key = 'pla-english-web-app-secret-key'


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def create_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='None')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    return ColumnTransformer([
        ('num', numeric_transformer, CONTINUOUS_FEATURES),
        ('cat', categorical_transformer, CATEGORICAL_FEATURES)
    ])


def evaluate_model(y_true, y_pred):
    return {
        'r2': float(r2_score(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'mae': float(mean_absolute_error(y_true, y_pred))
    }


def clean_value(value):
    if pd.isna(value):
        return 'None'
    text = str(value).strip()
    return text if text else 'None'


def plot_predicted_vs_observed(y_true, y_pred, metrics, title, save_path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.75)
    lower = min(float(np.min(y_true)), float(np.min(y_pred)))
    upper = max(float(np.max(y_true)), float(np.max(y_pred)))
    ax.plot([lower, upper], [lower, upper], 'r--', lw=2)
    ax.set_xlabel('Observed Mass Loss (%)')
    ax.set_ylabel('Predicted Mass Loss (%)')
    ax.set_title(title)
    ax.text(
        0.03, 0.97,
        f"R² = {metrics['r2']:.3f}\nRMSE = {metrics['rmse']:.3f}\nMAE = {metrics['mae']:.3f}",
        transform=ax.transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.85)
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def create_feature_importance_plot(best_pipeline, save_path):
    model = best_pipeline.named_steps['regressor']
    onehot_features = (
        best_pipeline.named_steps['preprocessor']
        .named_transformers_['cat']
        .named_steps['onehot']
        .get_feature_names_out(CATEGORICAL_FEATURES)
    )
    all_features = CONTINUOUS_FEATURES + list(onehot_features)

    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': all_features,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=feature_importance_df, x='Importance', y='Feature', ax=ax)
    ax.set_title('Top 15 Feature Importances')
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return all_features


def create_shap_plot(best_pipeline, X_train, all_features, save_path):
    if not SHAP_AVAILABLE:
        return 'SHAP is not installed. The SHAP summary plot was skipped.'

    try:
        model = best_pipeline.named_steps['regressor']
        X_train_transformed = best_pipeline.named_steps['preprocessor'].transform(X_train)
        if hasattr(X_train_transformed, 'toarray'):
            X_train_transformed = X_train_transformed.toarray()
        X_train_transformed = X_train_transformed.astype(float)

        if X_train_transformed.shape[0] > 300:
            sample_idx = np.random.RandomState(42).choice(
                X_train_transformed.shape[0], size=300, replace=False
            )
            X_plot = X_train_transformed[sample_idx]
        else:
            X_plot = X_train_transformed

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_plot)

        plt.figure(figsize=(9, 6))
        shap.summary_plot(shap_values, X_plot, feature_names=all_features, show=False)
        plt.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()
        return None
    except Exception as exc:
        return f'SHAP plot could not be generated: {exc}'


def fit_search(pipeline, X_train, y_train, n_iter=20, cv=5):
    if SKOPT_AVAILABLE:
        param_space = {
            'regressor__n_estimators': Integer(100, 500),
            'regressor__max_depth': Integer(5, 30),
            'regressor__min_samples_split': Integer(2, 10),
            'regressor__min_samples_leaf': Integer(1, 5),
            'regressor__max_features': Categorical(['sqrt', 'log2', 0.5]),
            'regressor__bootstrap': Categorical([True, False])
        }
        search = BayesSearchCV(
            estimator=pipeline,
            search_spaces=param_space,
            n_iter=n_iter,
            cv=cv,
            scoring='r2',
            n_jobs=-1,
            random_state=42,
            verbose=0
        )
        search_method = 'Bayesian optimization (BayesSearchCV)'
    else:
        param_space = {
            'regressor__n_estimators': randint(100, 501),
            'regressor__max_depth': randint(5, 31),
            'regressor__min_samples_split': randint(2, 11),
            'regressor__min_samples_leaf': randint(1, 6),
            'regressor__max_features': ['sqrt', 'log2', 0.5],
            'regressor__bootstrap': [True, False]
        }
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_space,
            n_iter=n_iter,
            cv=cv,
            scoring='r2',
            n_jobs=-1,
            random_state=42,
            verbose=0
        )
        search_method = 'Randomized search (fallback because scikit-optimize is unavailable)'

    search.fit(X_train, y_train)
    return search, search_method


def prepare_training_data(df: pd.DataFrame):
    missing_cols = [col for col in FEATURE_COLS + [TARGET_COL] if col not in df.columns]
    if missing_cols:
        raise ValueError('Missing required columns: ' + ', '.join(missing_cols))

    model_df = df[FEATURE_COLS + [TARGET_COL]].copy()
    for col in CATEGORICAL_FEATURES:
        model_df[col] = model_df[col].apply(clean_value)
    return model_df


def save_state(state: dict):
    with open(STATE_PATH, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def load_state():
    if not STATE_PATH.exists():
        return None
    with open(STATE_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


def to_static_url(file_path: Path) -> str:
    relative = file_path.relative_to(BASE_DIR / 'static').as_posix()
    return url_for('static', filename=relative)


def delete_current_model_artifacts() -> bool:
    removed = False
    state = load_state()

    if state and isinstance(state.get('plots'), dict):
        run_dirs = set()
        for plot_url in state['plots'].values():
            if not plot_url or not isinstance(plot_url, str):
                continue
            marker = '/static/'
            if marker not in plot_url:
                continue
            relative_part = plot_url.split(marker, 1)[1]
            plot_path = BASE_DIR / 'static' / relative_part
            if plot_path.exists():
                run_dirs.add(plot_path.parent)
        for run_dir in run_dirs:
            if run_dir.exists() and run_dir.is_dir():
                shutil.rmtree(run_dir, ignore_errors=True)
                removed = True

    for file_path in [MODEL_PATH, STATE_PATH]:
        if file_path.exists():
            file_path.unlink()
            removed = True

    return removed


@app.route('/')
def index():
    state = load_state()
    return render_template('index.html', state=state, has_model=MODEL_PATH.exists(), feature_cols=FEATURE_COLS,
                           continuous_features=CONTINUOUS_FEATURES,
                           categorical_features=CATEGORICAL_FEATURES)


@app.route('/train', methods=['POST'])
def train():
    file = request.files.get('dataset')
    sheet_name = request.form.get('sheet_name', 'Sheet1').strip() or 'Sheet1'
    search_iter = request.form.get('search_iter', '20').strip()
    cv_folds = request.form.get('cv_folds', '5').strip()

    if not file or not file.filename:
        flash('Please upload an Excel dataset first.', 'error')
        return redirect(url_for('index'))

    if not allowed_file(file.filename):
        flash('Please upload an .xlsx or .xls file.', 'error')
        return redirect(url_for('index'))

    try:
        n_iter = max(5, min(50, int(search_iter)))
        cv = max(3, min(10, int(cv_folds)))
    except ValueError:
        flash('Search iterations and CV folds must be integers.', 'error')
        return redirect(url_for('index'))

    run_id = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
    run_dir = RESULTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    upload_name = f'{run_id}_{Path(file.filename).name}'
    upload_path = UPLOAD_DIR / upload_name
    file.save(upload_path)

    try:
        df = pd.read_excel(upload_path, sheet_name=sheet_name)
        model_df = prepare_training_data(df)
        X = model_df[FEATURE_COLS].copy()
        y = model_df[TARGET_COL].copy()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, random_state=42
        )

        preprocessor = create_preprocessor()
        rf = RandomForestRegressor(random_state=42)
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('regressor', rf)
        ])

        search, search_method = fit_search(pipeline, X_train, y_train, n_iter=n_iter, cv=cv)
        best_pipeline = search.best_estimator_

        y_pred_train = best_pipeline.predict(X_train)
        y_pred_test = best_pipeline.predict(X_test)

        train_metrics = evaluate_model(y_train, y_pred_train)
        test_metrics = evaluate_model(y_test, y_pred_test)

        train_plot = run_dir / 'train_scatter.png'
        test_plot = run_dir / 'test_scatter.png'
        importance_plot = run_dir / 'feature_importance.png'
        shap_plot = run_dir / 'shap_summary.png'

        plot_predicted_vs_observed(y_train, y_pred_train, train_metrics, 'Training Set: Observed vs Predicted', train_plot)
        plot_predicted_vs_observed(y_test, y_pred_test, test_metrics, 'Test Set: Observed vs Predicted', test_plot)
        all_features = create_feature_importance_plot(best_pipeline, importance_plot)
        shap_message = create_shap_plot(best_pipeline, X_train, all_features, shap_plot)

        category_options = {
            col: sorted({clean_value(v) for v in X[col].tolist()})
            for col in CATEGORICAL_FEATURES
        }
        numeric_defaults = {
            col: (None if pd.isna(X[col].median()) else float(X[col].median()))
            for col in CONTINUOUS_FEATURES
        }

        model_bundle = {
            'model': best_pipeline,
            'feature_cols': FEATURE_COLS,
            'continuous_features': CONTINUOUS_FEATURES,
            'categorical_features': CATEGORICAL_FEATURES,
            'category_options': category_options,
            'numeric_defaults': numeric_defaults
        }
        joblib.dump(model_bundle, MODEL_PATH)

        state = {
            'app_title': 'PLA-Based Plastic Environmental Stability Prediction',
            'dataset_name': file.filename,
            'sheet_name': sheet_name,
            'row_count': int(df.shape[0]),
            'search_method': search_method,
            'search_iter': n_iter,
            'cv_folds': cv,
            'best_score': float(search.best_score_),
            'best_params': {k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v)
                            for k, v in search.best_params_.items()},
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'category_options': category_options,
            'numeric_defaults': numeric_defaults,
            'plots': {
                'train_plot': to_static_url(train_plot),
                'test_plot': to_static_url(test_plot),
                'importance_plot': to_static_url(importance_plot),
                'shap_plot': to_static_url(shap_plot) if shap_plot.exists() else None
            },
            'shap_message': shap_message,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        save_state(state)

        flash('Model training finished successfully.', 'success')
        return redirect(url_for('index'))

    except Exception as exc:
        traceback.print_exc()
        flash(f'Training failed: {exc}', 'error')
        return redirect(url_for('index'))


@app.route('/delete-model', methods=['POST'])
def delete_model():
    try:
        removed = delete_current_model_artifacts()
        if removed:
            flash('The current trained model and report were deleted. You can train a new model now.', 'success')
        else:
            flash('No trained model was found. You can start a new training run directly.', 'error')
    except Exception as exc:
        flash(f'Model deletion failed: {exc}', 'error')
    return redirect(url_for('index'))


@app.route('/predict-single', methods=['POST'])
def predict_single():
    if not MODEL_PATH.exists():
        flash('Please train a model first.', 'error')
        return redirect(url_for('index'))

    try:
        model_bundle = joblib.load(MODEL_PATH)
        row = {}
        for col in model_bundle['continuous_features']:
            value = request.form.get(col, '').strip()
            row[col] = np.nan if value == '' else float(value)
        for col in model_bundle['categorical_features']:
            row[col] = clean_value(request.form.get(col, 'None'))

        input_df = pd.DataFrame([row])[FEATURE_COLS]
        prediction = float(model_bundle['model'].predict(input_df)[0])

        state = load_state() or {}
        state['latest_single_prediction'] = {
            'input': row,
            'prediction': prediction,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        save_state(state)

        flash(f'Single-sample prediction completed: {prediction:.4f} % mass loss', 'success')
        return redirect(url_for('index'))

    except Exception as exc:
        flash(f'Single prediction failed: {exc}', 'error')
        return redirect(url_for('index'))


@app.route('/predict-batch', methods=['POST'])
def predict_batch():
    if not MODEL_PATH.exists():
        flash('Please train a model first.', 'error')
        return redirect(url_for('index'))

    file = request.files.get('batch_file')
    sheet_name = request.form.get('batch_sheet_name', 'Sheet1').strip() or 'Sheet1'

    if not file or not file.filename:
        flash('Please upload a batch prediction Excel file.', 'error')
        return redirect(url_for('index'))

    if not allowed_file(file.filename):
        flash('Please upload an .xlsx or .xls file for batch prediction.', 'error')
        return redirect(url_for('index'))

    try:
        model_bundle = joblib.load(MODEL_PATH)
        batch_df = pd.read_excel(file, sheet_name=sheet_name)

        missing_cols = [col for col in FEATURE_COLS if col not in batch_df.columns]
        if missing_cols:
            raise ValueError('Missing required columns: ' + ', '.join(missing_cols))

        input_df = batch_df[FEATURE_COLS].copy()
        for col in model_bundle['categorical_features']:
            input_df[col] = input_df[col].apply(clean_value)

        predictions = model_bundle['model'].predict(input_df)
        result_df = batch_df.copy()
        result_df['Predicted_Mass_loss'] = predictions

        output_name = f'batch_prediction_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'
        output_path = DOWNLOAD_DIR / output_name
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            result_df.to_excel(writer, index=False, sheet_name='Predictions')

        return send_file(output_path, as_attachment=True, download_name=output_name)

    except Exception as exc:
        flash(f'Batch prediction failed: {exc}', 'error')
        return redirect(url_for('index'))


@app.route('/download-template')
def download_template():
    template_path = DOWNLOAD_DIR / 'batch_input_template.xlsx'
    if not template_path.exists():
        df = pd.DataFrame(columns=FEATURE_COLS)
        with pd.ExcelWriter(template_path, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Sheet1')
    return send_file(template_path, as_attachment=True, download_name='batch_input_template.xlsx')


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)
