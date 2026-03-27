# PLA-Based Plastic Environmental Stability Prediction

This is a lightweight English web app built from your original Python workflow. It keeps the core functions of the uploaded code:

- Upload an Excel dataset
- Train a random forest regression model
- Hyperparameter search
- Show training and test metrics (R², RMSE, MAE)
- Plot observed vs predicted scatter plots
- Plot top-15 feature importances
- Plot a SHAP summary figure
- Single-sample prediction
- Batch prediction and Excel export

## 1. Required dataset columns

Your training Excel file must include these columns:

- Polymer_type
- PLA_content
- Polymer_form
- Crystallinity
- Additive_flag
- Additive
- Enzyme_flag
- Enzyme
- Pretreatment
- Pretreatment_duration
- Exposure_time
- Medium_type
- Temperature
- pH
- Mass_loss

For **batch prediction**, the file must contain all feature columns except `Mass_loss` is optional.

## 2. How to run on Windows

### Option A: Double-click

Double-click:

`run_website.bat`

The script will:
1. create a virtual environment if needed
2. install the required packages
3. start the website

Then open your browser and visit:

`http://127.0.0.1:5000`

### Option B: Run manually in Command Prompt

```bash
cd path\to\pla_english_web_app
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open:

`http://127.0.0.1:5000`

## 3. Main folders

- `app.py` – Flask backend
- `templates/index.html` – English webpage
- `static/css/style.css` – webpage style
- `uploads/` – uploaded Excel files
- `downloads/` – exported batch prediction files
- `static/results/` – generated model plots
