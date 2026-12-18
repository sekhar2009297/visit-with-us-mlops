# Visit with Us — Wellness Tourism Purchase Prediction (MLOps)

## Business objective
Predict whether a customer will purchase the newly introduced Wellness Tourism Package (`ProdTaken`) before campaign outreach. The model supports prioritisation; it must not be treated as a guarantee or as the sole basis for customer decisions.

## Dataset
`data/tourism.csv` contains 4,128 records and 21 columns. The supplied CSV includes an export/index column (`Unnamed: 0`) and `CustomerID`; both are excluded from model features. `ProdTaken` is the binary target. The remaining 18 columns are model inputs. The validation script checks required fields, unique customer IDs, target values, row count, and missing-value summary.

## Repository structure
```text
visit_with_us_mlops/
├── .github/workflows/pipeline.yml
├── data/tourism.csv
├── src/
│   ├── validate_data.py
│   ├── prepare_data.py
│   └── train.py
├── artifacts/                 # generated train/test CSVs (not committed)
├── models/
│   ├── wellness_purchase_model.joblib
│   ├── metrics.json
│   ├── best_params.json
│   └── model_metadata.json
├── app.py
├── requirements.txt
└── README.md
```

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/validate_data.py
python src/prepare_data.py
python src/train.py
streamlit run app.py
```

## Pipeline design
1. **Validate/register data:** check expected columns, duplicate customer IDs, target domain and missing values.
2. **Prepare data:** load directly from `data/`, remove identifier/index fields and duplicate records, then stratified 80/20 train-test split. The train/test CSVs are passed to the next GitHub Actions job using an artifact.
3. **Build and track model:** preprocessing is fitted inside an sklearn Pipeline to avoid leakage. Numeric features use median imputation and scaling; categorical features use most-frequent imputation and one-hot encoding. GridSearchCV tunes a Random Forest using 5-fold stratified CV and ROC-AUC. Best parameters and evaluation metrics are logged to MLflow and saved as JSON.
4. **Deploy:** Streamlit loads the committed model and collects customer attributes through a form.
5. **CI/CD:** `.github/workflows/pipeline.yml` validates, prepares, uploads the data artifact, trains/evaluates, and commits the model/metrics back to `main`.

## GitHub setup
1. Create a public GitHub repository named `visit-with-us-mlops`.
2. Upload/push this project folder to the repository's `main` branch.
3. In **Settings → Actions → General → Workflow permissions**, allow read and write permissions (the workflow also requests `contents: write`).
4. Push a small change or select **Actions → Visit with Us - MLOps Pipeline → Run workflow**. Review the validate/prepare and train/evaluate jobs and download their artifacts.
5. The workflow commits the updated model to `main` after a successful training run. The workflow ignores model-only commits to avoid a retraining loop.

## Streamlit Community Cloud deployment
1. Ensure the latest trained `models/wellness_purchase_model.joblib` and metadata are committed to GitHub.
2. Go to https://share.streamlit.io/ and sign in with GitHub.
3. Select **New app**, choose the repository, branch `main`, and main file path `app.py`.
4. Deploy. The app uses `requirements.txt`; no secrets are required.
5. Copy the deployed URL and capture a screenshot of the app for submission.

## Evaluation and responsible use
Review `models/metrics.json` (accuracy, precision, recall, F1 and ROC-AUC) and `models/best_params.json`. Prioritise ROC-AUC for ranking performance, but also assess precision/recall against campaign capacity and the cost of missed buyers. Select an operating threshold using business validation rather than assuming 0.50 is optimal. Check performance across relevant customer groups, monitor drift and retrain periodically. Do not use protected/sensitive characteristics to make exclusionary decisions; conduct fairness and privacy reviews before production use.

## Submission evidence checklist
- [ ] GitHub repository URL
- [ ] Screenshot of repository folder structure
- [ ] Screenshot of successful GitHub Actions workflow
- [ ] Streamlit Community Cloud URL
- [ ] Screenshot of deployed Streamlit app
- [ ] Notebook execution with outputs and model evaluation
