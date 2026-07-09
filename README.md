# Student Performance Prediction — Streamlit App

This Streamlit application predicts whether a student will Pass or Fail and also predicts their Final Marks using Random Forest models (classification and regression). It converts an existing Jupyter Notebook pipeline into an interactive web app.

**Features**
- Data loading (file upload or default path)
- Data preview, info, missing values
- Preprocessing (missing value handling, scaling)
- Exploratory Data Analysis (distributions, boxplots, pairplot)
- Model training: Random Forest Classifier & Regressor
- Evaluation: accuracy, classification report, confusion matrix, regression metrics (MAE, RMSE, R2)
- Feature importance plots
- Interactive prediction page

## Installation

1. Clone the repo:

```bash
git clone <your-repo-url>
cd <repo-folder>
```

2. (Optional) Create a virtual environment and activate it.

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Running locally

Start the Streamlit app:

```bash
streamlit run "d:\\STUDENT MODEL\\app.py"
```

The app will open in your browser at `http://localhost:8501`.

## Streamlit deployment

To deploy on Streamlit Cloud (share.streamlit.io):

- Push repository to GitHub.
- Create an app on Streamlit Cloud pointing to the repository and the `app.py` file.

## GitHub deployment

Use GitHub Actions or other CI to deploy to your chosen host. Include `requirements.txt` and set the startup command to `streamlit run app.py`.

## Screenshots

- Screenshot 1: Dataset preview (placeholder)
- Screenshot 2: EDA plots (placeholder)
- Screenshot 3: Model metrics and confusion matrix (placeholder)
- Screenshot 4: Prediction UI (placeholder)

Replace placeholders with actual screenshots before publishing.

## Notes

- The app attempts to load a default dataset at `c:\\Users\\LENOVO\\Downloads\\student_dataset.csv` if no file is uploaded. You can upload your CSV using the file uploader in the sidebar.
- Ensure your dataset contains the columns: `Assignment`, `Project`, `Quiz`, and `Mid` (case-insensitive). A final marks column (e.g., `Final`) or a result column (`Result`) is used if present.
