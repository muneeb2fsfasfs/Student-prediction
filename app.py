import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
	accuracy_score,
	classification_report,
	confusion_matrix,
	mean_absolute_error,
	mean_squared_error,
	r2_score,
)


@st.cache_data
def load_data(path: str = None):
	if path:
		try:
			df = pd.read_csv(path)
			return df
		except Exception:
			return None
	return None


def _detect_columns(df: pd.DataFrame):
	cols = {c.lower().strip(): c for c in df.columns}
	# feature candidates
	feature_names = ['assignment', 'project', 'quiz', 'mid']
	features = []
	for f in feature_names:
		if f in cols:
			features.append(cols[f])
	# detect final marks column
	final_candidates = ['final', 'final marks', 'finalmarks', 'final_marks', 'final_mark']
	final_col = None
	for c in final_candidates:
		if c in cols:
			final_col = cols[c]
			break
	# detect result column
	result_candidates = ['result', 'passfail', 'status', 'outcome']
	result_col = None
	for c in result_candidates:
		if c in cols:
			result_col = cols[c]
			break
	return features, final_col, result_col


@st.cache_data
def preprocess_data(df: pd.DataFrame):
	df_clean = df.copy()
	# basic missing value handling
	numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
	df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].mean())

	features, final_col, result_col = _detect_columns(df_clean)
	if not features:
		raise ValueError('Required features not found. Expected columns: Assignment, Project, Quiz, Mid')

	X = df_clean[features].copy()

	# regression target
	if final_col and final_col in df_clean.columns:
		y_reg = df_clean[final_col].astype(float)
	else:
		y_reg = None

	# classification target
	if result_col and result_col in df_clean.columns:
		y_class = df_clean[result_col].astype(str)
	elif y_reg is not None:
		# create pass/fail with threshold 50
		y_class = y_reg.apply(lambda v: 'Pass' if float(v) >= 50 else 'Fail')
	else:
		y_class = None

	# encode class labels
	label_enc = None
	y_class_enc = None
	if y_class is not None:
		label_enc = LabelEncoder()
		y_class_enc = label_enc.fit_transform(y_class)

	scaler = StandardScaler()
	X_scaled = scaler.fit_transform(X)

	return {
		'df': df_clean,
		'features': features,
		'X': X,
		'X_scaled': X_scaled,
		'y_reg': y_reg,
		'y_class': y_class,
		'y_class_enc': y_class_enc,
		'scaler': scaler,
		'label_enc': label_enc,
	}


@st.cache_resource
def train_models(_prep: dict, random_state: int = 42):
	results = {}
	X = _prep['X_scaled']
	features = _prep['features']

	if _prep['y_class_enc'] is not None:
		y = _prep['y_class_enc']
		X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
		clf = RandomForestClassifier(n_estimators=100, random_state=random_state)
		clf.fit(X_train, y_train)
		y_pred = clf.predict(X_test)
		acc = accuracy_score(y_test, y_pred)
		cm = confusion_matrix(y_test, y_pred)
		creport = classification_report(y_test, y_pred, output_dict=True)
		results['classifier'] = clf
		results['clf_acc'] = acc
		results['clf_cm'] = cm
		results['clf_report'] = creport

	if _prep['y_reg'] is not None:
		y = _prep['y_reg'].values
		X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
		reg = RandomForestRegressor(n_estimators=100, random_state=random_state)
		reg.fit(X_train, y_train)
		y_pred = reg.predict(X_test)
		mae = mean_absolute_error(y_test, y_pred)
		mse = mean_squared_error(y_test, y_pred)
		rmse = np.sqrt(mse)
		r2 = r2_score(y_test, y_pred)
		results['regressor'] = reg
		results['reg_mae'] = mae
		results['reg_mse'] = mse
		results['reg_rmse'] = rmse
		results['reg_r2'] = r2

	results['features'] = features
	results['scaler'] = _prep['scaler']
	results['label_enc'] = _prep['label_enc']

	return results


def plot_confusion_matrix(cm, labels):
	fig, ax = plt.subplots()
	sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax)
	ax.set_xlabel('Predicted')
	ax.set_ylabel('Actual')
	ax.set_title('Confusion Matrix')
	return fig


def plot_feature_importances(model, feature_names, top_n=10):
	importances = model.feature_importances_
	indices = np.argsort(importances)[::-1]
	names = [feature_names[i] for i in indices]
	fig, ax = plt.subplots()
	sns.barplot(x=importances[indices], y=names, ax=ax)
	ax.set_title('Feature Importances')
	return fig


def predict_input(models: dict, input_dict: dict):
	scaler = models['scaler']
	clf = models.get('classifier')
	reg = models.get('regressor')
	label_enc = models.get('label_enc')

	features = models['features']
	arr = np.array([input_dict[f] for f in features]).reshape(1, -1)
	arr_scaled = scaler.transform(arr)

	out = {}
	if clf is not None:
		pred = clf.predict(arr_scaled)
		if label_enc is not None:
			pred_label = label_enc.inverse_transform(pred)
		else:
			pred_label = pred
		out['classification'] = pred_label[0]
	if reg is not None:
		reg_pred = reg.predict(arr_scaled)
		out['regression'] = float(reg_pred[0])
	return out


def show_dataframe_info(df: pd.DataFrame):
	st.subheader('Dataset Preview')
	st.dataframe(df.head(10))
	st.subheader('Dataset Info')
	buf = io.StringIO()
	df.info(buf=buf)
	buf.seek(0)
	st.text(buf.getvalue())
	st.subheader('Missing Values')
	st.table(df.isnull().sum())


def main():
	st.set_page_config(page_title='Student Performance Prediction', layout='wide')
	st.title('Student Performance Prediction')

	st.sidebar.header('Navigation')
	page = st.sidebar.selectbox('Go to', ['Overview', 'Exploratory Data Analysis', 'Model Training', 'Prediction'])

	uploaded_file = st.sidebar.file_uploader('Upload dataset CSV', type=['csv'])
	repo_path = os.path.join(os.path.dirname(__file__), 'student_dataset.csv')
	df = None
	if uploaded_file is not None:
		df = pd.read_csv(uploaded_file)
	elif os.path.exists(repo_path):
		df = pd.read_csv(repo_path)
	else:
		df = None

	if df is None:
		st.warning('No dataset found. Upload a CSV or add student_dataset.csv to the repository.')
		st.stop()

	if page == 'Overview':
		st.header('Overview')
		st.write('This application reproduces the notebook: Random Forest Classifier and Regressor for student performance.')
		show_dataframe_info(df)
		st.subheader('Summary Statistics')
		st.dataframe(df.describe())

	elif page == 'Exploratory Data Analysis':
		st.header('Exploratory Data Analysis')
		st.write('Basic plots and charts')
		try:
			features, final_col, result_col = _detect_columns(df)
			st.subheader('Feature Distributions')
			for f in features:
				fig, ax = plt.subplots()
				sns.histplot(df[f].dropna(), kde=True, ax=ax)
				ax.set_title(f'Distribution of {f}')
				st.pyplot(fig)

			if final_col:
				fig, ax = plt.subplots()
				sns.boxplot(x=df[final_col], ax=ax)
				ax.set_title(f'Boxplot of {final_col}')
				st.pyplot(fig)

			if len(features) >= 2:
				st.subheader('Pairplot (sample)')
				sample = df[features].sample(min(200, len(df)))
				pair = sns.pairplot(sample)
				st.pyplot(pair.fig)
		except Exception as e:
			st.error('EDA failed: {}'.format(e))

	elif page == 'Model Training':
		st.header('Model Training')
		st.write('Preprocessing and training models')
		try:
			prep = preprocess_data(df)
		except Exception as e:
			st.error('Preprocessing error: {}'.format(e))
			st.stop()

		st.subheader('Preprocessed Features')
		st.dataframe(pd.DataFrame(prep['X'], columns=prep['features']).head())

		if st.button('Train Models'):
			with st.spinner('Training models...'):
				models = train_models(prep)
			st.success('Training completed')

			if 'clf_acc' in models:
				st.metric('Classifier Accuracy', f"{models['clf_acc']:.4f}")
				st.subheader('Classification Report')
				st.table(pd.DataFrame(models['clf_report']).transpose())
				labels = models['label_enc'].classes_ if models.get('label_enc') is not None else ['Class 0', 'Class 1']
				fig_cm = plot_confusion_matrix(models['clf_cm'], labels)
				st.pyplot(fig_cm)
				fig_imp = plot_feature_importances(models['classifier'], models['features'])
				st.pyplot(fig_imp)

			if 'reg_mae' in models:
				st.subheader('Regression Metrics')
				st.metric('MAE', f"{models['reg_mae']:.4f}")
				st.metric('RMSE', f"{models['reg_rmse']:.4f}")
				st.metric('R2 Score', f"{models['reg_r2']:.4f}")
				fig_imp_reg = plot_feature_importances(models['regressor'], models['features'])
				st.pyplot(fig_imp_reg)

			# cache the trained models in session state for prediction page
			st.session_state['models'] = models

	elif page == 'Prediction':
		st.header('Interactive Prediction')
		if 'models' not in st.session_state:
			st.warning('Models not trained yet. Go to Model Training and click Train Models to train.')
		else:
			models = st.session_state['models']
			features = models['features']
			st.subheader('Input Student Scores')
			input_vals = {}
			cols = st.columns(len(features))
			for i, f in enumerate(features):
				with cols[i]:
					v = st.number_input(f, min_value=0.0, max_value=100.0, value=float(df[f].mean()))
					input_vals[f] = v

			if st.button('Predict'):
				try:
					out = predict_input(models, input_vals)
					if 'classification' in out:
						st.success(f"Prediction (Pass/Fail): {out['classification']}")
					if 'regression' in out:
						st.metric('Predicted Final Marks', f"{out['regression']:.2f}")
				except Exception as e:
					st.error(f'Prediction failed: {e}')


if __name__ == '__main__':
	main()
