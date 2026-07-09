from app import load_data, preprocess_data, train_models

def main():
    path = r"c:\Users\LENOVO\Downloads\student_dataset.csv"
    df = load_data(path)
    if df is None:
        print("NO_DATA: dataset not found at", path)
        return
    print("Loaded dataset rows:", len(df))
    prep = preprocess_data(df)
    print("Features detected:", prep['features'])
    models = train_models(prep)
    print("Trained models:", list(models.keys()))
    if 'clf_acc' in models:
        print("Classifier accuracy:", models['clf_acc'])
    if 'reg_mae' in models:
        print("Reg MAE:", models['reg_mae'])

if __name__ == '__main__':
    main()
