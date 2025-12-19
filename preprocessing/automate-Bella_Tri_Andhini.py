import pandas as pd
from sklearn.preprocessing import StandardScaler


def preprocess_data(input_path, output_path):
    # 1. load dataset
    df = pd.read_csv(input_path)

    # 2. copy data
    df_clean = df.copy()

    # 3. Fix negative kolom Experience
    median_experience = df_clean[df_clean["Experience"] >= 0]["Experience"].median()
    df_clean.loc[df_clean["Experience"] < 0, "Experience"] = median_experience

    # 4. benerin CCAvg format
    df_clean["CCAvg"] = (
        df_clean["CCAvg"]
        .str.replace("/", ".", regex=False)
        .astype(float)
    )

    # 5. encode
    education_mapping = {
        1: "Undergraduate",
        2: "Graduate",
        3: "Advanced"
    }
    df_clean["Education_Label"] = df_clean["Education"].map(education_mapping)

    df_clean = pd.get_dummies(
        df_clean,
        columns=["Education_Label"],
        drop_first=True
    )

    # 6. feature-target split
    X = df_clean.drop(columns=[
        "ID",
        "ZIP Code",
        "Personal Loan",
        "Education"
    ])
    y = df_clean["Personal Loan"]

    # 7. Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

    # 8. final dataset
    df_final = X_scaled.copy()
    df_final["Personal Loan"] = y.values

    # 9. save output
    df_final.to_csv(output_path, index=False)

    return df_final


if __name__ == "__main__":
    preprocess_data(
        input_path="namadataset_raw/Bank_Personal_Loan_Modelling.csv",
        output_path="preprocessing/bank_loan_preprocessed.csv"
    )