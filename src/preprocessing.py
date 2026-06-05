# Importing necessary libraries
import numpy as np

# Numerical Missing Values
def fill_numerical_missing_values(df):

    df["LotFrontage"] = (
        df["LotFrontage"].fillna(df["LotFrontage"].median())
    )

    df["MasVnrArea"] = (
        df["MasVnrArea"].fillna(df["MasVnrArea"].median())
    )

    mask = (
        df["GarageYrBlt"].isna() & (df["GarageCars"] == 0) & (df["GarageArea"] == 0)
        )

    df.loc[mask, "GarageYrBlt"] = 0

    return df

# Categorical Missing Values
def fill_categorical_missing_values(df):
    
    df["Electrical"] = (
        df["Electrical"].fillna(df["Electrical"].mode()[0])
    )

    df["Alley"] = (
        df["Alley"].fillna("NoAlley")
    )

    df["BsmtQual"] = (
        df["BsmtQual"].fillna("NoBsmt")
    )

    df["BsmtCond"] = (
        df["BsmtCond"].fillna("NoBsmt")
    )

    df["BsmtExposure"] = (
        df["BsmtExposure"].fillna("NoBsmt")
    )

    df["BsmtFinType1"] = (
        df["BsmtFinType1"].fillna("NoBsmt")
    )

    df["BsmtFinType2"] = (
        df["BsmtFinType2"].fillna("NoBsmt")
    )

    df["FireplaceQu"] = (
        df["FireplaceQu"].fillna("NoFireplace")
    )

    df["GarageType"] = (
        df["GarageType"].fillna("NoGarage")
    )

    df["GarageFinish"] = (
        df["GarageFinish"].fillna("NoGarage")
    )

    df["GarageQual"] = (
        df["GarageQual"].fillna("NoGarage")
    )

    df["GarageCond"] = (
        df["GarageCond"].fillna("NoGarage")
    )

    df["PoolQC"] = (
        df["PoolQC"].fillna("NoPool")
    )

    df["Fence"] = (
        df["Fence"].fillna("NoFence")
    )

    df["MiscFeature"] = (
        df["MiscFeature"].fillna("None")
    )

    df["MasVnrType"] = (
        df["MasVnrType"].fillna("None")
    )

    return df

# Feature Engineering
def transform_features(df):

    df["SalePrice"] = np.log1p(df["SalePrice"])

    log_cols = [
        "LotArea",
        "LotFrontage",
        "MasVnrArea",
        "BsmtFinSF1",
        "BsmtFinSF2",
        "BsmtUnfSF",
        "TotalBsmtSF",
        "1stFlrSF",
        "GrLivArea",
        "OpenPorchSF",
        "WoodDeckSF",
        "EnclosedPorch",
        "ScreenPorch",
        "3SsnPorch",
        "PoolArea",
        "MiscVal"
    ]

    for col in log_cols:
        df[col] = np.log1p(df[col])
    
    return df

# Main function to preprocess the data
def preprocess(df):
    df = fill_numerical_missing_values(df)
    df = fill_categorical_missing_values(df)
    df = transform_features(df)

    return df