import openml

def load_data():

    dataset = openml.datasets.get_dataset(42165)

    X, y, _, _ = dataset.get_data(
        dataset_format="dataframe",
        target=dataset.default_target_attribute
        )
    
    dataset = X.iloc[:, 1:-1].copy()
    dataset["SalePrice"] = y

    return dataset