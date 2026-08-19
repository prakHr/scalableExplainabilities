import os

# ============================================================
# Prevent NumPy / sklearn / BLAS from creating too many threads
# ============================================================

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import multiprocessing
import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from mpire import WorkerPool

from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from lime.lime_tabular import LimeTabularExplainer

from sklearn.preprocessing import OrdinalEncoder
from fancyimpute import KNN
import numpy as np

warnings.filterwarnings("ignore")


# ============================================================
# Feature names
# ============================================================

def get_feature_names(X, feature_names=None):

    n_features = X.shape[1]

    if feature_names is not None:

        if len(feature_names) != n_features:
            raise ValueError(
                f"Number of feature names ({len(feature_names)}) "
                f"does not match X.shape[1] ({n_features})"
            )

        return list(feature_names)

    if isinstance(X, pd.DataFrame):
        return X.columns.tolist()

    return [
        f"feature-{i + 1}"
        for i in range(n_features)
    ]


# ============================================================
# LIME worker
# ============================================================

def lime_worker(
    X_train,
    y_train,
    X_instance,
    model,
    feature_names,
    path,
    instance_index,
    num_features
):
    """
    MPire worker.

    IMPORTANT:
    MPire pool.map() unpacks each tuple in jobs and passes
    every element as a separate positional argument.

    Therefore this function must accept 8 arguments.
    """

    # --------------------------------------------------------
    # Clone model
    # --------------------------------------------------------

    worker_model = clone(model)

    # --------------------------------------------------------
    # Make sure NumPy arrays are used
    # --------------------------------------------------------

    if isinstance(X_train, pd.DataFrame):
        X_train_values = X_train.values
    else:
        X_train_values = X_train

    if isinstance(y_train, pd.Series):
        y_train_values = y_train.values
    else:
        y_train_values = y_train

    if isinstance(X_instance, pd.DataFrame):
        X_instance_values = X_instance.iloc[0].values
    else:
        X_instance_values = X_instance

    # --------------------------------------------------------
    # Fit model
    # --------------------------------------------------------

    worker_model.fit(
        X_train_values,
        y_train_values
    )

    # --------------------------------------------------------
    # Create LIME explainer INSIDE worker
    # --------------------------------------------------------

    explainer = LimeTabularExplainer(
        X_train_values,
        feature_names=feature_names,
        class_names=["MEDV"],
        verbose=False,
        mode="regression"
    )

    # --------------------------------------------------------
    # Validate feature count
    # --------------------------------------------------------

    num_features = min(
        num_features,
        len(feature_names),
        X_train_values.shape[1]
    )

    # --------------------------------------------------------
    # Generate explanation
    # --------------------------------------------------------

    explanation = explainer.explain_instance(
        X_instance_values,
        worker_model.predict,
        num_features=num_features
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    prediction = worker_model.predict(
        X_instance_values.reshape(1, -1)
    )[0]

    # --------------------------------------------------------
    # Generate matplotlib figure
    # --------------------------------------------------------

    fig = explanation.as_pyplot_figure()

    # --------------------------------------------------------
    # Save figure
    # --------------------------------------------------------

    fig.savefig(
        path,
        bbox_inches="tight",
        dpi=300
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Return only pickleable data
    # --------------------------------------------------------

    return {
        "path": path,
        "instance_index": instance_index,
        "prediction": float(prediction),
        "explanation": explanation.as_list()
    }


# ============================================================
# Multiple LIME explanations
# ============================================================

def general_explainabilities(
    X_train,
    y_train,
    X_test,
    model,
    paths,
    feature_names=None,
    instance_indices=None,
    num_features=None,
    progress_bar=True
):

    # ========================================================
    # Resolve feature names
    # ========================================================

    feature_names = get_feature_names(
        X_train,
        feature_names
    )

    # ========================================================
    # Default instance indices
    # ========================================================

    if instance_indices is None:

        instance_indices = list(
            range(len(paths))
        )

    # ========================================================
    # Validate lengths
    # ========================================================

    if len(paths) != len(instance_indices):

        raise ValueError(
            f"paths and instance_indices must have "
            f"the same length. "
            f"Got {len(paths)} and "
            f"{len(instance_indices)}."
        )

    # ========================================================
    # Validate feature names
    # ========================================================

    if X_train.shape[1] != len(feature_names):

        raise ValueError(
            f"X_train has {X_train.shape[1]} features "
            f"but feature_names has "
            f"{len(feature_names)} names."
        )

    # ========================================================
    # Convert training data once
    # ========================================================

    if isinstance(X_train, pd.DataFrame):
        X_train_values = X_train.values
    else:
        X_train_values = X_train

    if isinstance(y_train, pd.Series):
        y_train_values = y_train.values
    else:
        y_train_values = y_train

    # ========================================================
    # Create MPire jobs
    # ========================================================

    jobs = []

    for instance_index, path in zip(
        instance_indices,
        paths
    ):

        # ----------------------------------------------------
        # Extract test instance
        # ----------------------------------------------------

        if isinstance(X_test, pd.DataFrame):

            X_instance = (
                X_test.iloc[instance_index]
                .values
            )

        else:

            X_instance = X_test[
                instance_index
            ]

        jobs.append(
            (
                X_train_values,
                y_train_values,
                X_instance,
                model,
                feature_names,
                path,
                instance_index,
                num_features
            )
        )

    # ========================================================
    # Worker count
    # ========================================================

    num_cores = min(
        multiprocessing.cpu_count(),
        len(jobs)
    )


    # ========================================================
    # MPire
    # ========================================================

    with WorkerPool(
        n_jobs=num_cores,
        daemon=False
    ) as pool:

        results = pool.map(
            lime_worker,
            jobs,
            progress_bar=progress_bar
        )

    return results


def automate_imputation(users):

	# Create an empty dictionary ordinal_enc_dict
	ordinal_enc_dict = {}

	for col_name in users:
		# Create Ordinal encoder for col
	    # print(col_name)
	    ordinal_enc_dict[col_name] = OrdinalEncoder()
	    col = users[col_name]
	    
	    # Select non-null values of col
	    col_not_null = col[col.notnull()]
	    reshaped_vals = col_not_null.values.reshape(-1, 1)
	    encoded_vals = ordinal_enc_dict[col_name].fit_transform(reshaped_vals)
	    
	    # Select the non-null values for the column col_name in users and store the encoded values
	    users.loc[col.notnull(), col_name] = np.squeeze(encoded_vals)
	# print(users)
	# users = users.astype(float)
	users_KNN_imputed = users.copy(deep = True)
	# Create Mice imputer
	KNN_imputer = KNN()

	# Impute 'users' DataFrame. It is rounded to get integer values
	users_KNN_imputed.iloc[:, :] = np.round(KNN_imputer.fit_transform(users))

	# Loop over the column names in 'users'
	for col_name in users_KNN_imputed:
	    # print(col_name)
	    # Reshape the column data
	    reshaped = users_KNN_imputed[col_name].values.reshape(-1, 1)
	    
	    # Select the column's Encoder and perform inverse transform on 'reshaped'
	    users_KNN_imputed[col_name] = ordinal_enc_dict[col_name].inverse_transform(reshaped).ravel()
	# print(users_KNN_imputed)
	return users_KNN_imputed

# if __name__ == "__main__":


#     DATA_PATH = r"C:\Users\gprak\Downloads\Github Repos\scalableExplainabilities\archive\HousingData.csv"

#     df = pd.read_csv(
#         DATA_PATH
#     )
#     df = automate_imputation(df)
    
    

#     feature_names = [
#         "LSTAT",
#         "RM",
#         "NOX",
#         "PTRATIO",
#         "DIS",
#         "AGE"
#     ]

#     X = df[
#         feature_names
#     ]


#     y = df[
#         "MEDV"
#     ]

    

#     X_train, X_test, y_train, y_test = (
#         train_test_split(
#             X,
#             y,
#             test_size=0.3,
#             random_state=0
#         )
#     )

    

#     model = RandomForestRegressor(
#         max_depth=6,
#         random_state=0,
#         n_estimators=10,
#         n_jobs=1
#     )


#     instance_indices = [i for i in range(len(X_test))]

#     paths = [
#         f"lime_explanation_{i}.png"
#         for i in instance_indices
#     ]

#     results = general_explainabilities(
#         X_train=X_train,
#         y_train=y_train,
#         X_test=X_test,
#         model=model,
#         paths=paths,
#         feature_names=feature_names,
#         instance_indices=instance_indices,
#         num_features=6,
#         progress_bar=True
#     )

#     print(results)