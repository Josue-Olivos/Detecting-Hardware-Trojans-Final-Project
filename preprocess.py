import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


def prepare_data():
    # 1. Load dataset and clean string formatting
    data = pd.read_excel("HEROdata2.xlsx")
    data = data.fillna(0).drop_duplicates()

    data['Label'] = data['Label'].astype(str).str.strip("'")
    data['Circuit'] = data['Circuit'].astype(str).str.strip("'")

    # 2. Extract base circuit family (e.g., 'C2670-T001' -> 'C2670')
    data['Family'] = data['Circuit'].apply(lambda x: x.split('-T')[0].upper())

    # 3. Drop zero-variance columns
    constant_cols = [col for col in data.columns if data[col].nunique() <= 1]
    data = data.drop(columns=constant_cols)

    # 4. Encode target ('Trojan Free' -> 0, 'Trojan Infected' -> 1)
    y = data['Label'].map({'Trojan Free': 0, 'Trojan Infected': 1}).values
    groups = data['Family'].values

    feature_cols = [c for c in data.columns if c not in ['Label', 'Circuit', 'Family']]

    # 5. Within-family baseline delta normalization (removes circuit-size bias)
    x_norm = pd.DataFrame(index=data.index)
    for col in feature_cols:
        clean_means = data[data['Label'] == 'Trojan Free'].groupby('Family')[col].mean()
        family_baseline = data['Family'].map(clean_means).fillna(
            data.groupby('Family')[col].transform('min')
        )
        x_norm[col] = (data[col] - family_baseline) / (family_baseline.abs() + 1e-6)

    # 6. Drop highly correlated features (> 0.95)
    corr_matrix = x_norm.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
    x_norm = x_norm.drop(columns=to_drop)

    # 7. Group-aware train/test split (no data leakage across splits)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    train_idx, test_idx = next(gss.split(x_norm, y, groups))

    x_train, x_test = x_norm.iloc[train_idx].values, x_norm.iloc[test_idx].values
    y_train, y_test = y[train_idx].reshape(-1, 1), y[test_idx].reshape(-1, 1)

    # 8. Fit scaler strictly on training data
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    return (x_train, x_test, y_train, y_test)


