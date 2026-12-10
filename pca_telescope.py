"""Principal component analysis on the MAGIC gamma telescope data.

Started as a Codecademy guided project (PCA). Part 1 does PCA by hand with an
eigendecomposition of the correlation matrix; part 2 repeats it with
scikit-learn and asks whether a classifier can still separate gamma-ray
signals from background noise after squeezing 10 features into 2.
I added the comparison against all 10 features and the sweep over the number
of components.

Run:  python pca_telescope.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write figures to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

HERE = Path(__file__).parent
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)

# ===================== Part 1: PCA by hand =====================
# Task 1: read the data and drop missing values
df = pd.read_csv(HERE / "data" / "telescope_data.csv", index_col=0)
df = df.dropna()  # the original called df.dropna() without keeping the result
print(df.head())

# Task 2: separate the class column (g = gamma signal, h = hadron background)
classes = df["class"]
data_matrix = df.drop(columns="class")
print(f"{len(df):,} events, {data_matrix.shape[1]} features, classes: {classes.value_counts().to_dict()}")

# Task 3: correlation matrix
correlation_matrix = data_matrix.corr()
fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(correlation_matrix, cmap="Greens", ax=ax)
ax.set_title("Feature correlations")
fig.tight_layout()
fig.savefig(FIGURES / "correlations.png", dpi=150)

# Task 4: eigendecomposition, largest eigenvalue first
eigenvalues, eigenvectors = np.linalg.eig(correlation_matrix)
indices = eigenvalues.argsort()[::-1]
eigenvalues = eigenvalues[indices]
eigenvectors = eigenvectors[:, indices]

# Tasks 5 and 6: share of information (variance) per principal axis
information_percents = eigenvalues / eigenvalues.sum() * 100
cumulative_information_percents = np.cumsum(information_percents)
n_for_95 = int(np.argmax(cumulative_information_percents >= 95)) + 1
print("Variance explained per axis (%):", np.round(information_percents, 1))
print(f"Axes needed for 95% of the variance: {n_for_95} of {len(eigenvalues)}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(range(1, 11), information_percents, "ro-", linewidth=2)
axes[0].set(title="Scree plot", xlabel="Principal axis", ylabel="% of variance explained")
axes[1].plot(range(1, 11), cumulative_information_percents, "ro-", linewidth=2)
axes[1].axhline(95, color="grey", ls="--")
axes[1].axvline(n_for_95, color="grey", ls=":")
axes[1].set(title="Cumulative variance", xlabel="Number of principal axes", ylabel="% of variance explained")
fig.tight_layout()
fig.savefig(FIGURES / "scree.png", dpi=150)

# ===================== Part 2: PCA with scikit-learn =====================
# Task 1: standardize
data_matrix_standardized = (data_matrix - data_matrix.mean(axis=0)) / data_matrix.std(axis=0)

# Tasks 2-4: full PCA; the variance ratios match the hand-made ones above
pca = PCA()
pca.fit(data_matrix_standardized)
assert np.allclose(pca.explained_variance_ratio_ * 100, information_percents), "sklearn and by-hand PCA disagree"
print("scikit-learn PCA matches the by-hand eigendecomposition")

# Tasks 5-6: two components, plotted by class
pca_2 = PCA(n_components=2)
principal_components = pca_2.fit_transform(data_matrix_standardized)
pcs = pd.DataFrame({"PC1": principal_components[:, 0], "PC2": principal_components[:, 1], "class": classes.values})
grid = sns.lmplot(x="PC1", y="PC2", data=pcs, hue="class", fit_reg=False, scatter_kws={"s": 4, "alpha": 0.3}, height=4.5)
grid.figure.suptitle("Events on the first two principal components", y=1.02)
grid.figure.savefig(FIGURES / "pc1_pc2.png", dpi=150, bbox_inches="tight")

y = classes.astype("category").cat.codes


def svc_score(X):
    """Train a linear SVM on 67% of events and score it on the other 33%."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)
    svc = LinearSVC(random_state=0, tol=1e-5, max_iter=10000)
    svc.fit(X_train, y_train)
    return svc.score(X_test, y_test)


# Task 7: classifier on the 2 principal components
score_pca2 = svc_score(principal_components)
# Task 8: classifier on just the first two original features
score_first2 = svc_score(data_matrix_standardized.iloc[:, [0, 1]])
# Added: all 10 original features, and every number of components
score_all = svc_score(data_matrix_standardized)
sweep = {k: svc_score(PCA(n_components=k).fit_transform(data_matrix_standardized)) for k in range(1, 11)}
majority = y.value_counts(normalize=True).max()

print(f"\nTest accuracy, linear SVM (always guessing 'gamma' scores {majority:.1%}):")
print(f"  first 2 original features : {score_first2:.1%}")
print(f"  first 2 principal comps   : {score_pca2:.1%}")
print(f"  all 10 original features  : {score_all:.1%}")
print("  k principal components    :", {k: f"{v:.1%}" for k, v in sweep.items()})

fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.plot(list(sweep), [v * 100 for v in sweep.values()], "o-", label="first k principal components")
ax.axhline(score_all * 100, color="green", ls="--", label="all 10 original features")
ax.axhline(score_first2 * 100, color="orange", ls=":", label="first 2 original features")
ax.axhline(majority * 100, color="grey", ls="-.", label="always guess 'gamma'")
ax.set(xlabel="Number of principal components", ylabel="Test accuracy (%)", title="Linear SVM accuracy")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / "accuracy_vs_components.png", dpi=150)
