# PCA on the MAGIC Gamma Telescope Data

Principal component analysis on 19,020 telescope events, done by hand and then
with scikit-learn. A linear classifier then tests how much signal survives when
10 features are squeezed into a few.

> **Codecademy guided project** (Principal Component Analysis). I built the
> first version during the course. Later I added a check that the two PCA
> methods agree, a baseline, and the comparison across numbers of components.

## The question

Each event is described by 10 measurements of the light pattern the telescope
sees. It is either a **gamma ray** (signal) or a **hadron shower** (background).
Can a few principal components tell them apart as well as all 10 features?

## Results

### Variance

- The first principal component explains 42% of the variance.
- 7 of the 10 components are needed to reach 95%.

![Scree plot](figures/scree.png)

I computed PCA two ways: an eigendecomposition of the correlation matrix, and
scikit-learn's `PCA` on standardized data. The script checks that both give the
same variance ratios.

### Classification

These are linear SVM results on a held-out 33% test set (`random_state=42`):

| Features | Test accuracy |
|---|---:|
| Always guess "gamma" (baseline) | 64.8% |
| First 2 original features | 71.9% |
| First 2 principal components | 74.2% |
| First 5 principal components | 78.0% |
| All 10 original features | 78.7% |

![Accuracy vs number of components](figures/accuracy_vs_components.png)

Two principal components beat two of the original features. Five components
come within 0.7 points of using all ten. But 78.7% is the ceiling for a
*linear* model on this data, so PCA saves dimensions here rather than adding
accuracy.

## What I changed after the course

- Added the "always guess gamma" baseline, the all-features model and the
  sweep over 1 to 10 components. The course compared only 2 PCs against 2
  original features.
- Added the check that the by-hand and scikit-learn PCA agree.
- Merged the two course scripts into one. Figures are saved to `figures/`.

## Data

Bock, R. (2004). **MAGIC Gamma Telescope** [Dataset]. UCI Machine Learning
Repository. [doi:10.24432/C52C8B](https://doi.org/10.24432/C52C8B). Licensed
CC BY 4.0.

The events are Monte Carlo simulations of what a ground-based Cherenkov
gamma-ray telescope records. `data/telescope_data.csv` is the copy Codecademy
supplied.

## Run it

```bash
pip install -r requirements.txt
python pca_telescope.py
```

## What I'd do next

- Try a nonlinear model, such as an RBF SVM or gradient boosting. That would
  show whether the 78.7% ceiling comes from the linear model or the features.
- Compare PCA with feature selection, which keeps the original, interpretable
  measurements.
