# Datasets

All datasets are **real, public datasets** from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/), stored here as clean CSV files
(header row, one sample per row, **target in the last column**).

Load them with the helpers in [`mlfromscratch/datasets.py`](../mlfromscratch/datasets.py):

```python
from mlfromscratch.datasets import load_iris

data = load_iris()            # Dataset(X, y, feature_names, target_names, ...)
X, y = load_iris(return_X_y=True)
```

To rebuild every CSV from the original sources, run `python data/download_data.py`.
Raw downloads are cached in `data/raw/`, which git ignores.

## Overview

| File | Task | Samples | Features | Target | Used by |
|------|------|--------:|---------:|--------|---------|
| `auto_mpg.csv` | Regression | 392 | 7 numeric (+ car name) | `mpg`, fuel economy in miles per US gallon (9.0 – 46.6) | Linear Regression, KNN Regressor |
| `wine_quality_red.csv` | Regression | 1,599 | 11 numeric | `quality`, sensory score from 3 to 8 | Decision Tree Regressor, Random Forest Regressor |
| `breast_cancer.csv` | Binary classification | 569 | 30 numeric | `diagnosis`: M = malignant (212), B = benign (357) | Logistic Regression, Random Forest Classifier, PCA |
| `iris.csv` | 3-class classification | 150 | 4 numeric | `species`: setosa / versicolor / virginica (50 each) | Decision Tree Classifier, Logistic Regression (softmax) |
| `wine.csv` | 3-class classification | 178 | 13 numeric | `cultivar`: 1 (59), 2 (71), 3 (48) | KNN Classifier, Gaussian Naive Bayes, PCA |
| `sms_spam.csv` | Binary text classification | 5,574 | raw text | `label`: ham (4,827) / spam (747) | Multinomial Naive Bayes |

## Details and cleaning steps

### Auto MPG (`auto_mpg.csv`)
Fuel consumption of cars from the 1970s and early 1980s.
Features: `cylinders`, `displacement` (cu. in.), `horsepower`, `weight` (lb), `acceleration`
(seconds from 0 to 60 mph), `model_year` (70 = 1970), `origin` (1 = USA, 2 = Europe, 3 = Japan),
plus a `car_name` text column that the loader skips.
**Cleaning:** removed the 6 of 398 cars whose `horsepower` is missing (`?`).
The units are the dataset's original imperial units, kept unchanged.
Source: <https://archive.ics.uci.edu/dataset/9/auto+mpg>

### Wine Quality, red (`wine_quality_red.csv`)
Physicochemical lab tests of red *vinho verde* wines, each with a median sensory score from experts.
**Cleaning:** converted the separator from `;` to `,` and replaced spaces in column names with underscores.
Source: <https://archive.ics.uci.edu/dataset/186/wine+quality>,
from Cortez et al., *Decision Support Systems* 47(4), 2009.

### Breast Cancer Wisconsin, Diagnostic (`breast_cancer.csv`)
Ten characteristics of cell nuclei computed from digitised images of fine-needle aspirates.
Each characteristic is given as its mean (`_mean`), standard error (`_se`) and worst value (`_worst`).
**Cleaning:** dropped the patient ID column, moved `diagnosis` to the last column and named the 30 features.
Source: <https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic>

### Iris (`iris.csv`)
Fisher's (1936) classic flower measurements in cm.
**Cleaning:** removed the `Iris-` prefix from species names.
(Note: the UCI copy differs from Fisher's paper in two values, samples 35 and 38. The UCI version is kept.)
Source: <https://archive.ics.uci.edu/dataset/53/iris>

### Wine (`wine.csv`)
Results of a chemical analysis of wines grown in one region of Italy from three different cultivars.
**Cleaning:** moved the class column from first to last and named the features.
Source: <https://archive.ics.uci.edu/dataset/109/wine>

### SMS Spam Collection (`sms_spam.csv`)
5,574 real SMS messages labelled as `ham` (legitimate) or `spam`.
**Cleaning:** converted the tab-separated file to a quoted CSV with columns `message,label`.
Source: <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>,
from Almeida, Gómez Hidalgo and Yamakami, *DocEng* 2011.

## Licence

The UCI repository distributes these datasets under the
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
licence. Please cite the original authors (linked above) if you use them.
