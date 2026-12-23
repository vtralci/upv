# APA · Machine Learning (Aprendizaje Automático)

Lab notebooks and study material for the Machine Learning course of the BSc in Artificial Intelligence at the Universitat Politècnica de València (UPV), 2026-27. Notebooks are written in Spanish.

## Labs

| # | Notebook | Topic | Data |
|---|----------|-------|------|
| 1 | [Working environment](1/TL01_Entorno_de_trabajo.ipynb) | NumPy, SciPy, Matplotlib, scikit-learn and Hugging Face `datasets` | MNIST, Fashion-MNIST, CIFAR-10 |
| 2 | [Principal component analysis](2/TL2_Analisis_de_componentes_principales.ipynb) | PCA for dimensionality reduction | MNIST, Fashion-MNIST, CIFAR-10 |
| 3 | [Hyperparameters](3/TL3_Hiperparámetros.ipynb) | SGD, validation, cross-validation, hyperparameter search | Image datasets via `datasets` |
| 4 | [Discriminant analysis](4/practice4.ipynb) | LDA and QDA | MNIST, Fashion-MNIST, CIFAR-10 |
| 5 | [Logistic regression](5/TL05_Regresion_logistica.ipynb) | Logistic regression with polynomial feature engineering | Synthetic, MNIST, Fashion-MNIST, CIFAR-10 |
| 6 | [Linear regression](6/RegresionLineal.ipynb) | Linear regression with and without feature engineering | auto-mpg, Fish, California housing |

## Study guide

A guide in Spanish for topics T07–T13 (decision theory, discriminant analysis, logistic and linear regression, instance-based methods, tree ensembles, unsupervised learning): glossary, explanations, step-by-step exercise recipes and a cheat sheet.

- [Markdown version](guia_APA_T07-T13.md)
- [HTML version](guia_APA_T07-T13.html) (download and open in a browser)

## Running the notebooks

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt seaborn
jupyter lab   # install jupyterlab first, or open the notebooks in VS Code
```

Lab material is based on the course handouts by the APA teaching staff (UPV).
