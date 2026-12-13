# Deep Tabular Learning

The project focuses on implementing, evaluating, and improving **Artificial Neural Network (ANN)** models for tabular data, inspired by the research paper:

📄 **[Revisiting Deep Learning Models for Tabular Data](https://arxiv.org/abs/2106.11959)**


## 📊  Datasets

- **[Diabetes Health Indicators Dataset – Kaggle - CDC](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)**

- **HIGGS Small** : From the paper

> we splited the datasets for a fair comparison 

> each prepared dataset directory contains `info.json` and `N_<split>.npy` / `y_<split>.npy` for `train`, `val`, and `test`

> `data/` holds the input splits and `new_data/` holds the cleaned splited data by `preprocessing.ipynb`.


## How to run

### Set up Env

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Or Windows PowerShell

```sh
py -3.12 -m venv .venv`
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

### Starting the GUI Demo

```sh
python Gui/backend.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). 


### Notebooks

| Notebook | What it does |
| --- | --- |
| `preprocessing.ipynb` | Inspects prepared splits and can regenerate `new_data/`. The export cells write files there; skip them if you only want to inspect the data. |
| `ft_transformer_base.ipynb` | Runs the Base paper model and saves results and model. |
| `ft_transformer_v2_compact.ipynb` | Runs the V2 Compact experiments and saves results and model. |
| `ft transformer vs architecture improved.ipynb` | Compares the Base and periodic-embedding variants. |
| `ft_transformer_model_comparison.ipynb` | Reads existing results, prediction CSVs, and training histories to generate comparison plots. No retraining is needed to inspect those outputs. |


For a detailed explanation of the model architecture, experiments, and results, see the [FT-Transformer Project Report](FT%20Transforme%20Report.pdf).