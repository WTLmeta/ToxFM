# A cross-modal foundation framework unlocks mechanistic drug-toxicity insights from chemistry and transcriptomics

Drug-induced toxicity remains a major bottleneck for small-molecule therapeutic development, and computational safety assessment still rests on models that read molecular structure alone. Here we present a cross-modal foundation model that unlocks mechanistic drug-toxicity insights by integrating molecular chemistry with LINCS-L1000 perturbation-derived transcriptomic signatures. We constructed UniToxDB, a curated multi-modal toxicology benchmark of 78,535 compounds and 72,521 endpoint-labelled records spanning ten clinical toxicity endpoints. The model couples SMILES, molecular-graph, landmark-gene expression and protein-interaction encoders through a bidirectional cross-fusion transformer, is pre-trained with four self-supervised objectives and fine-tunes a single backbone across all ten endpoints. Dual-mode inference supports both paired chemistry-transcriptomics inputs and molecule-only prediction for compounds without perturbation profiles. ToxFM outperformed five structure-only molecular foundation models on all ten endpoints, reaching per-endpoint AUROC of 0.83–0.95 (macro-average 0.92), and a hierarchical attribution pipeline decomposes each prediction into substructures, landmark genes, enriched pathways, docking poses and drug–gene–pathway–phenotype cascades. Coupling the model to virtual-cell simulation closed the loop from structure to simulated cellular phenotype, reproducing dose-dependent viability loss and fingolimod-induced lymphocyte redistribution. An open web server exposes prediction, interpretation and batch screening.

## Repository Structure

```
toxfm/
├── toxfm/                     # Core Python package
│   ├── models/
│   │   ├── gnn.py             # Graph encoders (GIN / GCN / GAT / GraphSAGE, ProteinGNN)
│   │   ├── attention.py       # Co-attention + Transformer cross-fusion
│   │   ├── smiles.py          # SMILES vocabulary, augmentation, self-supervised encoder
│   │   ├── pretrain.py        # MultimodalPretrainModel + dynamic loss balancer
│   │   └── finetune.py        # MultimodalFinetuneModel (classification head)
│   ├── data/
│   │   ├── protein_graph.py   # STRING PPI graph construction / loading
│   │   ├── lincs.py           # LINCS loading + masking
│   │   ├── dataset.py         # Pretraining / fine-tuning datasets
│   │   ├── folds.py           # Fold-split discovery utilities
│   │   └── Tox_FM_datasets.zip # Fine-tuning benchmark archive (Git LFS)
│   └── utils/
│       └── metrics.py         # Evaluation metrics + FocalLoss
├── train_pretrain.py          # Pretraining entry point
├── train_finetune.py          # Fine-tuning entry point (single CV, StratifiedKFold)
├── run_cv.py                  # 5-fold cross-validation entry point
├── run_scaffold_split.py      # Scaffold-based 5-fold split (no scaffold overlap)
├── gene_list.txt              # LINCS probe/gene list used to build the PPI graph
```

## Dataset

The curated toxicity benchmark is distributed in this repository as **`toxfm/data/Tox_FM_datasets.zip`**, stored with **Git LFS** together with the pretraining corpus:

| File | Size | Content |
|---|---|---|
| `toxfm/data/Tox_FM_datasets.zip` | 108 MB | Fine-tuning benchmark; unzips to `Tox_FM_datasets.csv` (434 MB) |
| `merged_lincs_combined.csv` | 553 MB | Pretraining corpus (`SMILES` + `LINCS_*` columns, no `Label`) |

### Downloading the datasets

Both files are tracked as LFS objects, so a plain `git clone` or GitHub's "Download ZIP" button only yields small pointer files. Fetch the real content with:

```bash
git lfs install                              # once per machine
git clone https://github.com/WTLmeta/ToxFM.git
cd ToxFM
git lfs pull                                 # download the actual data files
```

If you already cloned the repository without LFS, simply run `git lfs pull` inside it. Afterwards verify the sizes:

```bash
ls -lh toxfm/data/Tox_FM_datasets.zip merged_lincs_combined.csv   # 108 MB / 553 MB
```

### Extracting the benchmark

```bash
unzip toxfm/data/Tox_FM_datasets.zip        # produces Tox_FM_datasets.csv
```

| Property | Value |
|---|---|
| Samples (rows) | 60,417 |
| Columns | 981 |
| Toxicity endpoints | 10 |
| Label balance | `0`: 29,670 / `1`: 30,280 (≈ 1:1) |

### Column layout

| Columns | Content |
|---|---|
| `SMILES` | Molecule 2D structure |
| `ToxicityType` | Toxicity endpoint category (see below) |
| `LINCS_*` (978 columns) | LINCS transcriptomic features, one column per Affymetrix HG-U133A probe (e.g. `LINCS_200814_at`) |
| `Label` | Binary toxicity label (0 = non-toxic, 1 = toxic) |

The 978 `LINCS_*` columns are the LINCS embedding modality, and they line up one-to-one with the probes listed in `gene_list.txt`, which is used to build the protein–protein-interaction graph.

### Toxicity endpoints

| Endpoint | Samples |
|---|---|
| Acute toxicity | 20,406 |
| CardioToxicity | 18,307 |
| Hematotoxicity | 5,066 |
| Mitochondrial toxicity | 3,755 |
| Clinical toxicity | 3,288 |
| Carcinogenic | 2,699 |
| Hepatotoxicity | 2,544 |
| Neurotoxicity | 1,478 |
| Respiratory toxicity | 1,319 |
| Nephrotoxicity | 1,088 |

The extracted CSV can be fed directly to `train_finetune.py --csv_file`; the pretraining corpus `merged_lincs_combined.csv` uses the same `SMILES` + `LINCS_*` layout but has no `Label` column.

## Environment Setup

### Core Dependencies

- Python 3.9
- PyTorch 2.5
- PyTorch Geometric 2.5 (with `torch-scatter`)

### Key Python Packages

- `numpy`
- `pandas`
- `scikit-learn`
- `tqdm`
- `rdkit` (SMILES canonicalization and augmentation)
- `networkx` (protein-protein-interaction graph)
- `requests` (STRING API access)

### Installation

```bash
# 1. Create and activate a conda environment
conda create -n toxfm python=3.9 -y
conda activate toxfm

# 2. Install PyTorch (adjust the CUDA build to match your hardware)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# 3. Install PyTorch Geometric
pip install torch_geometric==2.5.1 torch-scatter -f https://data.pyg.org/whl/torch-2.5.1+cu121.html

# 4. Install the remaining dependencies
pip install numpy pandas scikit-learn tqdm rdkit networkx requests
```

## Quick Start

### Notice

The pipeline assumes the following inputs are available:

- A **CSV file** that contains a `SMILES` column, one `Label` column (for supervised tasks), and additional columns that are interpreted as LINCS gene-expression features.
- A **gene list file** (`gene_list.txt`) listing the LINCS probes/genes, used to construct the protein-protein-interaction graph via the STRING API.
- A **pretrained model checkpoint** produced by `train_pretrain.py`.

### 1. Pretraining

`train_pretrain.py` performs self-supervised multimodal pretraining. The configuration (paths, modalities, hyperparameters) is set at the bottom of the script; edit it and run:

```bash
python train_pretrain.py
```

By default it uses all four modalities `['mol', 'smiles', 'lincs_embed', 'lincs_graph']` and saves the checkpoint defined by `output_model_path`.

### 2. Fine-tuning

`train_finetune.py` fine-tunes a pretrained checkpoint on a labeled CSV using stratified K-fold cross-validation and reports the mean and standard deviation of the metrics:

```bash
python train_finetune.py \
  --csv_file data/merge_linc.csv \
  --pretrained_model_path model/multimodal_pretrain_model.pth \
  --gene_list_file gene_list.txt \
  --modalities mol smiles lincs_embed lincs_graph \
  --epochs 50 --batch_size 64 --cv_folds 5 --learning_rate 3e-4 \
  --output_dir output/finetuned
```

> `--modalities` accepts any combination of `mol`, `smiles`, `lincs_embed`, `lincs_graph`. The `gene_list_file` is required when `lincs_graph` is used.

### 3. Scaffold-based 5-fold splitting

`run_scaffold_split.py` partitions a labeled CSV into 5 folds by Murcko scaffold, ensuring that no scaffold appears in both the training and test set of any fold. Scaffolds are shuffled (seed 42) and greedily assigned to the currently smallest fold to keep fold sizes balanced. Input/output paths are configured in the `datasets` list at the bottom of the script; the splits are written to `scaffold_splits/`:

```bash
python run_scaffold_split.py
```

Each dataset produces `scaffold_splits/<dataset>/fold_1 ... fold_5`, and every fold directory contains:

| File | Content |
|---|---|
| `train.csv` | Training molecules (scaffolds from the other 4 folds) |
| `test.csv` | Test molecules (held-out scaffolds) |
| `train_scaffolds.csv` | Scaffolds used for training |
| `test_scaffolds.csv` | Held-out scaffolds with molecule counts |

### 4. Cross-validation on pre-split folds

`run_cv.py` runs 5-fold cross-validation on a dataset that is already partitioned into fold files (e.g. produced by `run_scaffold_split.py`), and exports per-fold and aggregated metrics:

```bash
python run_cv.py \
  --base_dir scaffold_splits/acute_no_overlap \
  --pretrained_model_path model/multimodal_pretrain_model.pth \
  --gene_list_file gene_list.txt \
  --modalities mol smiles lincs_embed lincs_graph \
  --epochs 50 --batch_size 32 --learning_rate 3e-4 \
  --output_dir output/cv_results
```