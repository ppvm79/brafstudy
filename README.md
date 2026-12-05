# BRAF study

Screens small-molecule drugs on C32 melanoma cells with [CellGemma](https://huggingface.co/google/cellgemma-e4b) and scores the predicted gene response. The inference guide is in the [CellGemma docs](https://gemma.ai/models/cellgemma/inference/).

C32 (`CVCL_1097`) carries BRAF p.V600E. The local controls are in `controls_c32.json`: 10 cells, scaled so the expression sums to the Tahoe library value. The screen runs every uncommented row in `drugs.csv` on all 10 cells and appends one row per cell to `results.csv`.

The model predicts which genes go up or down. The scores count those calls. They are not measurements of cell death, immune killing, cell-cycle arrest, differentiation, or antiviral activity.

## Run

Use the virtual environment one folder above this project: Feel free to setup an environment inside the repository or use another one. Using cuda is strongly recommended.
```

`brafscreen.py` loads `.env` before it talks to Hugging Face. Put the token on one line and do not commit that file: the code works without the token.

```
HF_TOKEN=hf_...
```

The script loads `google/cellgemma-e4b` and the Tahoe expression decoder, then screens every active drug. One run uses the GPU. Start a second `brafscreen.py` only after the first has exited.

Results append. A new run does not replace old rows. Rows from the same launch share a `run_id` timestamp. The dataset field is `tahoe-C32`.

## Drug list

`drugs.csv` is the active list. Columns:

```
name,smiles,concentration_uM
```

Blank lines and lines starting with `#` are ignored, so a tested drug can stay in the file with a `#` in front of it. `concentration_uM` must be a number. The doses used for these screens are `0.05`, `0.5`, and `5.0`.

The model needs a small-molecule SMILES. Antibodies and peptides cannot be screened. The active list is a name-blind check of the MAPK calls, cobimetinib analogs, and HDAC inhibitors. The MAPK list it replaced is in `drugs_mapk.csv`. The antiviral list is in `drugs_antiviral.csv`. The HIV list is in `drugs_backup.csv`. The list before that is in `drugs_bacckup.csv`.

## Scores

Each score uses genes from one CSV in this folder. A gene counts once. Only the first 30 unique upregulated genes can add or subtract for the up direction. Every unique downregulated gene on the list counts.

| Score column | Gene file | Higher means |
| --- | --- | --- |
| `score` | `genes.csv` | MAPK growth genes are predicted down |
| `immune_score` | `immune_genes.csv` | the tumor cell is predicted easier for T cells to see |
| `arrest_score` | `arrest_genes.csv` | arrest genes are up and division genes are down |
| `apoptosis_score` | `apoptosis_genes.csv` | death-program genes are up and survival genes are down |
| `differentiation_score` | `differentiation_genes.csv` | differentiated melanoma genes are up |

MAPK (`genes.csv`, columns `gene,group`): a listed gene predicted down adds 1. The same gene in the first 30 upregulated genes subtracts 1.

The other four files use columns `gene,effect`:

- `on` or `expose`: up in the first 30 adds 1, down subtracts 1.
- `off` or `hide`: up in the first 30 subtracts 1, down adds 1.

DMSO on the latest C32 cells sits near 0 on the MAPK score. Compare a drug with DMSO and with the other drugs in the same run before treating a positive score as a call.

## Results

`results.csv` columns:

```
run_id,dataset,cell_idx,name,smiles,concentration_uM,score,immune_score,arrest_score,apoptosis_score,differentiation_score,genes_up,genes_down,response
```

`genes_up` and `genes_down` keep the first 15 called genes. `response` is the model text (`+GENE` and `-GENE` tokens). Early rows that have no response text also have blank scores. Do not add a column to this file while a screen is appending, or new rows will land in the wrong fields.

## Files

| File | Role |
| --- | --- |
| `brafscreen.py` | Loads the model, screens `drugs.csv`, appends `results.csv` |
| `controls_c32.json` | Ten C32 control cells |
| `drugs.csv` | Active drug, SMILES, and dose rows |
| `genes.csv` | MAPK genes for `score` |
| `immune_genes.csv` | Antigen, interferon, and hide genes |
| `arrest_genes.csv` | Arrest and division genes |
| `apoptosis_genes.csv` | Death-program and survival genes |
| `differentiation_genes.csv` | Differentiated and invasive melanoma genes |
| `results.csv` | Append-only screen output |
| `mapk_report.txt` | Older MAPK-only writeup. It does not include the later scores |
