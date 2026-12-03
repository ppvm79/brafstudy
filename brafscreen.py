import csv
import json
import os
from datetime import datetime
from pathlib import Path

def load_env(path):
    """Load KEY=VALUE pairs from a .env file without overriding existing variables."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value

load_env(Path(__file__).with_name(".env"))

from huggingface_hub import hf_hub_download
import numpy as np
import safetensors.torch
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "google/cellgemma-e4b"

print("Loading model and decoder...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, device_map="auto", dtype=torch.bfloat16
).eval()

def load_hf_json(filename):
    with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)

C32_CONTROLS = Path(__file__).with_name("controls_c32.json")

def load_local_controls(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

c32_controls = load_local_controls(C32_CONTROLS)

class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps

def load_decoder(name):
    cfg = load_hf_json(f"decoders/{name}/config.json")
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
    decoder.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    return decoder.eval(), mean_deltas

tahoe_decoder, tahoe_mean_deltas = load_decoder("tahoe")

PROMPT_INSTRUCTION = (
    "Examine how the single-cell sample, captured in 'Source:', responds"
    " transcriptionally to the perturbation under the stated experimental"
    " conditions. You are given the dataset-wide average prediction in 'Mean"
    " Global prediction:' and you need to predict the residual from that mean"
    " to the true final expression."
)

def load_control_cell(controls, cell_idx, mean_deltas):
    genes = [g.upper() for g in controls["genes"]]
    ctrl_expr = np.array(controls["cells"][cell_idx]["expression"], dtype=np.float32)
    mean_deltas = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec)
    return genes, ctrl_expr, baseline

def build_source_sentence(expr, gene_names, top_k=1000):
    ranked = [gene_names[i] for i in np.argsort(expr)[::-1] if expr[i] > 0]
    return " ".join(ranked[:top_k])

def build_prompt(perturbation_text, gene_names, ctrl_expr, baseline):
    return (
        f"{PROMPT_INSTRUCTION}\n\n{perturbation_text}\n\n"
        f"Source: {build_source_sentence(ctrl_expr, gene_names)}\n\n"
        f"Mean Global prediction: {build_source_sentence(baseline, gene_names)}\n"
        "Target: "
    )

def drug_text(name, smiles, conc):
    return f"Drug name: {name}\nDrug SMILES: {smiles}\nConcentration: {conc} uM"

def generate(prompt, max_new_tokens=256):
    inputs = tokenizer(
        f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
        return_tensors="pt", add_special_tokens=False
    ).to(model.device)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=True,
            temperature=0.7, pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, eot_id]
        )
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

GENES_CSV = Path(__file__).with_name("genes.csv")

def load_genes(path):
    """Read score genes from a CSV with columns gene and group."""
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    required = {"gene", "group"}
    fields = set(reader.fieldnames or [])
    if not required.issubset(fields):
        missing = ", ".join(sorted(required - fields))
        raise SystemExit(f"{path} is missing columns: {missing}")
    genes = []
    seen = set()
    for row_num, row in enumerate(reader, start=2):
        symbol = (row.get("gene") or "").strip().upper()
        if not symbol:
            continue
        if symbol in seen:
            continue
        seen.add(symbol)
        genes.append(symbol)
    if not genes:
        raise SystemExit(f"No genes found in {path}")
    return set(genes)

SCORE_GENES = load_genes(GENES_CSV)

IMMUNE_CSV = Path(__file__).with_name("immune_genes.csv")

def load_signed_genes(path):
    """Read a signed gene list. Up of an on/expose gene adds 1. Up of an off/hide gene subtracts 1."""
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    required = {"gene", "effect"}
    fields = set(reader.fieldnames or [])
    if not required.issubset(fields):
        missing = ", ".join(sorted(required - fields))
        raise SystemExit(f"{path} is missing columns: {missing}")
    positive = {"on", "expose"}
    negative = {"off", "hide"}
    weights = {}
    for row_num, row in enumerate(reader, start=2):
        symbol = (row.get("gene") or "").strip().upper()
        effect = (row.get("effect") or "").strip().lower()
        if not symbol and not effect:
            continue
        if effect in positive:
            weights[symbol] = 1
        elif effect in negative:
            weights[symbol] = -1
        else:
            raise SystemExit(
                f"{path} row {row_num}: effect must be on, off, expose, or hide, got {effect!r}"
            )
    if not weights:
        raise SystemExit(f"No genes found in {path}")
    return weights

IMMUNE_WEIGHTS = load_signed_genes(IMMUNE_CSV)
ARREST_CSV = Path(__file__).with_name("arrest_genes.csv")
APOPTOSIS_CSV = Path(__file__).with_name("apoptosis_genes.csv")
DIFFERENTIATION_CSV = Path(__file__).with_name("differentiation_genes.csv")
ARREST_WEIGHTS = load_signed_genes(ARREST_CSV)
APOPTOSIS_WEIGHTS = load_signed_genes(APOPTOSIS_CSV)
DIFFERENTIATION_WEIGHTS = load_signed_genes(DIFFERENTIATION_CSV)

def unique_genes(symbols):
    seen = set()
    ordered = []
    for symbol in symbols:
        if symbol not in seen:
            seen.add(symbol)
            ordered.append(symbol)
    return ordered

def mapk_score(up, down, gene_set):
    """Higher means the MAPK growth program is predicted to shut down.

    Each MAPK gene predicted down adds 1. Each MAPK gene in the first 30
    upregulated genes subtracts 1. Each gene counts once.
    """
    score = 0
    calls = []
    for symbol in unique_genes(up)[:30]:
        if symbol in gene_set:
            score -= 1
            calls.append(f"{symbol} up")
    for symbol in unique_genes(down):
        if symbol in gene_set:
            score += 1
            calls.append(f"{symbol} down")
    return score, calls

def signed_score(up, down, weights):
    """Score a signed gene list. Positive means the treatment direction.

    Genes with weight +1 add 1 in the first 30 ups and subtract 1 when predicted
    down. Genes with weight -1 do the opposite. Each gene counts once.
    """
    score = 0
    calls = []
    for symbol in unique_genes(up)[:30]:
        weight = weights.get(symbol)
        if weight:
            score += weight
            calls.append(f"{symbol} {'up' if weight > 0 else 'up, opposes'}")
    for symbol in unique_genes(down):
        weight = weights.get(symbol)
        if weight:
            score -= weight
            calls.append(f"{symbol} {'down' if weight > 0 else 'down, was opposing'}")
    return score, calls

def parse_and_score(text, genes, ctrl_expr, baseline, decoder, gene_set, weight_sets):
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]
    down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]
    score, mapk_calls = mapk_score(up, down, gene_set)
    signed = []
    for weights in weight_sets:
        signed.append(signed_score(up, down, weights))
    return score, mapk_calls, signed, up[:15], down[:15]

DRUGS_CSV = Path(__file__).with_name("drugs.csv")

def load_drugs(path):
    """Read drugs from a CSV with columns name, smiles, concentration_uM."""
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    required = {"name", "smiles", "concentration_uM"}
    fields = set(reader.fieldnames or [])
    if not required.issubset(fields):
        missing = ", ".join(sorted(required - fields))
        raise SystemExit(f"{path} is missing columns: {missing}")
    drugs = []
    for row_num, row in enumerate(reader, start=2):
        name = (row.get("name") or "").strip()
        smiles = (row.get("smiles") or "").strip()
        conc_raw = (row.get("concentration_uM") or "").strip()
        if not name and not smiles and not conc_raw:
            continue
        if not name or not smiles or not conc_raw:
            raise SystemExit(f"{path} row {row_num} is incomplete: {name or smiles or conc_raw}")
        try:
            conc = float(conc_raw)
        except ValueError:
            raise SystemExit(f"{path} row {row_num}: concentration_uM must be a number, got {conc_raw!r}")
        drugs.append((name, smiles, conc))
    if not drugs:
        raise SystemExit(f"No drugs found in {path}")
    return drugs

DRUGS = load_drugs(DRUGS_CSV)

RESULTS_CSV = Path(__file__).with_name("results.csv")
RESULT_FIELDS = [
    "run_id", "dataset", "cell_idx", "name", "smiles",
    "concentration_uM", "score", "immune_score", "arrest_score",
    "apoptosis_score", "differentiation_score", "genes_up", "genes_down", "response",
]
WEIGHT_SETS = [IMMUNE_WEIGHTS, ARREST_WEIGHTS, APOPTOSIS_WEIGHTS, DIFFERENTIATION_WEIGHTS]

def append_result(path, row):
    """Append one screened condition. Creates the file and header on first write."""
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

RUN_ID = datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S")

# Screen across several cells
CELL_INDICES = list(range(len(c32_controls["cells"])))

print(
    f"\nScreening {len(DRUGS)} compounds from {DRUGS_CSV.name} "
    f"on {c32_controls['cell_line']} ({c32_controls['mutation']}) cells {CELL_INDICES}, "
    f"scoring {len(SCORE_GENES)} MAPK genes from {GENES_CSV.name}, "
    f"{len(IMMUNE_WEIGHTS)} immune genes, {len(ARREST_WEIGHTS)} arrest genes, "
    f"{len(APOPTOSIS_WEIGHTS)} apoptosis genes, "
    f"and {len(DIFFERENTIATION_WEIGHTS)} differentiation genes\n"
)

all_results = []
for cell_idx in CELL_INDICES:
    print(f"=== Cell {cell_idx} ===")
    genes, ctrl_expr, baseline = load_control_cell(c32_controls, cell_idx, tahoe_mean_deltas)
    
    for name, smiles, conc in DRUGS:
        prompt = build_prompt(drug_text(name, smiles, conc), genes, ctrl_expr, baseline)
        response = generate(prompt, max_new_tokens=256)
        score, mapk_calls, signed, top_up, top_down = parse_and_score(
            response, genes, ctrl_expr, baseline, tahoe_decoder, SCORE_GENES, WEIGHT_SETS
        )
        immune, immune_calls = signed[0]
        arrest, arrest_calls = signed[1]
        apoptosis, apoptosis_calls = signed[2]
        differentiation, differentiation_calls = signed[3]
        all_results.append((
            score, immune, arrest, apoptosis, differentiation,
            cell_idx, name, conc, mapk_calls,
        ))
        append_result(RESULTS_CSV, {
            "run_id": RUN_ID,
            "dataset": "tahoe-C32",
            "cell_idx": cell_idx,
            "name": name,
            "smiles": smiles,
            "concentration_uM": conc,
            "score": score,
            "immune_score": immune,
            "arrest_score": arrest,
            "apoptosis_score": apoptosis,
            "differentiation_score": differentiation,
            "genes_up": " ".join(top_up),
            "genes_down": " ".join(top_down),
            "response": response,
        })
        print(
            f"  {name}: MAPK {score}, immune {immune}, arrest {arrest}, "
            f"apoptosis {apoptosis}, differentiation {differentiation}"
        )
        if mapk_calls:
            print(f"    MAPK: {', '.join(mapk_calls)}")
        if immune_calls:
            print(f"    immune: {', '.join(immune_calls)}")
        if arrest_calls:
            print(f"    arrest: {', '.join(arrest_calls)}")
        if apoptosis_calls:
            print(f"    apoptosis: {', '.join(apoptosis_calls)}")
        if differentiation_calls:
            print(f"    differentiation: {', '.join(differentiation_calls)}")

all_results.sort(key=lambda x: -x[0])
print("\n=== Top MAPK shutdown scores across all cells ===")
for score, immune, arrest, apoptosis, differentiation, cell_idx, name, conc, mapk_calls in all_results[:20]:
    print(
        f"Cell {cell_idx} | {name} ({conc} uM) | MAPK {score}, immune {immune}, "
        f"arrest {arrest}, apoptosis {apoptosis}, differentiation {differentiation}"
    )
    if mapk_calls:
        print(f"  {', '.join(mapk_calls)}")
print(f"\nAppended {len(all_results)} rows to {RESULTS_CSV.name}")
