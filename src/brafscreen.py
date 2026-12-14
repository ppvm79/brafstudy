import csv
import json
import os
import sys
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

REPO_ROOT = Path(__file__).resolve().parent.parent
load_env(REPO_ROOT / ".env")

from huggingface_hub import hf_hub_download
import numpy as np
from rdkit import Chem
import safetensors.torch
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "google/cellgemma-e4b"
BASE_DIR = REPO_ROOT

CONTROLS = Path(os.environ.get("CONTROLS_FILE", str(BASE_DIR / "data" / "controls" / "controls_ht29_pseudobulk.json")))
GENES_CSV = BASE_DIR / "data" / "gene_panels" / "colon_mapk_genes.csv"
IMMUNE_CSV = BASE_DIR / "data" / "gene_panels" / "colon_immune_genes.csv"
ARREST_CSV = BASE_DIR / "data" / "gene_panels" / "arrest_genes.csv"
APOPTOSIS_CSV = BASE_DIR / "data" / "gene_panels" / "apoptosis_genes.csv"
ESCAPE_CSV = BASE_DIR / "data" / "gene_panels" / "colon_escape_genes.csv"

DRUGS_CSV = BASE_DIR / "data" / "libraries" / "drugs.csv"
CYTOKINES_CSV = BASE_DIR / "data" / "libraries" / "cytokines.csv"
COMBOS_CSV = BASE_DIR / "data" / "libraries" / "combos.csv"
RESULTS_CSV = BASE_DIR / "results" / "raw" / "results_v2.csv"

MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "8192"))
TOP_K_SCORE = int(os.environ.get("TOP_K_SCORE", "500"))
SEED = int(os.environ.get("SEED", "42"))
N_CELLS = int(os.environ.get("N_CELLS", "0"))  # 0 = all control cells
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.7"))
DO_SAMPLE = os.environ.get("DO_SAMPLE", "1").strip().lower() not in {"0", "false", "no"}


def canonicalize_smiles(smiles):
    """Convert any valid SMILES to RDKit canonical aromatic isomeric SMILES (matching CellGemma training)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise SystemExit(f"Invalid SMILES for RDKit canonicalization: {smiles!r}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

PROMPT_INSTRUCTION = (
    "Examine how the single-cell sample, captured in 'Source:', responds"
    " transcriptionally to the perturbation under the stated experimental"
    " conditions. You are given the dataset-wide average prediction in 'Mean"
    " Global prediction:' and you need to predict the residual from that mean"
    " to the true final expression."
)

RESULT_FIELDS = [
    "run_id", "dataset", "controls_file", "cell_idx", "name", "smiles",
    "concentration_uM", "max_new_tokens", "truncated", "n_up", "n_down", "n_contradictions",
    "mapk_mean_lfc", "dusp6_lfc", "spry4_lfc",
    "immune_mean_lfc", "arrest_mean_lfc", "apoptosis_mean_lfc", "escape_mean_lfc",
    "mapk_sym_score", "immune_sym_score", "arrest_sym_score", "apoptosis_sym_score", "escape_sym_score",
    "genes_up", "genes_down", "response",
]


def load_hf_json(filename):
    with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
        return json.load(f)


def load_local_controls(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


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


def load_control_cell(controls, cell_idx, mean_deltas):
    genes = [g.upper() for g in controls["genes"]]
    ctrl_expr = np.array(controls["cells"][cell_idx]["expression"], dtype=np.float32)
    mean_deltas_up = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([mean_deltas_up[g] for g in genes], dtype=np.float32)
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
    return f"Drug name: {name}\nDrug SMILES: {canonicalize_smiles(smiles)}\nConcentration: {conc} uM"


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
    for row in reader:
        symbol = (row.get("gene") or "").strip().upper()
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        genes.append(symbol)
    if not genes:
        raise SystemExit(f"No genes found in {path}")
    return set(genes)


def load_signed_genes(path):
    """Read a signed gene list. Up of an on/expose gene adds +1; off/hide adds -1."""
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


def unique_genes(symbols):
    seen = set()
    ordered = []
    for symbol in symbols:
        if symbol not in seen:
            seen.add(symbol)
            ordered.append(symbol)
    return ordered


def parse_genes(text, gene_to_idx):
    """Split model output into known unique upregulated and downregulated genes, flagging contradictions."""
    tokens = text.split()
    raw_up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]
    raw_down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]
    up = unique_genes(raw_up)
    down = unique_genes(raw_down)
    contradictions = sorted(set(up) & set(down))
    if contradictions:
        cset = set(contradictions)
        up_clean = [g for g in up if g not in cset]
        down_clean = [g for g in down if g not in cset]
    else:
        up_clean, down_clean = up, down
    return up_clean, down_clean, contradictions


def reconstruct(up, down, gene_to_idx, ctrl_expr, baseline, decoder):
    """Reconstruct post-perturbation expression and log-scale delta from control using ExpressionDecoder."""
    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]  # mean_global residual task (CellGemma Tahoe decoder)
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append(
                    [is_up, float(rank), float(len(up)), float(len(down))] + task_oh
                )
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(feats, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    predicted_expr = np.maximum(0.0, baseline + residual_vec)
    predicted_lfc = predicted_expr - ctrl_expr
    return predicted_expr, predicted_lfc


def mapk_score_symmetric(up, down, gene_set, top_k=TOP_K_SCORE):
    """Symmetric count score: top_k downregulated MAPK genes (+1) minus top_k upregulated (-1)."""
    score = 0
    calls = []
    for symbol in up[:top_k]:
        if symbol in gene_set:
            score -= 1
            calls.append(f"{symbol} up")
    for symbol in down[:top_k]:
        if symbol in gene_set:
            score += 1
            calls.append(f"{symbol} down")
    return score, calls


def signed_score_symmetric(up, down, weights, top_k=TOP_K_SCORE):
    """Symmetric count score using the same top_k cutoff on both up and down gene lists."""
    score = 0
    calls = []
    for symbol in up[:top_k]:
        weight = weights.get(symbol)
        if weight:
            score += weight
            calls.append(f"{symbol} {'up' if weight > 0 else 'up, opposes'}")
    for symbol in down[:top_k]:
        weight = weights.get(symbol)
        if weight:
            score -= weight
            calls.append(f"{symbol} {'down' if weight > 0 else 'down, was opposing'}")
    return score, calls


def mean_unsigned_lfc(predicted_lfc, gene_to_idx, gene_set):
    """Mean predicted delta from control across gene_set (negative = downregulated)."""
    vals = [float(predicted_lfc[gene_to_idx[g]]) for g in gene_set if g in gene_to_idx]
    return sum(vals) / len(vals) if vals else 0.0


def mean_signed_lfc(predicted_lfc, gene_to_idx, weights):
    """Mean signed predicted delta from control (positive = favorable direction)."""
    vals = [float(predicted_lfc[gene_to_idx[g]]) * w for g, w in weights.items() if g in gene_to_idx]
    return sum(vals) / len(vals) if vals else 0.0


def parse_and_score(text, genes, ctrl_expr, baseline, decoder, gene_set, weight_sets, top_k=TOP_K_SCORE):
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down, contradictions = parse_genes(text, gene_to_idx)
    predicted_expr, predicted_lfc = reconstruct(up, down, gene_to_idx, ctrl_expr, baseline, decoder)

    mapk_sym, mapk_calls = mapk_score_symmetric(up, down, gene_set, top_k=top_k)
    mapk_lfc = mean_unsigned_lfc(predicted_lfc, gene_to_idx, gene_set)
    dusp6_lfc = float(predicted_lfc[gene_to_idx["DUSP6"]]) if "DUSP6" in gene_to_idx else 0.0
    spry4_lfc = float(predicted_lfc[gene_to_idx["SPRY4"]]) if "SPRY4" in gene_to_idx else 0.0

    signed_sym = []
    signed_lfc = []
    for weights in weight_sets:
        signed_sym.append(signed_score_symmetric(up, down, weights, top_k=top_k))
        signed_lfc.append(mean_signed_lfc(predicted_lfc, gene_to_idx, weights))

    return {
        "mapk_sym": mapk_sym,
        "mapk_calls": mapk_calls,
        "mapk_mean_lfc": mapk_lfc,
        "dusp6_lfc": dusp6_lfc,
        "spry4_lfc": spry4_lfc,
        "predicted_expr": predicted_expr,
        "signed_sym": signed_sym,
        "signed_lfc": signed_lfc,
        "n_up": len(up),
        "n_down": len(down),
        "contradictions": contradictions,
        "top_up": up[:15],
        "top_down": down[:15],
    }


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
        drugs.append((name, canonicalize_smiles(smiles), conc))
    if not drugs:
        raise SystemExit(f"No drugs found in {path}")
    return drugs


def load_cytokines(path):
    """Read cytokines from a CSV with columns name and gene."""
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    required = {"name", "gene"}
    fields = set(reader.fieldnames or [])
    if not required.issubset(fields):
        missing = ", ".join(sorted(required - fields))
        raise SystemExit(f"{path} is missing columns: {missing}")
    cytokines = []
    seen = set()
    for row_num, row in enumerate(reader, start=2):
        name = (row.get("name") or "").strip()
        gene = (row.get("gene") or "").strip().upper()
        if not name and not gene:
            continue
        if not name or not gene:
            raise SystemExit(f"{path} row {row_num} is incomplete")
        if gene in seen:
            raise SystemExit(f"{path} row {row_num}: duplicate gene {gene}")
        seen.add(gene)
        cytokines.append((name, gene))
    if not cytokines:
        raise SystemExit(f"No cytokines found in {path}")
    return cytokines


def cytokine_text(gene, sentences):
    """Gene name plus its knowledge-graph sentence. No SMILES and no concentration."""
    sentence = sentences.get(gene)
    if not sentence:
        raise SystemExit(f"No knowledge-graph sentence for {gene}")
    sentence = sentence.strip()
    if not sentence.startswith(gene):
        sentence = f"{gene}\n{sentence}"
    return sentence


def load_combos(path):
    """Read combinations. Rows that share a combo name are one prompt, in file order."""
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    required = {"combo", "name", "smiles", "concentration_uM"}
    fields = set(reader.fieldnames or [])
    if not required.issubset(fields):
        missing = ", ".join(sorted(required - fields))
        raise SystemExit(f"{path} is missing columns: {missing}")
    groups = {}
    order = []
    for row_num, row in enumerate(reader, start=2):
        combo = (row.get("combo") or "").strip()
        name = (row.get("name") or "").strip()
        smiles = (row.get("smiles") or "").strip()
        conc_raw = (row.get("concentration_uM") or "").strip()
        if not combo and not name and not smiles and not conc_raw:
            continue
        if not combo or not name or not smiles or not conc_raw:
            raise SystemExit(f"{path} row {row_num} is incomplete")
        try:
            conc = float(conc_raw)
        except ValueError:
            raise SystemExit(f"{path} row {row_num}: concentration_uM must be a number, got {conc_raw!r}")
        if combo not in groups:
            groups[combo] = []
            order.append(combo)
        groups[combo].append((name, canonicalize_smiles(smiles), conc))
    if not order:
        raise SystemExit(f"No combinations found in {path}")
    return [(combo, groups[combo]) for combo in order]


def combo_text(parts):
    """Each drug in the full single-drug format, one after another."""
    return "\n".join(drug_text(name, smiles, conc) for name, smiles, conc in parts)


def append_result(path, row):
    """Append one screened condition. Creates the file and header on first write."""
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def dose_label(conc):
    return "cytokine" if conc == "" else f"{conc} uM"


def resolve_path(arg):
    p = Path(arg)
    return p if p.is_absolute() else BASE_DIR / p


def generate(model, tokenizer, prompt, max_new_tokens=MAX_NEW_TOKENS):
    inputs = tokenizer(
        f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
        return_tensors="pt", add_special_tokens=False
    ).to(model.device)
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=[tokenizer.eos_token_id, eot_id],
    )
    if DO_SAMPLE:
        gen_kwargs.update(do_sample=True, temperature=TEMPERATURE)
    else:
        gen_kwargs.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    gen_ids = out[0, inputs["input_ids"].shape[1]:]
    truncated = len(gen_ids) >= max_new_tokens and int(gen_ids[-1]) not in {tokenizer.eos_token_id, eot_id}
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, truncated


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "drugs"
    if mode not in {"drugs", "cytokines", "combos"}:
        raise SystemExit(f"Unknown screen mode {mode!r}. Use drugs, cytokines, or combos.")

    controls = load_local_controls(CONTROLS)
    score_genes = load_genes(GENES_CSV)
    immune_weights = load_signed_genes(IMMUNE_CSV)
    arrest_weights = load_signed_genes(ARREST_CSV)
    apoptosis_weights = load_signed_genes(APOPTOSIS_CSV)
    escape_weights = load_signed_genes(ESCAPE_CSV)
    weight_sets = [immune_weights, arrest_weights, apoptosis_weights, escape_weights]

    if mode == "cytokines":
        cyt_path = resolve_path(sys.argv[2]) if len(sys.argv) > 2 else CYTOKINES_CSV
        cytokines = load_cytokines(cyt_path)
        kg_sentences = load_hf_json("kg_sentences.json")
        perturbations = [
            (name, gene, "", cytokine_text(gene, kg_sentences))
            for name, gene in cytokines
        ]
        perturbations.append(("DMSO", "CS(=O)C", 5.0, drug_text("DMSO", "CS(=O)C", 5.0)))
        screen_label = f"{len(cytokines)} cytokines from {cyt_path.name} plus DMSO"
    elif mode == "combos":
        combo_path = resolve_path(sys.argv[2]) if len(sys.argv) > 2 else COMBOS_CSV
        combos = load_combos(combo_path)
        perturbations = []
        for label, parts in combos:
            smiles = " . ".join(s for _, s, _ in parts)
            concs = {c for _, _, c in parts}
            conc = next(iter(concs)) if len(concs) == 1 else "+".join(str(c) for _, _, c in parts)
            perturbations.append((label, smiles, conc, combo_text(parts)))
        screen_label = f"{len(combos)} conditions from {combo_path.name}"
    else:
        drugs_path = resolve_path(sys.argv[2]) if len(sys.argv) > 2 else DRUGS_CSV
        drugs = load_drugs(drugs_path)
        perturbations = [
            (name, smiles, conc, drug_text(name, smiles, conc))
            for name, smiles, conc in drugs
        ]
        screen_label = f"{len(drugs)} compounds from {drugs_path.name}"

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print("Loading model and decoder...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", dtype=torch.bfloat16
    ).eval()
    tahoe_decoder, tahoe_mean_deltas = load_decoder("tahoe")

    run_id = datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S")
    total_cells = len(controls["cells"])
    cell_indices = list(range(min(N_CELLS, total_cells) if N_CELLS > 0 else total_cells))

    print(
        f"\nScreening {screen_label} "
        f"on {controls['cell_line']} ({controls['mutation']}) controls={CONTROLS.name} "
        f"cells={cell_indices}, max_new_tokens={MAX_NEW_TOKENS}, top_k={TOP_K_SCORE}, seed={SEED}\n"
        f"Panels: {len(score_genes)} core MAPK ({GENES_CSV.name}), "
        f"{len(immune_weights)} immune ({IMMUNE_CSV.name}), "
        f"{len(arrest_weights)} arrest ({ARREST_CSV.name}), "
        f"{len(apoptosis_weights)} apoptosis ({APOPTOSIS_CSV.name}), "
        f"{len(escape_weights)} escape/diff ({ESCAPE_CSV.name})\n"
    )

    all_results = []
    pooled_ctrl = []
    pooled_base = []
    pooled_pred = {}
    gene_names_ref = None
    for cell_idx in cell_indices:
        print(f"=== Cell {cell_idx} ===")
        genes, ctrl_expr, baseline = load_control_cell(controls, cell_idx, tahoe_mean_deltas)
        gene_names_ref = genes
        pooled_ctrl.append(np.expm1(ctrl_expr))
        pooled_base.append(np.expm1(baseline))

        for name, smiles, conc, perturbation in perturbations:
            prompt = build_prompt(perturbation, genes, ctrl_expr, baseline)
            response, truncated = generate(model, tokenizer, prompt, max_new_tokens=MAX_NEW_TOKENS)
            res = parse_and_score(
                response, genes, ctrl_expr, baseline, tahoe_decoder,
                score_genes, weight_sets, top_k=TOP_K_SCORE,
            )
            pooled_pred.setdefault((name, conc), []).append(np.expm1(res["predicted_expr"]))
            immune_sym, immune_calls = res["signed_sym"][0]
            arrest_sym, arrest_calls = res["signed_sym"][1]
            apop_sym, apop_calls = res["signed_sym"][2]
            escape_sym, escape_calls = res["signed_sym"][3]
            immune_lfc, arrest_lfc, apop_lfc, escape_lfc = res["signed_lfc"]

            all_results.append((
                res["mapk_mean_lfc"], res["mapk_sym"], immune_lfc, arrest_lfc,
                apop_lfc, escape_lfc, cell_idx, name, conc, res["mapk_calls"],
            ))
            append_result(RESULTS_CSV, {
                "run_id": run_id,
                "dataset": f"tahoe-{controls['cell_line']}",
                "controls_file": CONTROLS.name,
                "cell_idx": cell_idx,
                "name": name,
                "smiles": smiles,
                "concentration_uM": conc,
                "max_new_tokens": MAX_NEW_TOKENS,
                "truncated": int(truncated),
                "n_up": res["n_up"],
                "n_down": res["n_down"],
                "n_contradictions": len(res["contradictions"]),
                "mapk_mean_lfc": f"{res['mapk_mean_lfc']:.5f}",
                "dusp6_lfc": f"{res['dusp6_lfc']:.5f}",
                "spry4_lfc": f"{res['spry4_lfc']:.5f}",
                "immune_mean_lfc": f"{immune_lfc:.5f}",
                "arrest_mean_lfc": f"{arrest_lfc:.5f}",
                "apoptosis_mean_lfc": f"{apop_lfc:.5f}",
                "escape_mean_lfc": f"{escape_lfc:.5f}",
                "mapk_sym_score": res["mapk_sym"],
                "immune_sym_score": immune_sym,
                "arrest_sym_score": arrest_sym,
                "apoptosis_sym_score": apop_sym,
                "escape_sym_score": escape_sym,
                "genes_up": " ".join(res["top_up"]),
                "genes_down": " ".join(res["top_down"]),
                "response": response,
            })
            print(
                f"  {name}: MAPK_LFC {res['mapk_mean_lfc']:+.4f} (sym {res['mapk_sym']}), "
                f"DUSP6 {res['dusp6_lfc']:+.4f}, SPRY4 {res['spry4_lfc']:+.4f}, "
                f"imm {immune_lfc:+.4f}, arr {arrest_lfc:+.4f}, apo {apop_lfc:+.4f}, esc {escape_lfc:+.4f} "
                f"[up={res['n_up']} dn={res['n_down']} contra={len(res['contradictions'])} trunc={int(truncated)}]"
            )
            if res["mapk_calls"]:
                print(f"    MAPK: {', '.join(res['mapk_calls'])}")

    # Lower (more negative) MAPK_mean_lfc means stronger predicted ERK shutdown
    all_results.sort(key=lambda x: x[0])
    print("\n=== Strongest predicted ERK shutdown (most negative MAPK_mean_lfc) ===")
    for mapk_lfc, mapk_sym, imm, arr, apo, esc, cell_idx, name, conc, mapk_calls in all_results[:20]:
        print(
            f"Cell {cell_idx} | {name} ({dose_label(conc)}) | MAPK_LFC {mapk_lfc:+.4f} (sym {mapk_sym}), "
            f"imm {imm:+.4f}, arr {arr:+.4f}, apo {apo:+.4f}, esc {esc:+.4f}"
        )
        if mapk_calls:
            print(f"  {', '.join(mapk_calls)}")

    if gene_names_ref and pooled_ctrl:
        g2i = {g: i for i, g in enumerate(gene_names_ref)}
        core_idxs = [g2i[g] for g in sorted(score_genes) if g in g2i]
        ctrl_mean = np.mean(pooled_ctrl, axis=0)
        base_mean = np.mean(pooled_base, axis=0)
        eps = 1e-6
        base_log2 = float(np.mean(np.log2((base_mean[core_idxs] + eps) / (ctrl_mean[core_idxs] + eps))))
        print(f"\n=== Pooled pseudobulk ERK log2FC across {len(pooled_ctrl)} control pools (mean-shift baseline = {base_log2:+.3f}) ===")
        summary_rows = []
        for (name, conc), mats in pooled_pred.items():
            pred_mean = np.mean(mats, axis=0)
            erk_l2 = float(np.mean(np.log2((pred_mean[core_idxs] + eps) / (ctrl_mean[core_idxs] + eps))))
            d6 = float(np.log2((pred_mean[g2i["DUSP6"]] + eps) / (ctrl_mean[g2i["DUSP6"]] + eps))) if "DUSP6" in g2i else 0.0
            s4 = float(np.log2((pred_mean[g2i["SPRY4"]] + eps) / (ctrl_mean[g2i["SPRY4"]] + eps))) if "SPRY4" in g2i else 0.0
            summary_rows.append((erk_l2, d6, s4, name, conc))
        for erk_l2, d6, s4, name, conc in sorted(summary_rows):
            print(f"  {name:22} ({dose_label(conc):>7}) | ERK_log2FC {erk_l2:+.3f} (net vs mean-shift {erk_l2 - base_log2:+.3f}) | DUSP6 {d6:+.2f} | SPRY4 {s4:+.2f}")

    print(f"\nAppended {len(all_results)} rows to {RESULTS_CSV.name}")


if __name__ == "__main__":
    main()
