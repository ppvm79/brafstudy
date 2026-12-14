#!/usr/bin/env python3
"""
Build:
  1) stage1b_top250.csv : Top ~250 high-value candidates from fast14k_ht29_n1.csv
     (filtering out obvious tri-iodinated X-ray contrast dyes) for n=5 & --name-blind verification.
  2) stage1c_combo_matrix.csv : ~360 non-SOC 2-drug backup combinations pairing 9 core anchors
     against ~40 diverse clinical/FDA partners (including newly discovered 13,890-drug stars).
"""
import csv
from pathlib import Path
from rdkit import Chem

BASE = Path(__file__).resolve().parent.parent
LIB_DIR = BASE / "data" / "libraries"
SCR_DIR = BASE / "results" / "screens"

# Load SMILES + metadata lookup from drugs_12k_clinical_rdkit.csv
lib = {}
lib_lower = {}
with (LIB_DIR / "drugs_12k_clinical_rdkit.csv").open("r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        lib[r["name"]] = r
        lib_lower[r["name"].lower()] = r
        base_nm = r["name"].split(" [")[0].lower()
        if base_nm not in lib_lower:
            lib_lower[base_nm] = r

# Also load local next-gen / verified CSVs (filtering '#' comment lines)
for fname in ("drugs_nextgen_backup_rdkit.csv", "drugs_benchmark_v2_rdkit46.csv", "drugs_hcq_rdkit.csv"):
    p = LIB_DIR / fname
    if p.exists():
        with p.open("r", encoding="utf-8") as f:
            lines = [l for l in f if l.strip() and not l.lstrip().startswith("#")]
        for r in csv.DictReader(lines):
            nm = (r.get("name") or r.get("drug") or "").strip()
            smi = (r.get("smiles") or "").strip()
            if nm and smi and nm.lower() not in lib_lower:
                rec = {
                    "name": nm,
                    "smiles": smi,
                    "concentration_uM": "5.0",
                    "clinical_phase": "Local curated",
                    "moa": "",
                    "target": "",
                    "disease_area": "",
                    "oral": "",
                    "pdb_6line_aac": "",
                    "pdb_ht29_aac": "",
                }
                lib[nm] = rec
                lib_lower[nm.lower()] = rec

# Helpful aliases for ChEMBL names
for alias, target_nm in [
    ("defactinib", "defactinib hydrochloride"),
    ("tno155", "batoprotafib"),
    ("daraxonrasib", "rmc-6236"),
    ("eras-007", "eras-007 (naporafenib?)"),
]:
    if alias not in lib_lower and target_nm in lib_lower:
        lib_lower[alias] = lib_lower[target_nm]

def is_iodinated_contrast(smi, name):
    """Filter out tri-iodinated benzene X-ray radiocontrast agents (3+ iodine atoms)."""
    nm = name.lower()
    if any(k in nm for k in ("diatrizoate", "ipodate", "metrizoate", "ioxotrizoic", "iosarcol", "iotroxic", "iohexol", "iopamidol", "ioversol", "iodixanol", "iopromide", "iothalamate")):
        return True
    m = Chem.MolFromSmiles(smi)
    if m is not None:
        n_iodine = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 53)
        if n_iodine >= 2:
            return True
    return False

# Load all 13,890 scores
scored = []
with (SCR_DIR / "fast14k_ht29_n1.csv").open("r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        for k in ("erk_rank", "erk_cent", "erbb3", "bclxl", "myc", "apo", "mt_frac"):
            r[k] = float(r[k])
        r["aac6"] = float(r["pdb_6line_aac"]) if r["pdb_6line_aac"] else -1.0
        r["aach"] = float(r["pdb_ht29_aac"]) if r["pdb_ht29_aac"] else -1.0
        smi = lib.get(r["name"], {}).get("smiles", "")
        r["smiles"] = smi
        r["is_contrast"] = is_iodinated_contrast(smi, r["name"])
        scored.append(r)

selected = {}
def add_row(r):
    nm = r["name"]
    if nm not in selected and r.get("smiles"):
        selected[nm] = r

# 1) Top 110 overall by RankERK (excluding radiocontrast dyes and MT > 8%)
for r in sorted([x for x in scored if not x["is_contrast"] and x["mt_frac"] <= 0.08], key=lambda x: x["erk_rank"])[:110]:
    add_row(r)

# 2) Top 45 FDA-approved / Launched (excluding radiocontrast dyes and MT > 8%)
for r in sorted([x for x in scored if not x["is_contrast"] and x["mt_frac"] <= 0.08 and any(w in x["clinical_phase"].lower() for w in ("approved", "launched"))], key=lambda x: x["erk_rank"])[:45]:
    add_row(r)

# 3) ALL triangulated hits: RankERK < -8.0 and real PharmacoDB killing >= 0.25
for r in sorted([x for x in scored if not x["is_contrast"] and x["erk_rank"] < -8.0 and (x["aac6"] >= 0.25 or x["aach"] >= 0.25)], key=lambda x: x["erk_rank"]):
    add_row(r)

# 4) Top 35 No-Escape Killers (RankERK < -10, ERBB3 < -2, BCLXL < -10, MT <= 6%)
for r in sorted([x for x in scored if not x["is_contrast"] and x["erk_rank"] < -10.0 and x["erbb3"] < -2.0 and x["bclxl"] < -10.0 and x["mt_frac"] <= 0.06], key=lambda x: x["erk_rank"])[:35]:
    add_row(r)

# 5) Force-include key reference & combo-partner drugs
force_names = [
    "RMC-6236", "Claturafenib", "Mosperafenib", "Avutometinib", "Elimusertib", "Ceralasertib",
    "ERAS-007", "ASTX029", "Ulixertinib", "Temuterkib", "Encorafenib", "Trametinib", "Binimetinib",
    "Cobimetinib", "Mirdametinib", "Tunlametinib", "Zapnometinib", "Belvarafenib", "Tovorafenib",
    "Napabucasin", "Fimepinostat", "BEBT-908", "Gedatolisib", "Bimiralisib", "Alpelisib", "Sapanisertib",
    "Venetoclax", "Navitoclax", "Pelcitoclax", "Rabusertib", "Prexasertib", "Adavosertib", "AZD-7648",
    "AMG-900", "Alisertib", "Palbociclib", "Abemaciclib", "Ixabepilone", "Afatinib", "Osimertinib",
    "Neratinib", "Capmatinib", "BMS-754807", "E-7090", "Defactinib", "VS-4718", "BI-3406", "TNO155",
    "Ganetespib", "Brequinar", "Panobinostat", "Belinostat", "Hydroxychloroquine", "Selinexor",
    "Theobromine", "7-Methylxanthine", "Zenosertib", "Naporafenib", "Lifirafenib", "Exarafenib",
]
for fn in force_names:
    rec = lib_lower.get(fn.lower())
    if rec and rec["name"] not in selected:
        selected[rec["name"]] = rec

s1b_fields = [
    "name", "smiles", "concentration_uM", "clinical_phase", "moa", "target",
    "disease_area", "oral", "pdb_6line_aac", "pdb_ht29_aac",
]
s1b_path = LIB_DIR / "stage1b_top250.csv"
with s1b_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=s1b_fields)
    w.writeheader()
    for nm, r in selected.items():
        base_rec = lib.get(nm, r)
        w.writerow({k: base_rec.get(k, "") or ("5.0" if k == "concentration_uM" else "") for k in s1b_fields})

print(f"Wrote {len(selected)} drugs to {s1b_path}")

# Now build Stage 1C: 2-drug non-SOC backup combination matrix
anchors_wanted = [
    "Claturafenib",
    "Mosperafenib",
    "RMC-6236",
    "Avutometinib",
    "ERAS-007",
    "Ulixertinib",
    "Trametinib",
    "Binimetinib",
    "Elimusertib",
]

partners_wanted = [
    # Dual PI3K/HDAC & PI3K/mTOR (14k stars!)
    "Fimepinostat", "BEBT-908", "Gedatolisib", "Bimiralisib", "Alpelisib", "Sapanisertib",
    # BCL-2 / BCL-XL
    "Venetoclax", "Navitoclax", "Pelcitoclax",
    # DDR: ATR / CHK1 / WEE1 / DNA-PK
    "Elimusertib", "Ceralasertib", "Rabusertib", "Prexasertib", "Adavosertib", "AZD-7648",
    # Mitotic / CDK / Aurora
    "AMG-900", "Alisertib", "Palbociclib", "Abemaciclib", "Ixabepilone",
    # RTK / Escape blockers (EGFR / HER3 / MET / IGF1R / FGFR / FAK)
    "Afatinib", "Osimertinib", "Neratinib", "Capmatinib", "BMS-754807", "E-7090", "Defactinib", "VS-4718",
    # Upstream RAS / SHP2 / SOS1 / MEK / RAF cross-pairs
    "RMC-6236", "BI-3406", "TNO155", "Avutometinib", "Belvarafenib", "Claturafenib", "Mosperafenib",
    # Proteostasis / Metabolic / Autophagy / Chromatin / Exportin / Control
    "Ganetespib", "Brequinar", "Panobinostat", "Belinostat", "Hydroxychloroquine", "Selinexor", "Theobromine",
]

def lookup(nm):
    r = lib_lower.get(nm.lower())
    if r and r.get("smiles"):
        return r["name"], r["smiles"]
    return None, None

anchors = []
for a in anchors_wanted:
    nm, smi = lookup(a)
    if nm:
        anchors.append((nm, smi))
    else:
        print(f"  WARN: anchor not found: {a}")

partners = []
for p in partners_wanted:
    nm, smi = lookup(p)
    if nm:
        partners.append((nm, smi))
    else:
        print(f"  WARN: partner not found: {p}")

seen_pairs = set()
combos = []
for an, asmi in anchors:
    for pn, psmi in partners:
        if an.lower() == pn.lower() or asmi == psmi:
            continue
        pair_key = tuple(sorted([asmi, psmi]))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        combos.append({
            "label": f"{an} + {pn}",
            "drug1": an,
            "smiles1": asmi,
            "conc1_uM": "5.0",
            "drug2": pn,
            "smiles2": psmi,
            "conc2_uM": "5.0",
        })

s1c_path = LIB_DIR / "stage1c_combo_matrix.csv"
with s1c_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["label", "drug1", "smiles1", "conc1_uM", "drug2", "smiles2", "conc2_uM"])
    w.writeheader()
    w.writerows(combos)

print(f"Wrote {len(combos)} unique 2-drug combinations ({len(anchors)} anchors x {len(partners)} partners) to {s1c_path}")
