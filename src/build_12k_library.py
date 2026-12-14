#!/usr/bin/env python3
"""
Build a clean, deduplicated ~12,000+ clinical-stage & FDA-approved small-molecule library
strictly standardized to RDKit canonical aromatic isomeric SMILES (kekuleSmiles=False)
with counterion-aware salt stripping, excipient/inorganic filtering, and metadata merge:
  1) ChEMBL REST API: all Small molecules with max_phase >= 0.5 (~12,759 clinical/FDA drugs)
  2) Broad Drug Repurposing Hub (20200324): 6,799 curated drugs + MOA + targets + clinical phase
  3) Local curated BRAF V600E / next-gen / verified / Tahoe benchmark drugs
  4) PharmacoDB 6-line BRAF V600E MSS real viability (AAC) cross-annotation

Output:
  /home/faverfi/brafstudy/drugs_12k_clinical_rdkit.csv
"""
import csv
import json
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

BASE = Path(__file__).resolve().parent.parent
OUT_CSV = BASE / "data" / "libraries" / "drugs_12k_clinical_rdkit.csv"
CACHE_DIR = BASE / "data" / "reference" / "library_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Counterions & pure excipients (uncharged canonical SMILES) to exclude when stripping salts
COUNTERION_SMILES_RAW = [
    # Inorganic / simple ions
    "Cl", "Br", "I", "F", "[Na]", "[K]", "[Li]", "[Ca]", "[Mg]", "[Zn]", "[Al]", "[Fe]", "[Ag]",
    "O", "N", "[NH4+]", "O=S(=O)(O)O", "O=P(O)(O)O", "O=C(O)O", "O=[N+]([O-])O", "O=Cl(=O)(=O)O",
    # Organic acid/base counterions (including large ones like pamoic, tartaric, citric, meglumine, gluconic, mucic)
    "CC(=O)O", "O=CO", "CC(=O)CC(=O)O", "O=C(O)C(=O)O", "O=C(O)CC(=O)O", "O=C(O)CCC(=O)O",
    "O=C(O)/C=C/C(=O)O", "O=C(O)/C=C\\C(=O)O", "O=C(O)C(O)C(O)C(=O)O", "O=C(O)CC(O)(C(=O)O)CC(=O)O",
    "O=C(O)C(O)CC(=O)O", "CC(O)C(=O)O", "CS(=O)(=O)O", "CCS(=O)(=O)O", "O=S(=O)(O)c1ccccc1",
    "Cc1ccc(S(=O)(=O)O)cc1", "O=C(O)c1ccccc1", "O=C(O)c1ccccc1O", "O=C(O)C(O)C(O)C(O)C(O)CO",
    "O=C(O)C(O)C(O)C(O)C(O)C(=O)O", "CNC[C@H](O)[C@@H](O)[C@H](O)[C@H](O)CO", "CNCC(O)C(O)C(O)C(O)CO",
    "O=C(O)c1cc2ccccc2c(Cc2c(O)c(C(=O)O)cc3ccccc23)c1O",  # pamoic acid
    "O=S(=O)(O)CC(=O)O", "NCCO", "OCCNCCO", "OCCN(CCO)CCO", "C1CNCCN1", "C(C(CO)(CO)CO)N",
    "NC(CO)(CO)CO", "C[N+](C)(C)CCO", "NCC(=O)O", "NCCCC[C@H](N)C(=O)O", "NC(=N)NCCC[C@H](N)C(=O)O",
    "CC(C)(C)N", "CCNCC", "CCN(CC)CC", "C1CCNCC1", "O=C(O)C(F)(F)F", "CS(=O)C", "CCO", "CO",
    "CC(=O)C", "CC#N", "C1CCOC1", "CC1(C)[C@@H]2CC[C@@]1(CS(=O)(=O)O)C(=O)C2",
    "O=S(=O)(O)c1ccc2ccccc2c1", "O=S(=O)(O)c1ccc2cc(S(=O)(=O)O)ccc2c1",
    "O=C(O)CCCCC(=O)O", "O=C(O)CCCC(=O)O", "CCCCCCCCCCCC(=O)O", "CCCCCCCCCCCCCCCC(=O)O",
    "O=C(O)c1cc(O)cc(O)c1", "O=S(=O)(O)CCCS(=O)(=O)O", "O=S(=O)(O)CCS(=O)(=O)O",
    "NCCN", "NCC(O)CO", "O=C(O)c1ccc(O)cc1",
]

EXCLUDED_EXCIPIENT_NAMES = {
    "meglumine", "citric acid", "tartaric acid", "pamoic acid", "maleic acid", "fumaric acid",
    "succinic acid", "malic acid", "lactic acid", "acetic acid", "gluconic acid", "mucic acid",
    "methanesulfonic acid", "benzenesulfonic acid", "p-toluenesulfonic acid", "tromethamine",
    "ethanolamine", "diethanolamine", "triethanolamine", "ethylenediamine", "piperazine",
    "dimethyl sulfoxide", "dmso", "water", "ethanol", "methanol", "acetone", "glycerol",
    "propylene glycol", "polyethylene glycol", "mannitol", "sorbitol", "sucrose", "lactose",
    "glucose", "dextrose", "sodium chloride", "potassium chloride", "calcium chloride",
    "magnesium sulfate", "sodium bicarbonate", "benzoic acid", "benzyl alcohol",
}

UNCHARGER = rdMolStandardize.Uncharger()


def _canon(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        m = UNCHARGER.uncharge(m)
    except Exception:
        pass
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=False, kekuleSmiles=False)


COUNTERION_SET = {c for s in COUNTERION_SMILES_RAW if (c := _canon(s)) is not None}


def standardize_smiles(raw_smi):
    """
    Counterion-aware salt stripping + RDKit canonical aromatic isomeric SMILES.
    Returns (canon_smiles, mw, heavy_atoms) or (None, 0, 0) if invalid/inorganic/excipient.
    """
    if not raw_smi or not isinstance(raw_smi, str):
        return None, 0.0, 0
    raw_smi = raw_smi.strip()
    if not raw_smi or raw_smi.lower() in ("nan", "none", "null", ""):
        return None, 0.0, 0
    mol = Chem.MolFromSmiles(raw_smi)
    if mol is None:
        return None, 0.0, 0

    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    candidates = []
    for f in frags:
        # Must contain at least one carbon (organic)
        if not any(a.GetAtomicNum() == 6 for a in f.GetAtoms()):
            continue
        try:
            f_uncharged = UNCHARGER.uncharge(f)
        except Exception:
            f_uncharged = f
        flat_key = Chem.MolToSmiles(f_uncharged, canonical=True, isomericSmiles=False, kekuleSmiles=False)
        if flat_key in COUNTERION_SET:
            continue
        ha = f.GetNumHeavyAtoms()
        mw = Descriptors.MolWt(f)
        candidates.append((ha, mw, f))

    if not candidates:
        return None, 0.0, 0

    # Pick largest organic parent by heavy atoms, tie-break by MW
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    ha, mw, best = candidates[0]
    if mw < 150.0 or mw > 1600.0 or ha < 10:
        return None, 0.0, 0

    # Keep stereochemistry, strictly RDKit canonical aromatic SMILES (kekuleSmiles=False)
    try:
        Chem.SanitizeMol(best)
    except Exception:
        return None, 0.0, 0
    canon_iso = Chem.MolToSmiles(best, canonical=True, isomericSmiles=True, kekuleSmiles=False)
    if "." in canon_iso:
        return None, 0.0, 0
    return canon_iso, round(mw, 1), ha


def fetch_url(url, dest_path, force=False):
    if dest_path.exists() and dest_path.stat().st_size > 1000 and not force:
        return dest_path
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    dest_path.write_bytes(data)
    return dest_path


def fetch_chembl_clinical():
    cache_file = CACHE_DIR / "chembl_clinical_small_molecules.jsonl"
    if cache_file.exists() and cache_file.stat().st_size > 500_000:
        print(f"Loading cached ChEMBL data from {cache_file}...")
        rows = [json.loads(line) for line in cache_file.open("r", encoding="utf-8")]
        print(f"  Loaded {len(rows)} ChEMBL records from cache.")
        return rows

    print("Downloading ChEMBL Phase 1-4 / FDA small molecules (max_phase >= 0.5)...")
    rows = []
    limit = 1000
    offset = 0
    total = None
    t0 = time.time()
    with cache_file.open("w", encoding="utf-8") as out:
        while True:
            url = (
                f"https://www.ebi.ac.uk/chembl/api/data/molecule.json"
                f"?max_phase__gte=0.5&molecule_type=Small+molecule&limit={limit}&offset={offset}"
            )
            for attempt in range(4):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        data = json.loads(r.read().decode("utf-8"))
                    break
                except Exception as e:
                    if attempt == 3:
                        raise
                    print(f"  Retry {attempt+1} at offset {offset}: {e}")
                    time.sleep(2 * (attempt + 1))

            if total is None:
                total = data["page_meta"]["total_count"]
            mols = data.get("molecules", [])
            if not mols:
                break
            for m in mols:
                structs = m.get("molecule_structures") or {}
                smi = structs.get("canonical_smiles") or ""
                if not smi:
                    continue
                rec = {
                    "chembl_id": m.get("molecule_chembl_id") or "",
                    "name": m.get("pref_name") or m.get("molecule_chembl_id") or "",
                    "max_phase": m.get("max_phase"),
                    "first_approval": m.get("first_approval"),
                    "oral": bool(m.get("oral")),
                    "withdrawn": bool(m.get("withdrawn_flag")),
                    "smiles": smi,
                }
                rows.append(rec)
                out.write(json.dumps(rec) + "\n")
            offset += len(mols)
            print(f"  ChEMBL progress: {offset}/{total} ({len(rows)} with SMILES) [{time.time()-t0:.1f}s]")
            if not data["page_meta"].get("next"):
                break
    return rows


def fetch_broad_hub():
    drugs_f = fetch_url(
        "https://s3.amazonaws.com/data.clue.io/repurposing/downloads/repurposing_drugs_20200324.txt",
        CACHE_DIR / "broad_repurposing_drugs.txt",
    )
    samples_f = fetch_url(
        "https://s3.amazonaws.com/data.clue.io/repurposing/downloads/repurposing_samples_20200324.txt",
        CACHE_DIR / "broad_repurposing_samples.txt",
    )
    meta = {}
    with drugs_f.open("r", encoding="utf-8", errors="ignore") as f:
        lines = [l for l in f if not l.startswith("!")]
    for row in csv.DictReader(lines, delimiter="\t"):
        name = (row.get("pert_iname") or "").strip()
        if name:
            meta[name.lower()] = {
                "name": name,
                "clinical_phase": (row.get("clinical_phase") or "").strip(),
                "moa": (row.get("moa") or "").strip(),
                "target": (row.get("target") or "").strip(),
                "disease_area": (row.get("disease_area") or "").strip(),
                "indication": (row.get("indication") or "").strip(),
            }

    samples = []
    with samples_f.open("r", encoding="utf-8", errors="ignore") as f:
        lines = [l for l in f if not l.startswith("!")]
    for row in csv.DictReader(lines, delimiter="\t"):
        name = (row.get("pert_iname") or "").strip()
        smi = (row.get("smiles") or "").strip()
        if not name or not smi:
            continue
        m = meta.get(name.lower(), {"name": name, "clinical_phase": "", "moa": "", "target": "", "disease_area": "", "indication": ""})
        samples.append({**m, "smiles": smi})
    print(f"Loaded Broad Repurposing Hub: {len(meta)} drugs, {len(samples)} sample SMILES.")
    return meta, samples


def load_pharmacodb_summary():
    """Map lowercase drug name -> (mean_aac_6line, ht29_aac, n_lines)."""
    pdb_file = BASE / "data" / "reference" / "braf_mss_viability_pharmacodb.csv"
    if not pdb_file.exists():
        return {}
    by_drug_line = defaultdict(lambda: defaultdict(list))
    with pdb_file.open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            d = (row.get("compound") or row.get("drug") or "").strip().lower()
            cl = (row.get("cell_line") or "").strip().upper()
            aac_s = row.get("AAC") or row.get("aac") or ""
            if not d or not aac_s:
                continue
            try:
                aac = float(aac_s)
            except ValueError:
                continue
            by_drug_line[d][cl].append(aac)
    out = {}
    for d, lmap in by_drug_line.items():
        line_means = {cl: sum(vs) / len(vs) for cl, vs in lmap.items()}
        ht29 = line_means.get("HT-29")
        mean_all = sum(line_means.values()) / len(line_means)
        out[d] = (round(mean_all, 3), round(ht29, 3) if ht29 is not None else "", len(line_means))
    print(f"Loaded PharmacoDB 6-line BRAF V600E MSS viability for {len(out)} drugs.")
    return out


def main():
    chembl_rows = fetch_chembl_clinical()
    broad_meta, broad_samples = fetch_broad_hub()
    pdb_map = load_pharmacodb_summary()

    # Master dictionary keyed by RDKit canonical aromatic isomeric SMILES
    master = {}  # canon_smiles -> dict

    def register(name, raw_smi, source, phase="", moa="", target="", disease_area="", chembl_id="", oral="", priority=0):
        clean_name = (name or "").strip()
        if not clean_name or clean_name.lower() in EXCLUDED_EXCIPIENT_NAMES:
            return
        canon, mw, ha = standardize_smiles(raw_smi)
        if not canon:
            return
        # Also pull Broad MOA/target if name matches
        bm = broad_meta.get(clean_name.lower())
        if bm:
            moa = moa or bm["moa"]
            target = target or bm["target"]
            disease_area = disease_area or bm["disease_area"]
            phase = phase or bm["clinical_phase"]

        if canon not in master:
            master[canon] = {
                "name": clean_name,
                "smiles": canon,
                "concentration_uM": "5.0",
                "mw": mw,
                "heavy_atoms": ha,
                "source": source,
                "clinical_phase": str(phase),
                "moa": moa,
                "target": target,
                "disease_area": disease_area,
                "chembl_id": chembl_id,
                "oral": oral,
                "_prio": priority,
            }
        else:
            rec = master[canon]
            # Upgrade name if new entry has higher priority (e.g. curated local name > Broad > ChEMBL pref_name > CHEMBL id)
            if priority > rec["_prio"] and not clean_name.startswith("CHEMBL"):
                rec["name"] = clean_name
                rec["_prio"] = priority
            elif rec["name"].startswith("CHEMBL") and not clean_name.startswith("CHEMBL"):
                rec["name"] = clean_name
            if source not in rec["source"]:
                rec["source"] = rec["source"] + "+" + source
            if not rec["moa"] and moa:
                rec["moa"] = moa
            if not rec["target"] and target:
                rec["target"] = target
            if not rec["disease_area"] and disease_area:
                rec["disease_area"] = disease_area
            if not rec["chembl_id"] and chembl_id:
                rec["chembl_id"] = chembl_id
            if not rec["clinical_phase"] and phase:
                rec["clinical_phase"] = str(phase)
            if not rec["oral"] and oral:
                rec["oral"] = oral

    # 1) Highest priority: our local curated BRAF / next-gen / benchmark / verified lists
    local_files = [
        ("drugs_nextgen_backup_rdkit.csv", "local_nextgen", 10),
        ("drugs_benchmark_v2_rdkit46.csv", "local_tahoe46", 9),
        ("drugs_hcq_rdkit.csv", "local_hcq", 9),
        ("drugs_verified.csv", "local_verified", 8),
    ]
    for fname, src, prio in local_files:
        p = BASE / "data" / "libraries" / fname
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                nm = row.get("name") or row.get("drug") or ""
                sm = row.get("smiles") or ""
                register(nm, sm, src, priority=prio)

    # 2) Broad Drug Repurposing Hub (all clinical + curated tool compounds with MOA/targets)
    for s in broad_samples:
        # Include all clinical drugs AND preclinical tool compounds with annotated MOA/target
        phase = s["clinical_phase"]
        is_clinical = any(k in phase.lower() for k in ("launched", "phase 1", "phase 2", "phase 3", "withdrawn"))
        prio = 6 if is_clinical else 4
        register(
            s["name"], s["smiles"], "broad_hub",
            phase=phase, moa=s["moa"], target=s["target"], disease_area=s["disease_area"],
            priority=prio,
        )

    # 3) ChEMBL Phase 1-4 & FDA-approved small molecules
    for c in chembl_rows:
        if c.get("withdrawn"):
            phase_s = f"Withdrawn (P{c['max_phase']})"
        elif c["max_phase"] == 4 or c["max_phase"] == 4.0:
            yr = f" ({c['first_approval']})" if c.get("first_approval") else ""
            phase_s = f"Approved{yr}"
        else:
            phase_s = f"Phase {c['max_phase']}"
        nm = c["name"]
        prio = 7 if (nm and not nm.startswith("CHEMBL")) else 2
        register(
            nm, c["smiles"], "chembl",
            phase=phase_s, chembl_id=c["chembl_id"],
            oral="Yes" if c["oral"] else "", priority=prio,
        )

    # Sort deterministically: local curated first, then Approved/Launched, then Phase 3 -> 2 -> 1 -> Preclinical
    def sort_key(r):
        ph = r["clinical_phase"].lower()
        if "local_" in r["source"]:
            tier = 0
        elif "approved" in ph or "launched" in ph:
            tier = 1
        elif "phase 3" in ph or "phase 3.0" in ph:
            tier = 2
        elif "phase 2" in ph or "phase 2.0" in ph:
            tier = 3
        elif "phase 1" in ph or "phase 1.0" in ph or "0.5" in ph:
            tier = 4
        else:
            tier = 5
        return (tier, r["name"].lower())

    rows_out = sorted(master.values(), key=sort_key)

    # Deduplicate display names (append ChEMBL ID or index if stereoisomer shares same name)
    seen_names = defaultdict(int)
    for r in rows_out:
        k = r["name"].lower()
        seen_names[k] += 1
        if seen_names[k] > 1:
            suffix = r["chembl_id"] if r["chembl_id"] else f"iso{seen_names[k]}"
            r["name"] = f"{r['name']} [{suffix}]"

        # Attach PharmacoDB real BRAF V600E MSS viability if present
        base_nm = r["name"].split(" [")[0].lower()
        pdb = pdb_map.get(base_nm)
        if pdb:
            r["pdb_6line_aac"], r["pdb_ht29_aac"], r["pdb_n_lines"] = pdb
        else:
            r["pdb_6line_aac"], r["pdb_ht29_aac"], r["pdb_n_lines"] = "", "", ""

    fields = [
        "name", "smiles", "concentration_uM", "mw", "heavy_atoms",
        "clinical_phase", "moa", "target", "disease_area", "oral",
        "chembl_id", "source", "pdb_6line_aac", "pdb_ht29_aac", "pdb_n_lines",
    ]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows_out:
            w.writerow({k: r.get(k, "") for k in fields})

    # Summary stats
    n_approved = sum(1 for r in rows_out if any(x in r["clinical_phase"].lower() for x in ("approved", "launched")))
    n_clinical = sum(1 for r in rows_out if "phase" in r["clinical_phase"].lower())
    n_moa = sum(1 for r in rows_out if r["moa"])
    n_pdb = sum(1 for r in rows_out if r["pdb_6line_aac"] != "")
    print(f"\n=== BUILT {OUT_CSV} ===")
    print(f"  Total unique clean RDKit molecules : {len(rows_out):,}")
    print(f"  FDA Approved / Launched            : {n_approved:,}")
    print(f"  Clinical Trial (Phase 1-3)         : {n_clinical:,}")
    print(f"  With Broad MOA/target annotation   : {n_moa:,}")
    print(f"  With PharmacoDB BRAF-MSS viability : {n_pdb:,}")
    print(f"  Zero multi-fragment salts check    : {sum(1 for r in rows_out if '.' in r['smiles'])}")


if __name__ == "__main__":
    main()
