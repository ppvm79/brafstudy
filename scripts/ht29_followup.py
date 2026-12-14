"""After the HT-29 5.0 uM pass exits, keep the drugs that moved MAPK and start the lower doses.

A drug is kept when all 10 cells are scored at 5.0 uM and all three of these hold:
the mean MAPK score is at least 2.0 and at least 1.5 above this run's DMSO,
at least 7 of 10 tests are positive, and DUSP6, SPRY2, or SPRY4 is down in
at least 3 of 10 tests. DMSO is added at 0.05 and 0.5 uM as the vehicle.
"""
import csv
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results.csv"
ALL_DRUGS = ROOT / "drugs_all.csv"
ACTIVE = ROOT / "drugs.csv"
STATUS = ROOT / "ht29_followup.txt"
RUN_ID = "2026-12-05T17:13:23"
PID = 2421706
FOCUS = {"DUSP6", "SPRY2", "SPRY4"}
PYTHON = "/home/faverfi/cellgemma-env/bin/python"
TMUX_TARGET = "braf"


def wait_for_exit():
    while os.path.exists(f"/proc/{PID}"):
        time.sleep(30)
    time.sleep(8)


def load_rows():
    rows = []
    with RESULTS.open() as handle:
        for row in csv.DictReader(handle):
            if row["run_id"] != RUN_ID or row["score"] == "":
                continue
            if abs(float(row["concentration_uM"]) - 5.0) > 1e-9:
                continue
            rows.append(row)
    return rows


def focus_calls(rows):
    count = 0
    for row in rows:
        downs = set()
        for token in row["response"].split():
            if token.startswith("-"):
                downs.add(token[1:].upper())
        if downs & FOCUS:
            count += 1
    return count


def smiles_for(names):
    found = {}
    with ALL_DRUGS.open() as handle:
        for row in csv.DictReader(
            line for line in handle if line.strip() and not line.lstrip().startswith("#")
        ):
            if row["name"] in names and row["name"] not in found:
                found[row["name"]] = row["smiles"]
    missing = sorted(names - set(found))
    if missing:
        raise SystemExit(f"missing SMILES for {', '.join(missing)}")
    return found


def choose(rows):
    by_name = defaultdict(list)
    for row in rows:
        by_name[row["name"]].append(row)
    if "DMSO" not in by_name or len(by_name["DMSO"]) < 10:
        return None, "DMSO does not have 10 scored cells at 5.0 uM."
    dmso = by_name["DMSO"]
    dmso_mean = sum(float(row["score"]) for row in dmso) / len(dmso)
    cutoff = max(2.0, dmso_mean + 1.5)
    kept = []
    for name, group in by_name.items():
        if name == "DMSO" or len(group) < 10:
            continue
        mean = sum(float(row["score"]) for row in group) / len(group)
        positive = sum(float(row["score"]) > 0 for row in group)
        focus = focus_calls(group)
        if mean >= cutoff and positive >= 7 and focus >= 3:
            kept.append((mean, positive, focus, name))
    kept.sort(key=lambda item: -item[0])
    return (dmso_mean, cutoff, kept), None


def write_drugs(kept):
    names = [name for _, _, _, name in kept] + ["DMSO"]
    smiles = smiles_for(set(names))
    lines = [
        "# HT-29 drugs that cleared the 5.0 uM MAPK cutoff, plus DMSO.",
        "# Kept when the 10-cell mean was at least 2.0 and at least 1.5 above this run's DMSO,",
        "# at least 7 of 10 tests were positive, and DUSP6, SPRY2, or SPRY4 was down in at least 3 of 10.",
        "# Doses are 0.05 and 0.5 uM. The 5.0 uM results are already in results.csv.",
        "name,smiles,concentration_uM",
    ]
    for name in names:
        for dose in ("0.05", "0.5"):
            lines.append(f"{name},{smiles[name]},{dose}")
    ACTIVE.write_text("\n".join(lines) + "\n")


def write_status(text):
    STATUS.write_text(text)
    print(text, flush=True)


def pane_is_shell():
    command = subprocess.check_output(
        ["tmux", "list-panes", "-t", TMUX_TARGET, "-F", "#{pane_current_command}"],
        text=True,
    ).strip().splitlines()
    return command and command[0] in {"bash", "sh", "zsh"}


def main():
    write_status(
        f"Waiting for the HT-29 5.0 uM pass (pid {PID}, run {RUN_ID}) to exit.\n"
    )
    wait_for_exit()
    rows = load_rows()
    expected = 2860
    if len(rows) < expected:
        write_status(
            f"The 5.0 uM pass stopped at {len(rows)} of {expected} rows. "
            "The lower-dose run was not started.\n"
        )
        return
    chosen, error = choose(rows)
    if error:
        write_status(error + "\n")
        return
    dmso_mean, cutoff, kept = chosen
    if not kept:
        write_status(
            f"DMSO at 5.0 uM had MAPK mean {dmso_mean:.2f}. Cutoff {cutoff:.2f}. "
            "No drug cleared it. The lower-dose run was not started.\n"
        )
        return
    write_drugs(kept)
    lines = [
        f"HT-29 5.0 uM pass {RUN_ID}",
        f"DMSO MAPK mean {dmso_mean:.2f}. Cutoff {cutoff:.2f}.",
        "A drug needed that mean, 7 of 10 tests positive, and DUSP6, SPRY2, or SPRY4 down in at least 3 of 10.",
        "",
    ]
    for mean, positive, focus, name in kept:
        lines.append(f"{name}  mean {mean:.2f}  positive {positive}/10  focus {focus}/10")
    lines.append("")
    lines.append(f"{len(kept)} drugs plus DMSO, at 0.05 and 0.5 uM, written to drugs.csv.")
    write_status("\n".join(lines) + "\n")
    for _ in range(40):
        if pane_is_shell():
            break
        time.sleep(3)
    else:
        write_status("The tmux pane did not return to a shell. The lower-dose run was not started.\n")
        return
    subprocess.run(
        ["tmux", "send-keys", "-t", TMUX_TARGET, f"{PYTHON} -u brafscreen.py", "C-m"],
        check=True,
    )
    print("Started brafscreen.py in tmux.", flush=True)


if __name__ == "__main__":
    main()
