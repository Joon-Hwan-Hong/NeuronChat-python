"""Build merged NeuronChat + CellChat interaction databases.

Reads:
  data/CellChatDB.human.rda
  src/neuronchat/data/interactionDB_human.json
  data/967LR_unique_genes.csv

Writes:
  src/neuronchat/data/cellchatDB_human.json
  src/neuronchat/data/merged_interactionDB_human.json
  src/neuronchat/data/merged_interactionDB_human_967LR.json

Requires: Rscript at RSCRIPT_PATH (see below).
"""

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
NEURONCHAT_DATA = PROJECT_ROOT / "src" / "neuronchat" / "data"
RSCRIPT_PATH = "/host/milan/tank/Joon/__external_programs/R-4.5.1-install/bin/Rscript"

# R snippet: load CellChatDB.human.rda, write interaction table columns to stdout as CSV
R_EXTRACT_CELLCHAT = r"""
args <- commandArgs(trailingOnly = TRUE)
rda_path <- args[1]

env <- new.env()
load(rda_path, envir = env)
int_df <- env$CellChatDB.human$interaction

# Select the columns we need
out <- data.frame(
    interaction_name   = int_df$interaction_name,
    ligand_symbol      = int_df$ligand.symbol,
    receptor_symbol    = int_df$receptor.symbol,
    annotation         = int_df$annotation,
    ligand_secreted_type = int_df$ligand.secreted_type,
    stringsAsFactors   = FALSE
)

# Write CSV to stdout
con <- stdout()
write.csv(out, con, row.names = FALSE)
"""


def extract_cellchat_csv(rda_path: Path) -> str:
    """Run R to extract CellChatDB interaction table as CSV string."""
    result = subprocess.run(
        [RSCRIPT_PATH, "-e", R_EXTRACT_CELLCHAT, str(rda_path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"R error:\n{result.stderr}", file=sys.stderr)
        sys.exit(1)
    return result.stdout


def split_genes(text: str) -> list[str]:
    """Split comma-separated gene symbols, trimming whitespace."""
    if not text or text.strip() == "":
        return []
    return [g.strip() for g in text.split(",") if g.strip()]


def cellchat_row_to_entry(row: dict) -> tuple[str, dict]:
    """Convert one CellChatDB CSV row to (name, NeuronChat-format dict)."""
    name = row["interaction_name"]
    ligs = split_genes(row["ligand_symbol"])
    recs = split_genes(row["receptor_symbol"])

    entry = {
        "lig_contributor": ligs,
        "receptor_subunit": recs,
        "lig_contributor_group": [1] * len(ligs),
        "lig_contributor_coeff": [1],
        "receptor_subunit_group": [1] * len(recs),
        "receptor_subunit_coeff": [1],
        "interaction_type": [row["annotation"]],
        "ligand_type": [row["ligand_secreted_type"]],
        "source": "CellChat",
    }
    return name, entry


def build_cellchat_db(rda_path: Path) -> dict:
    """Extract CellChatDB from .rda and convert to NeuronChat JSON format."""
    csv_text = extract_cellchat_csv(rda_path)
    reader = csv.DictReader(io.StringIO(csv_text))
    db = {}
    for row in reader:
        name, entry = cellchat_row_to_entry(row)
        db[name] = entry
    return db


def load_neuronchat_db(json_path: Path) -> dict:
    """Load existing NeuronChat JSON DB and add source field."""
    with open(json_path) as f:
        db = json.load(f)
    for entry in db.values():
        entry["source"] = "NeuronChat"
    return db


def _gene_signature(entry: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Canonical (sorted ligands, sorted receptors) tuple for deduplication."""
    return (
        tuple(sorted(entry["lig_contributor"])),
        tuple(sorted(entry["receptor_subunit"])),
    )


def merge_dbs(neuronchat_db: dict, cellchat_db: dict) -> dict:
    """Merge NeuronChat + CellChat. NeuronChat entries take priority.

    Deduplicates by comparing actual ligand/receptor gene sets,
    not interaction names (which differ between the two databases).
    """
    merged = dict(neuronchat_db)  # NeuronChat first
    # Build set of gene signatures already present from NeuronChat
    seen_sigs = {_gene_signature(e) for e in neuronchat_db.values()}
    skipped = 0
    for name, entry in cellchat_db.items():
        sig = _gene_signature(entry)
        if sig in seen_sigs:
            skipped += 1
            continue
        seen_sigs.add(sig)
        merged[name] = entry
    if skipped:
        print(f"  Skipped {skipped} CellChat entries (duplicate ligand+receptor genes)")
    return merged


def load_gene_list(csv_path: Path) -> set[str]:
    """Load gene symbols from single-column CSV."""
    genes = set()
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            genes.add(row["gene"].strip())
    return genes


def subset_db(db: dict, genes: set[str]) -> dict:
    """Keep interactions where ALL ligand and receptor genes are in the gene set."""
    subset = {}
    for name, entry in db.items():
        all_genes = set(entry["lig_contributor"]) | set(entry["receptor_subunit"])
        if all_genes <= genes:
            subset[name] = entry
    return subset


def write_json(db: dict, path: Path) -> None:
    """Write DB dict as pretty-printed JSON."""
    with open(path, "w") as f:
        json.dump(db, f, indent=2)
        f.write("\n")
    print(f"  Wrote {len(db)} entries to {path.name}")


CSV_COLUMNS = [
    "interaction_name",
    "lig_contributor",
    "receptor_subunit",
    "lig_contributor_group",
    "lig_contributor_coeff",
    "receptor_subunit_group",
    "receptor_subunit_coeff",
    "interaction_type",
    "ligand_type",
    "source",
]


def _join(values: list) -> str:
    """Join list values with semicolons."""
    return ";".join(str(v) for v in values)


def _unwrap(values) -> str:
    """Unwrap single-element list to string, or join with semicolons."""
    if isinstance(values, list):
        return ";".join(str(v) for v in values)
    return str(values)


def write_csv(db: dict, path: Path) -> None:
    """Write DB dict as CSV with semicolon-delimited multi-value fields."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for name, entry in db.items():
            writer.writerow({
                "interaction_name": name,
                "lig_contributor": _join(entry["lig_contributor"]),
                "receptor_subunit": _join(entry["receptor_subunit"]),
                "lig_contributor_group": _join(entry["lig_contributor_group"]),
                "lig_contributor_coeff": _join(entry["lig_contributor_coeff"]),
                "receptor_subunit_group": _join(entry["receptor_subunit_group"]),
                "receptor_subunit_coeff": _join(entry["receptor_subunit_coeff"]),
                "interaction_type": _unwrap(entry["interaction_type"]),
                "ligand_type": _unwrap(entry["ligand_type"]),
                "source": entry["source"],
            })
    print(f"  Wrote {len(db)} entries to {path.name}")


def main() -> None:
    rda_path = DATA_DIR / "CellChatDB.human.rda"
    nc_json_path = NEURONCHAT_DATA / "interactionDB_human.json"
    gene_csv_path = DATA_DIR / "967LR_unique_genes.csv"

    for p in [rda_path, nc_json_path, gene_csv_path]:
        if not p.exists():
            print(f"ERROR: {p} not found", file=sys.stderr)
            sys.exit(1)

    NEURONCHAT_DATA.mkdir(parents=True, exist_ok=True)

    # 1. CellChatDB standalone
    print("Building CellChatDB...")
    cellchat_db = build_cellchat_db(rda_path)
    write_json(cellchat_db, NEURONCHAT_DATA / "cellchatDB_human.json")
    write_csv(cellchat_db, NEURONCHAT_DATA / "cellchatDB_human.csv")

    # 2. Merged DB
    print("Building merged DB...")
    neuronchat_db = load_neuronchat_db(nc_json_path)
    merged_db = merge_dbs(neuronchat_db, cellchat_db)
    write_json(merged_db, NEURONCHAT_DATA / "merged_interactionDB_human.json")
    write_csv(merged_db, NEURONCHAT_DATA / "merged_interactionDB_human.csv")

    # 3. Gene-subset DB
    print("Building 967LR subset...")
    genes = load_gene_list(gene_csv_path)
    subset = subset_db(merged_db, genes)
    write_json(subset, NEURONCHAT_DATA / "merged_interactionDB_human_967LR.json")
    write_csv(subset, NEURONCHAT_DATA / "merged_interactionDB_human_967LR.csv")

    print("Done.")


if __name__ == "__main__":
    main()
