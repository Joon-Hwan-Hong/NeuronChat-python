"""One-time script: convert NeuronChat .rda interaction databases to JSON.

Requires: R (Rscript) on PATH.
Reads: data/interactionDB_mouse.rda, data/interactionDB_human.rda
Writes: src/neuronchat/data/interactionDB_mouse.json, src/neuronchat/data/interactionDB_human.json
"""

import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "src" / "neuronchat" / "data"

R_SCRIPT = r"""
library(jsonlite)
args <- commandArgs(trailingOnly = TRUE)
rda_path <- args[1]
out_path <- args[2]

env <- new.env()
load(rda_path, envir = env)
db_name <- ls(env)[1]
db <- get(db_name, envir = env)

# Convert to a clean list-of-dicts structure
result <- list()
for (name in names(db)) {
    entry <- db[[name]]
    clean <- list(
        lig_contributor = as.character(entry$lig_contributor),
        receptor_subunit = as.character(entry$receptor_subunit),
        lig_contributor_group = as.integer(entry$lig_contributor_group),
        lig_contributor_coeff = as.numeric(entry$lig_contributor_coeff),
        receptor_subunit_group = as.integer(entry$receptor_subunit_group),
        receptor_subunit_coeff = as.numeric(entry$receptor_subunit_coeff),
        interaction_type = as.character(entry$interaction_type),
        ligand_type = as.character(entry$ligand_type)
    )
    result[[name]] <- clean
}

json_str <- toJSON(result, pretty = TRUE, auto_unbox = FALSE)
writeLines(json_str, out_path)
cat("Wrote", length(result), "entries to", out_path, "\n")
"""


def convert(species: str) -> None:
    rda_path = DATA_DIR / f"interactionDB_{species}.rda"
    out_path = OUT_DIR / f"interactionDB_{species}.json"

    if not rda_path.exists():
        print(f"ERROR: {rda_path} not found")
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    result = subprocess.run(
        ["Rscript", "-e", R_SCRIPT, str(rda_path), str(out_path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"R error:\n{result.stderr}")
        sys.exit(1)
    print(result.stdout.strip())

    # Validate: load back and check
    with open(out_path) as f:
        data = json.load(f)
    print(f"Validated: {len(data)} entries in {out_path.name}")


if __name__ == "__main__":
    convert("mouse")
    convert("human")
