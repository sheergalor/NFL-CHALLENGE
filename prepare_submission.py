"""Stage the complete Kaggle submission in one folder.

kaggle-submission/
  writeup/            writeup.md + figures  (paste into the Kaggle Writeup; upload figures)
  notebook/           kaggle_notebook.ipynb (import as a Kaggle Notebook; attach the three data sources)
  datasets/
    nfl-synergy-code/     public code dataset (from prepare_kaggle_dataset.py) + dataset-metadata.json
    nflverse-2023-2025/   nflverse files + attribution + dataset-metadata.json
  SUBMISSION_CHECKLIST.md
"""

import argparse
import json
import shutil
from pathlib import Path

from prepare_kaggle_dataset import assemble


NFLVERSE_FILES = ["players.csv", "participation_2023.parquet", "participation_2024.parquet", "participation_2025.parquet",
                  "play_by_play_2023.parquet", "play_by_play_2024.parquet", "play_by_play_2025.parquet"]
KAGGLE_USER = "sheergalor"

CHECKLIST = """# Submission checklist — NFL Big Data Bowl 2027

Author: Sheer Galor

1. **Confirm the deadline and the Competition-Specific Rules** on the competition page
   (external public data permitted? track selection?).
2. **Datasets** (Kaggle > Datasets > New Dataset, or `kaggle datasets create -p <folder>`):
   - `datasets/nfl-synergy-code/` -> public dataset **nfl-synergy-code** (MIT). Contains source, LICENSE,
     reports, figures, notebook and aggregated outputs only; per-play derivatives of competition data are excluded.
   - `datasets/nflverse-2023-2025/` -> public dataset **nflverse-2023-2025**. Attribution in its README.
3. **Notebook**: Kaggle > Code > New Notebook > File > Import `notebook/kaggle_notebook.ipynb`.
   Add data: the competition dataset, `nfl-synergy-code`, `nflverse-2023-2025`. Run all (default loads saved
   outputs, ~3 min). Set `FULL_RUN=1` in the first cell to recompute everything (1-2 h CPU). Make the notebook
   **public** and attach it to the competition.
4. **Writeup**: paste `writeup/writeup.md`; upload `writeup/figures/fig1..fig6` where the markdown references them;
   link the public notebook; list external data (nflverse) with its licence.
5. **After submission**: an optional GitHub mirror of `datasets/nfl-synergy-code/` under the same MIT licence.

Do not share the code privately with other teams before it is public on Kaggle (Rule 6a).
"""


def metadata(slug, title, licenses, description):
    return {"title": title, "id": f"{KAGGLE_USER}/{slug}", "licenses": licenses, "description": description}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--nflverse-dir", type=Path, required=True)
    parser.add_argument("--target", type=Path, default=Path("kaggle-submission"))
    args = parser.parse_args()
    repo, target = args.repo.resolve(), args.target.resolve()
    if target.exists():
        shutil.rmtree(target)
    (target / "writeup").mkdir(parents=True)
    shutil.copy2(repo / "writeup.md", target / "writeup" / "writeup.md")
    shutil.copytree(repo / "figures", target / "writeup" / "figures")
    (target / "notebook").mkdir()
    shutil.copy2(repo / "kaggle_notebook.ipynb", target / "notebook" / "kaggle_notebook.ipynb")
    code = target / "datasets" / "nfl-synergy-code"
    copied, missing = assemble(repo, code)
    (code / "dataset-metadata.json").write_text(json.dumps(metadata(
        "nfl-synergy-code", "NFL BDB 2027 - Combine tracking, separation and route-pair synergy (code + results)",
        [{"name": "MIT"}],
        "Source code, tests, reports, figures and aggregated study outputs for the Big Data Bowl 2027 entry by Sheer Galor. "
        "Per-play derivatives of competition data are excluded; the notebook regenerates them with FULL_RUN=1."), indent=2) + "\n")
    nfl = target / "datasets" / "nflverse-2023-2025"
    nfl.mkdir(parents=True)
    present = []
    for name in NFLVERSE_FILES:
        src = args.nflverse_dir / name
        if src.is_file():
            shutil.copy2(src, nfl / name)
            present.append(name)
    (nfl / "README.md").write_text(
        "# nflverse data 2023-2025 (redistributed for the Big Data Bowl 2027 entry by Sheer Galor)\n\n"
        "Files from https://github.com/nflverse/nflverse-data/releases :\n"
        "- `players.csv` - nflverse player crosswalk (release `players`).\n"
        "- `participation_YYYY.parquet` - on-field participation, **FTN Data via nflverse**, CC BY-SA 4.0 (release `pbp_participation`).\n"
        "- `play_by_play_YYYY.parquet` - nflfastR play-by-play via nflverse (release `pbp`).\n\n"
        "Check the current licence text on each release page before reuse. Download commands are in the code dataset's README.md.\n",
        encoding="utf-8")
    (nfl / "dataset-metadata.json").write_text(json.dumps(metadata(
        "nflverse-2023-2025", "nflverse participation, play-by-play and players, 2023-2025",
        [{"name": "CC-BY-SA-4.0"}],
        "Public nflverse data (FTN participation under CC BY-SA 4.0; nflfastR play-by-play; player crosswalk) used as external data."), indent=2) + "\n")
    (target / "SUBMISSION_CHECKLIST.md").write_text(CHECKLIST, encoding="utf-8")
    size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) / 1e6
    print(f"staged submission in {target} ({size:.0f} MB); code files {len(copied)}, nflverse files {len(present)}/{len(NFLVERSE_FILES)}")
    if missing:
        print("missing from code dataset:", ", ".join(missing))


if __name__ == "__main__":
    main()
