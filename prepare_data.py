"""
    build a small and balanced subset of the DeepFish dataset

    deepFish stores frames as: data/DeepFish/Classification/<habitat>/{empty,valid}/*.jpg
    valid -> frame contains fish (label 1)
    empty -> no fish (label 0)

    - output: data/subset.csv with columns path, habitat, fish, split
    - every later step reads this file, so all methods are tested on the same images.

    Dataset Citation:
    @article{saleh2020realistic,
    title   = {A realistic fish-habitat dataset to evaluate algorithms for underwater visual analysis},
    author  = {Saleh, Alzayat and Laradji, Issam H and Konovalov, Dmitry A and Bradley, Michael and Vazquez, David and Sheaves, Marcus},
    journal = {Scientific Reports},
    volume  = {10},
    number  = {1},
    pages   = {14671},
    year    = {2020},
    publisher = {Nature Publishing Group UK London},
    doi     = {10.1038/s41598-020-71639-x}
    }
"""
import argparse
from pathlib import Path

import pandas as pd  # pandas: table (DataFrame) handling, grouping and sampling

ROOT = Path(__file__).parent
CLF_DIR = ROOT / "data" / "DeepFish" / "Classification"
LABELS = {"valid": 1, "empty": 0}  # folder name -> label


def main():
    # command-line options (defaults give ~2,000 frames, 70/30 train/test)
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-label", type=int, default=50, help="frames per label per habitat") # how many frames to take
    ap.add_argument("--test-frac", type=float, default=0.3) # what percent of each group to add to test set
    ap.add_argument("--seed", type=int, default=0)  # seed 0 creates same subset per run
    args = ap.parse_args()

    # index every image into a table, one row per frame, labeled by its folder 
    rows = []
    for habitat_dir in sorted(p for p in CLF_DIR.iterdir() if p.is_dir()):
        for folder, label in LABELS.items():
            for img in sorted((habitat_dir / folder).glob("*.jpg")):
                rows.append({"path": str(img.relative_to(ROOT)), "habitat": habitat_dir.name, "fish": label})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No images found under {CLF_DIR}")

    # sanity check, SHOULD print 39766 frames, 17409 with fish, 20 habitats
    print(f"Full set: {len(df)} frames, {df.fish.sum()} with fish, {df.habitat.nunique()} habitats")

    # balanced sample: shuffle, then keep up to N frames per (habitat, label) 
    # balancing stops large habitats or the majority label from dominating the results.
    shuffled = df.sample(frac=1, random_state=args.seed)
    sub = shuffled.groupby(["habitat", "fish"]).head(args.per_label).reset_index(drop=True)

    # train/test split, done within each (habitat, label) group
    # so every habitat and both labels appear in both splits.
    # Zero-shot CLIP only uses "test"; trained methods (later stages) learn from "train".
    sub["split"] = "train"
    for _, g in sub.groupby(["habitat", "fish"]):
        n_test = round(len(g) * args.test_frac)
        test_idx = g.sample(n_test, random_state=args.seed).index
        sub.loc[test_idx, "split"] = "test"

    # save and summarize
    out = ROOT / "data" / "subset.csv"
    sub.to_csv(out, index=False)
    print(f"Subset: {len(sub)} frames -> {out}")
    print(sub.groupby(["split", "fish"]).size().unstack().rename(columns={0: "no fish", 1: "fish"}))
    # Some habitats have only pictures from one label in DeepFish itself (like 7268), flag them
    missing = [h for h, g in sub.groupby("habitat") if g.fish.nunique() < 2]
    if missing:
        print(f"Warning: habitats missing one label: {missing}")


if __name__ == "__main__":
    main()
