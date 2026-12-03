"""Step 2: detect fish in DeepFish test frames and measure how well it works.

Method so far: CLIP zero-shot. CLIP turns images and sentences into vectors
("embeddings") in the same space. An image whose vector is closer to
"a photo of a fish" than to "an empty underwater scene" is scored as fish.
No training is involved.

Outputs:
  cache/clip.npz          saved image embeddings (re-runs skip the slow part)
  results/metrics.csv     accuracy, F1, ROC-AUC, footage skippable at 95% fish recall
  figures/roc.png         ROC curve
  figures/failures.png    most confident mistakes
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch  # PyTorch: runs the neural network (CPU here)
from PIL import Image  # Pillow: opens image files
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve, confusion_matrix  # scikit-learn: metrics
from tqdm import tqdm  # progress bar
from transformers import CLIPModel, CLIPProcessor  # Hugging Face: downloads and runs CLIP

ROOT = Path(__file__).parent
CLIP_ID = "openai/clip-vit-base-patch32"  # CLIP ViT-B/32 on the Hugging Face Hub

# Prompt ensemble: several phrasings per class, averaged, are more robust than one sentence.
# Edit these and re-run to see how wording affects results (embeddings stay cached).
FISH_PROMPTS = [
    "an underwater photo of a fish",
    "an underwater photo of fish swimming",
    "a photo of a fish near the seabed",
    "a fish swimming over coral or seagrass",
]
EMPTY_PROMPTS = [
    "an underwater photo with no fish",
    "an empty underwater scene",
    "a photo of an empty seabed",
    "murky water with nothing in it",
]


# CLIP: turn images and text into comparable vectors
def load_clip():
    """Download (first run only) and load CLIP plus its preprocessor."""
    model = CLIPModel.from_pretrained(CLIP_ID).eval()  # eval(): inference mode
    # The processor resizes/crops images to 224x224 (!just the centers) and tokenizes text, as CLIP expects
    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    return model, processor


def _as_tensor(out):
    # Depending on the transformers version, feature calls return a tensor or an output object
    return out if isinstance(out, torch.Tensor) else out.pooler_output


@torch.no_grad()  # inference only: skip gradient bookkeeping for training (faster y less memory)
def clip_image_embeddings(model, processor, images):
    """Images -> one 512-number vector each, scaled to length 1."""
    inputs = processor(images=images, return_tensors="pt") 
    feats = _as_tensor(model.get_image_features(**inputs)) 
    # normalizes vectors to 1 so dot product equal cosine similarity
    return torch.nn.functional.normalize(feats, dim=-1).numpy()


@torch.no_grad()
def clip_class_embeddings(model, processor):
    """Prompts -> one vector per class (fish, empty): the average of its prompts' vectors."""
    out = []
    for prompts in (FISH_PROMPTS, EMPTY_PROMPTS):
        inputs = processor(text=prompts, return_tensors="pt", padding=True) # passes in all prompt
        t = torch.nn.functional.normalize(_as_tensor(model.get_text_features(**inputs)), dim=-1) # encode and normalize
        out.append(torch.nn.functional.normalize(t.mean(0), dim=-1)) # averages all 4 rows into 1 vector and renormalizes to ensure lenth=1
    
     # runs twice, once for fish_prompts and once for empty_prompts, returns numpy with 2 512 lenth rows 
    return torch.stack(out).numpy() 


def clip_zero_shot(image_emb, class_emb, scale=100.0):
    """P(fish) for each image: softmax over its similarity to the two class vectors.

    scale=100 matches CLIP's training temperature, turning small similarity
    gaps into confident probabilities.
    """
    # gives each image two similarity scores, for 'fish' and 'empty'
    # scale increases cosine similarities to match clip

    logits = scale * image_emb @ class_emb.T  # matrix multiplication between image emb & transformed class emb

    logits -= logits.max(1, keepdims=True)  # removes max in each row from both rows (fish/empty)
    p = np.exp(logits) # applies e ^ x to all entries to make all positive and increase differences

     # returns 1D vector containing probablility of each image being fish between 0-1
     # in -> [img1, img2, img3]   out -> [ .23, .92, .88]
    return p[:, 0] / p.sum(1) 


# embedding cache: embed each image once so they can be reuses on later runs
def embed_cached(paths, cache_file, embed_fn, batch_size=32):
    # return embeddings for 'paths', computing only those not already in cache_file
    cache = {}
    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=True)
        cache = dict(zip(z["paths"], z["emb"]))
    todo = [p for p in paths if p not in cache]

    # embed in batches: loading full 1920x1080 frames is the slow part on CPU
    for i in tqdm(range(0, len(todo), batch_size), desc=f"embedding -> {cache_file.name}", disable=not todo):
        batch = todo[i : i + batch_size]
        images = [Image.open(ROOT / p).convert("RGB") for p in batch]
        cache.update(zip(batch, embed_fn(images)))
    if todo:
        cache_file.parent.mkdir(exist_ok=True)
        np.savez(cache_file, paths=np.array(list(cache)), emb=np.stack(list(cache.values())))
    return np.stack([cache[p] for p in paths])


# evaluation: numbers and figures for the report
def evaluate(name, y, p):
    # scoring one method, y = actual true labels (1 = fish), p = predicted from clip_zero_shot P(fish)

    # find the threshold that still keeps 95% of fish frames,
    # then apply to empty frames and anything below it can be skipped by reviewer

    fish_scores = p[y == 1] # makes boolean array from Y
    thresh = np.quantile(fish_scores, 0.05) # finds score where 95% of actual fish frames are kept
    skippable = float(np.mean(p[y == 0] < thresh)) # apply to empty frames
    pred = (p >= 0.5).astype(int)  # scores .5-1 are true, 0-.5 are false
    return {
        "method": name,
        "n_test": len(y), # total frames graded
        "accuracy": accuracy_score(y, pred),   # correct scores / total scores, gives percent
        # F1 combines precision (how often is flagged fish true) w/ recall (what percent of the fish
        # that came by were spotted) with a harmonic mean, which pulls towards the lower score
        "f1": f1_score(y, pred),  
        # when given a random fish frame and random empty frame, CLIP gives the fish frame a higher
        # probability (roc_auc) percent of the time (coin flip is .5)
        "roc_auc": roc_auc_score(y, p), 
        # what percent of empty footage can be skipped while still keeping 95% of fish
        "empty_skipped_at_95_recall": skippable,
        "confusion matrix": confusion_matrix(y, pred),
    }


def plot_roc(curves, out):
    """ROC curve: fish frames kept vs. empty frames flagged, across all thresholds."""
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)  # random-guess line
    ax.set(xlabel="False positive rate (empty frames flagged)", ylabel="True positive rate (fish frames kept)",
           title="Fish presence: ROC on DeepFish test set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_failures(df, p, title, out, k=8):
    """Grid of the k wrong predictions the model was most confident about."""
    wrong = df.assign(p=p)
    wrong = wrong[(wrong.p >= 0.5).astype(int) != wrong.fish]
    # Most confident = furthest from 0.5
    wrong = wrong.reindex((wrong.p - 0.5).abs().sort_values(ascending=False).index).head(k)
    if wrong.empty:
        return
    cols = 4
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, r) in zip(axes.flat, wrong.iterrows()):
        ax.imshow(Image.open(ROOT / r.path))
        truth = "fish" if r.fish else "no fish"
        ax.set_title(f"true: {truth}  P(fish)={r.p:.2f}\nhabitat {r.habitat}", fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


# Main pipeline

def main():
    # parse args
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="use only N random test images (quick check)")
    args = ap.parse_args()

    # load the test split made by prepare_data.py 
    df = pd.read_csv(ROOT / "data" / "subset.csv")
    test = df[df.split == "test"].reset_index(drop=True)
    if args.limit:
        test = test.sample(min(args.limit, len(test)), random_state=0).reset_index(drop=True)
    y = test.fish.to_numpy()
    print(f"Test images: {len(test)} ({y.sum()} fish, {len(y) - y.sum()} empty)")

    # embed test images with CLIP (cached after first run)
    model, processor = load_clip()
    emb = embed_cached(test.path.tolist(), ROOT / "cache" / "clip.npz",
                       lambda ims: clip_image_embeddings(model, processor, ims))

    # CLIP zero-shot, comparing images to the fish/empty prompts 
    p_zs = clip_zero_shot(emb, clip_class_embeddings(model, processor))

    # score each method (later stages append rows/curves here)
    results = [evaluate("CLIP zero-shot", y, p_zs)]
    curves = {"CLIP zero-shot": (y, p_zs)}

    # save the results table and figures
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    metrics = pd.DataFrame(results)
    metrics.to_csv(ROOT / "results" / "metrics.csv", index=False)
    print(metrics.to_string(index=False, float_format="%.3f"))

    plot_roc(curves, ROOT / "figures" / "roc.png")
    plot_failures(test, p_zs, "CLIP zero-shot: most confident mistakes", ROOT / "figures" / "failures.png")
    print("Saved results/metrics.csv, figures/roc.png, figures/failures.png")


if __name__ == "__main__":
    main()
