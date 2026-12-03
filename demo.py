"""
    (demo): predict whether fish are present in one or more images.

    - usage: uv run python demo.py examples/fish.jpg examples/empty.jpg
    - works on any image file
"""
import sys

from PIL import Image

# Reuse the exact CLIP functions from run.py so the demo matches the evaluated method.
from run import clip_class_embeddings, clip_image_embeddings, clip_zero_shot, load_clip


def main():
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit(__doc__)

    # load CLIP once and embed the fish/empty prompts once, then score each image.
    model, processor = load_clip()
    class_emb = clip_class_embeddings(model, processor)

    for path in paths:
        # Image -> CLIP vector -> P(fish) from its similarity to the two prompt sets
        emb = clip_image_embeddings(model, processor, [Image.open(path).convert("RGB")])
        p = clip_zero_shot(emb, class_emb)[0]
        verdict = "FISH" if p >= 0.5 else "no fish"
        print(f"{path}\n  CLIP zero-shot  P(fish) = {p:.2f}  -> {verdict}")


if __name__ == "__main__":
    main()
