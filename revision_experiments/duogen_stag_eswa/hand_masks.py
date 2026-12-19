"""Hand masks for every cached image, from MediaPipe Hands (independent of our models).

Purpose : mark where the hands are, so that the STAG gate can be compared with
          the hand location and hand / background occlusion tests can be run.
Inputs  : argv[1] = cache npz from prep_cache.py (uses its `path` array)
          argv[2] = output npz
Outputs : mask112 (N,112,112) uint8 : 1 inside the convex hull of the hand
                                      landmarks (hull enlarged by 15%), else 0
          det     (N,) uint8        : 1 if at least one hand was found
          n_hands (N,) uint8
Method  : static-image mode, up to 2 hands, detection confidence 0.3. If no hand
          is found the image is enlarged 3x and tried once more. Landmarks are
          normalized to the image, so they map directly onto the 112x112 input.
"""
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw

_hands = None


def _init():
    global _hands
    import mediapipe as mp
    _hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.3)


def hull(points):
    """Convex hull (monotone chain) of an (n,2) array."""
    pts = sorted(map(tuple, points))

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0]) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    return half(pts) + half(reversed(pts))


def process(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        res = _hands.process(np.asarray(im))
        if not res.multi_hand_landmarks:
            big = im.resize((im.width * 3, im.height * 3), Image.Resampling.BICUBIC)
            res = _hands.process(np.asarray(big))
    mask = Image.new("L", (112, 112), 0)
    n = 0
    if res.multi_hand_landmarks:
        draw = ImageDraw.Draw(mask)
        for hand in res.multi_hand_landmarks:
            p = np.array([[lm.x, lm.y] for lm in hand.landmark]) * 112.0
            c = p.mean(0)
            p = c + (p - c) * 1.15
            draw.polygon(hull(p), fill=1)
            n += 1
    return np.asarray(mask, dtype=np.uint8), n


def main():
    paths = [str(p) for p in np.load(sys.argv[1])["path"]]
    with Pool(12, initializer=_init) as pool:
        res = pool.map(process, paths, chunksize=32)
    mask = np.stack([r[0] for r in res])
    n_hands = np.array([r[1] for r in res], dtype=np.uint8)
    np.savez_compressed(sys.argv[2], mask112=mask, det=(n_hands > 0).astype(np.uint8), n_hands=n_hands)
    print(f"{len(paths)} images, hand found in {100.0 * (n_hands > 0).mean():.1f}%, "
          f"mean hand area {100.0 * mask[n_hands > 0].mean():.1f}% of the image", flush=True)


if __name__ == "__main__":
    main()
