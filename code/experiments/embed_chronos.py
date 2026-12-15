"""Frozen Chronos-Bolt embeddings of the semi-synthetic USP streams.

Each sample x_t in R^D is passed to the encoder as a univariate series of
length D (the pipeline keeps at most the 2,048 most recent values); the
encoder hidden states are mean-pooled over tokens, giving one vector of
dimension d_model per sample (tiny 256, mini 384, small 512, base 768).
Embeddings are cached as float32 .npy files.
"""
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from deck import streams as S  # noqa: E402
from experiments.bench import ss_path, KINDS, PSIS  # noqa: E402

MODELS = ["tiny", "mini", "small", "base"]
STREAMS = [s for s in S.USP_MAIN if s != "Posture"]   # D = 3 is not a series
SEEDS = [0, 1, 2]
EMB_DIR = os.path.join(S.CACHE, "emb")


def emb_path(model, name, kind, psi, seed):
    return os.path.join(EMB_DIR, model, f"{name}_{kind}_{psi:.2f}_{seed}.npy")


@torch.no_grad()
def embed_all(pipe, X, batch=256):
    out = []
    for i in range(0, len(X), batch):
        ctx = torch.tensor(X[i:i + batch], dtype=torch.float32)
        e, _ = pipe.embed(ctx)
        out.append(e.float().mean(dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


def main():
    from chronos import BaseChronosPipeline
    models = sys.argv[1].split(",") if len(sys.argv) > 1 else MODELS
    for mdl in models:
        os.makedirs(os.path.join(EMB_DIR, mdl), exist_ok=True)
        pipe = BaseChronosPipeline.from_pretrained(f"amazon/chronos-bolt-{mdl}",
                                                   device_map="cuda", torch_dtype=torch.bfloat16)
        for name in STREAMS:
            for kind in KINDS:
                for psi in PSIS:
                    for seed in SEEDS:
                        p = emb_path(mdl, name, kind, psi, seed)
                        if os.path.exists(p):
                            continue
                        X = np.load(ss_path(name, kind, psi, seed))["X"]
                        t0 = time.time()
                        E = embed_all(pipe, X)
                        np.save(p, E.astype(np.float32))
                        print(f"{mdl} {name} {kind} {psi}: {E.shape} in {time.time() - t0:.1f}s", flush=True)
        del pipe
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
