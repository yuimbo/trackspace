"""One local model per process. Downloads must be staged separately."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

from .queries import prompts
from .score import unit


def load(name, root, device):
    import torch

    if name == "clap":
        from backend.embeddings import clap

        clap.load_model()
        if not clap.is_model_ready():
            raise RuntimeError(clap.load_error())

        def text(q):
            return torch.from_numpy(clap.generate_text_embeddings(q))

        return text, None

    if name == "figma":
        # Import only the reviewed definition. Bypass its permissive pickle loader.
        path = root / "FIGMA" / "figma_model.py"
        if hashlib.sha256(path.read_bytes()).hexdigest() != (
            "d268afdb4272276a54b3d6d4761ccd0dc66a8ccc2a88508a7e00d09abef518a7"
        ):
            raise RuntimeError("unreviewed FIGMA source")
        spec = importlib.util.spec_from_file_location("figma_model", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.Figma()
        checkpoint = torch.load(path.parent / "figma.ckpt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint.get("state_dict", checkpoint))
        model.to(device).eval()
        tokenizer = module.get_tokenizer()

        def text(q):
            inputs = tokenizer(q, return_tensors="pt", padding="max_length",
                               truncation=True, max_length=128)
            return model.encode_text(inputs.to(device))

        return text, lambda wave: model.encode_audio(wave[:, None, :])

    if name == "muq":
        from muq import MuQMuLan

        folder = root / "MuQ-MuLan-large"
        config = json.loads((folder / "config.json").read_text())
        model = MuQMuLan(config=config, hf_hub_cache_dir=str(root / "hub"))
        state = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"MuQ checkpoint mismatch: {missing[:3]} {unexpected[:3]}")
        model.to(device).eval()
        return lambda q: model(texts=q), lambda wave: model(wavs=wave)

    from amclap import get_model

    model = get_model(model_id="mtg-upf/allmusiccaps_all_layers", device=device)
    return model.forward_text, model.forward_audio


def run(name, root, folder, device, batch):
    import torch
    from backend.embeddings.clap import inference_lock

    records = json.loads((folder / "manifest.json").read_text())["records"]
    ids = [r["fp"] for r in records]
    queries = prompts()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    t = time.perf_counter()
    text, audio = load(name, root, device)
    stats = dict(load_seconds=time.perf_counter() - t, device=device, tracks=len(ids))
    times, vectors = [], []
    for q in queries:
        t = time.perf_counter()
        vectors.append(text([q]).detach().cpu().float().numpy().reshape(1, -1))
        times.append(1000 * (time.perf_counter() - t))
    vectors = unit(np.concatenate(vectors))
    stats.update(first_ms=times[0], warm_ms=np.percentile(times[1:], [50, 95]).tolist())
    print(name, stats, flush=True)
    if audio is None:
        tracks = np.load(folder / "reference.npy")
    else:
        t = time.perf_counter()
        rows = []
        for i in range(0, len(ids), batch):
            wav = np.concatenate([np.load(folder / f"{fp}.npy") for fp in ids[i:i+batch]])
            with inference_lock:
                value = audio(torch.from_numpy(wav).to(device)).detach().cpu().float().numpy()
            rows.append(unit(value).reshape(-1, 3, 512))
            if i % (batch * 8) == 0:
                print(name, i, round(time.perf_counter() - t, 2), flush=True)
        tracks = np.concatenate(rows)
        stats["audio_seconds"] = time.perf_counter() - t
    stats["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    if tracks.shape != (len(ids), 3, 512) or vectors.shape != (len(queries), 512):
        raise ValueError("unexpected encoder output dimensions")
    np.savez(folder / f"{name}.npz", ids=ids, audio=unit(tracks), text=vectors,
             queries=queries, stats=json.dumps(stats))
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("clap", "allmusic", "figma", "muq"))
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--noncommercial", action="store_true", required=True)
    args = vars(parser.parse_args())
    args.pop("noncommercial")
    if args["name"] != "clap":
        os.environ["HF_HUB_CACHE"] = str(args["root"].resolve() / "hub")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    import torch

    with open("/tmp/trackspace-embedding-eval.lock", "a") as lock, torch.inference_mode():
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(**args)
