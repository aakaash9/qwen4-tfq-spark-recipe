"""Find a complete Qwen4 TFQ snapshot in the local Hugging Face cache."""

import json
import os
import sys
from pathlib import Path


MODEL_NAMES = {
    "exl3": "Qwen4-35B-A3B-EXL3-5.05bpw",
    "balanced": "Qwen4-35B-A3B-TFQ-Balanced",
    "ultra": "Qwen4-35B-A3B-TFQ-Ultra",
    "tfp6": "Cyber-Frost-35B-TFQ6-Ultra-4.50bpw",
}
TFP5_REQUIRED = (
    "config.json", "tokenizer.json", "tokenizer-compat/chat_template.jinja",
    "pw_v5_tables.bin",
    *(f"moe_L{layer:02d}.tffp5" for layer in range(40)),
    *(f"ngram-fp8-{shard:02d}.safetensors" for shard in range(1, 9)),
)
TFP6_REQUIRED = (
    "config.json", "tiktoken.model", "tokenizer_config.json",
    *(f"moe_L{layer:02d}.tffp6" for layer in range(40)),
)


def readable(path):
    return path.is_file() and os.access(path, os.R_OK)


def complete(snapshot, required):
    if not all(readable(snapshot / name) for name in required):
        return False
    try:
        index = json.loads((snapshot / "model.safetensors.index.json").read_text())
        weights = index["weight_map"]
        if not isinstance(weights, dict) or not weights:
            return False
        files = set(weights.values())
        return all(
            isinstance(name, str)
            and name == Path(name).name
            and readable(snapshot / name)
            for name in files
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def snapshots(repo):
    directory = repo / "snapshots"
    if not directory.is_dir():
        return
    try:
        revision = (repo / "refs/main").read_text().strip()
    except OSError:
        revision = ""
    main = None
    if revision and revision not in (".", "..") and revision == Path(revision).name:
        main = directory / revision
        yield main
    backups = (path for path in directory.iterdir() if path != main and path.is_dir())
    yield from sorted(backups, key=lambda path: (path.stat().st_mtime_ns, path.name), reverse=True)


def main(hub, profile):
    profiles = ("balanced", "ultra") if profile == "auto" else (profile,)
    names = [MODEL_NAMES[choice] for choice in profiles]
    for choice, model in zip(profiles, names):
        repo = hub / f"models--aakaashj--{model}"
        required = TFP6_REQUIRED if choice == "tfp6" else TFP5_REQUIRED
        if choice == "exl3":
            required = ("config.json", "tokenizer.json", "ngram_embedding.safetensors")
        for snapshot in snapshots(repo):
            if complete(snapshot, required):
                print(snapshot)
                return 0
    requested = " or ".join(f"aakaashj/{name}" for name in names)
    print(f"No complete cached snapshot for {requested} under {hub}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).expanduser().absolute(), sys.argv[2]))
