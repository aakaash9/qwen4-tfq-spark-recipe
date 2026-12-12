# Qwen4-35B-A3B TFQ and EXL3 on one DGX Spark

Serve Qwen4-35B-A3B TFQ Balanced, TFQ Ultra, EXL3 5.05 bpw or Cyber-Frost-35B TFP6 Ultra
with native TensorFold CUDA on one standalone 128 GB NVIDIA DGX Spark.
The default build uses 768-row prefill. It serves one session on
port **8888** with a configured context of **1,048,576 tokens** shared by
prompt and response.

[Build](#first-time-setup) · [Benchmarks](#benchmarks) · [Stock fallback](#stock-fallback) · [Memory](#unified-memory-on-dgx-spark)

## Quick start

Clone the recipe on the Spark you want to serve from.

```sh
git clone https://github.com/aakaash9/qwen4-tfq-spark-recipe.git ~/llm/qwen4-tfq-spark-recipe
cd ~/llm/qwen4-tfq-spark-recipe
./start.sh --resolve
```

`--resolve` prints the API model ID and the snapshot path it would use. It
works before TensorFold is installed. If you need a compatible binary or
the model is missing from your cache, follow [First-time setup](#first-time-setup).

Once the [runtime and checkpoint](#first-time-setup) are in place, start the server.

```sh
./start.sh
```

The default launcher tries TFP5 Balanced first, then TFP5 Ultra. Choose
explicitly with `./start.sh balanced`, `./start.sh ultra`, `./start.sh exl3`, or
`./start.sh --tfp6` for Cyber-Frost Ultra. The server runs in the
foreground. Press Ctrl+C there, or run `./stop.sh` from a second terminal.

## Choose a model

| Profile | Format | Routed experts | Disk size | API model ID |
| --- | --- | ---: | ---: | --- |
| [Balanced](https://huggingface.co/aakaashj/Qwen4-35B-A3B-TFQ-Balanced) | TFP5 | 3.5 bits/weight | 43.04 GB | `Qwen4-35B-A3B-TFQ-Balanced` |
| [Ultra](https://huggingface.co/aakaashj/Qwen4-35B-A3B-TFQ-Ultra) | TFP5 | 4.5 bits/weight | 47.07 GB | `Qwen4-35B-A3B-TFQ-Ultra` |
| [EXL3](https://huggingface.co/aakaashj/Qwen4-35B-A3B-EXL3-5.05bpw) | EXL3 | 5.05 bpw profile | ~47.2 GB | `Qwen4-35B-A3B-EXL3-5.05bpw` |
| Cyber-Frost Ultra | TFP6 | 4.5 bits/weight | 67.36 GB | `Cyber-Frost-35B-TFQ6-Ultra-4.50bpw` |

Balanced and Ultra use Qwen's BF16 checkpoint and include 20.48 GB of
FP8 n-gram tables. Cyber-Frost Ultra uses the Cyber-Frost BF16 checkpoint,
packs the shared experts at 6 bits, and keeps 40.96 GB of BF16 n-gram
tables. TensorFold reads the needed n-gram rows from the cached files.
[Original Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B)
· [Cyber-Frost BF16 checkpoint](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B)

## Benchmarks

### Current 768-row build

One DGX Spark (GB10), native Qwen4 CUDA, one session, MTP enabled, 1,048,576-token
capacity. Each number is the mean of three uncached 1,568-token prompts with
128 greedy output tokens each. Both builds include the recipe optimizations.

| Checkpoint | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Balanced | 1,015.38 | 35.24 |
| Ultra | 981.56 | 33.36 |

The update from `f41581a4` to [`dd459922`](https://github.com/ashhart/TensorFold/commit/dd4599222deaafc8ce086b5e2ca0d7a9b7b907c4)
kept throughput within 0.4% of the previous 768-row build. All ten output
token hashes matched, including a 1,547-token retrieval and a cached replay
on each checkpoint. These runs tested short prompts at 1M capacity.
EXL3 was measured separately on the earlier prototype below.

### Earlier stock versus prototype comparison

The optional TensorFold build (`cd3d6842`) tested wider prompt windows,
batched projections, and grouped expert dispatch on one DGX Spark. Against upstream `f41581a4`,
the prototype produced the following results. The speedups cover the entire
prototype and are specific to this comparison.

| Checkpoint | Short/medium prefill, baseline → prototype | Speedup | 64K prompt, baseline → prototype |
| --- | ---: | ---: | ---: |
| Qwen4 TFQ Balanced | 71.9 → 1,080.9 tok/s | 15.0× | 904 → 62 s |
| Qwen4 EXL3 5.05 bpw | 180.2 → 1,923.2 tok/s | 10.7× | 381 → 36 s |

The short/medium benchmark used roughly 742- and 3,001-token prompts with
one session at 1,048,576-token capacity. Requests reused zero prompt-cache
tokens. Repeated prompts could read table pages already cached by the OS.

## Unified memory on DGX Spark

Estimated TensorFold allocation budget for the two TFP5 profiles with
**one session at 1,048,576 tokens**, in GiB. These estimates use the earlier 16-row CUDA allocation plan linked below.
The 768-row build can use additional projection buffers and packed weights.
Treat these figures as a baseline, not a peak memory measurement.

| Profile | Text weights | BF16 KV and attention index | Recurrent state and working buffers | Engine total | With up to 8 GiB prompt cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced | 17.60 | 23.125 | 1.13 | **41.85** | **49.85** |
| Ultra | 21.35 | 23.125 | 1.13 | **45.60** | **53.60** |

TensorFold allocates the full session KV buffer at startup. Both profiles
use 20 GiB for keys and values and 3.125 GiB for the attention index across
the 10 indexed-attention layers. The 30 linear-attention layers use fixed
recurrent state. The separate prompt cache grows as TensorFold saves
prefixes and defaults to the smaller of 8 GiB or 10% of the available
engine budget.
[KV layout](https://github.com/aakaash9/TensorFold/blob/724fab26cedac9150d67d001aa1eefbce6843ca5/zig/src/families/qwen4/state_layout.zig)
· [CUDA allocation plan](https://github.com/aakaash9/TensorFold/blob/724fab26cedac9150d67d001aa1eefbce6843ca5/zig/src/families/qwen4/native_admission.zig)
· [Prompt-cache sizing](https://github.com/aakaash9/TensorFold/blob/724fab26cedac9150d67d001aa1eefbce6843ca5/zig/src/families/qwen4/native_host.zig)

Allow additional headroom for Linux, the CUDA driver, and other processes.
The file-backed n-gram tables can also warm the reclaimable Linux page
cache as requests run. Actual system-wide peak usage depends on the
workload and cache state.

## First-time setup

Use Linux aarch64 on the Spark with the NVIDIA driver, Python 3, Git, curl
and `ss` from `iproute2`. The source build also needs Zig **0.17.0** and the
CUDA 13 toolkit. Install the Hugging Face CLI if you need to fetch a
checkpoint. [Hugging Face CLI installation](https://huggingface.co/docs/huggingface_hub/guides/cli)

### Build the 768-row and stock runtimes

Run this block from the recipe root on a DGX Spark with Zig 0.17.0 and
CUDA 13.0. It builds the unmodified TensorFold commit first, then applies
[the 768-row patch](patches/qwen4-768.patch) to the same source. Only the
executables are installed. The temporary checkout is removed on exit.
Back up any custom binaries with these names before installing.

```sh
(
  set -eu
  recipe_dir=$PWD
  src=$(mktemp -d)
  trap 'rm -rf -- "$src"' EXIT
  git -C "$src" init -q
  git -C "$src" fetch --depth 1 https://github.com/ashhart/TensorFold.git \
    dd4599222deaafc8ce086b5e2ca0d7a9b7b907c4
  git -C "$src" checkout --detach FETCH_HEAD
  cd "$src"
  git apply --check "$recipe_dir/patches/qwen4-768.patch"
  zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc
  install -Dm755 zig-out/native/bin/tensorfold-native "$recipe_dir/bin/tensorfold-native"
  git apply "$recipe_dir/patches/qwen4-768.patch"
  zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc
  install -Dm755 zig-out/native/bin/tensorfold-native "$recipe_dir/bin/tensorfold-native-768"
)
```

With the 768-row binary installed, the launcher enables fast projections
and grouped TFQ5 experts for Balanced and Ultra. EXL3 uses 16-pair groups
and disables drafts. Selecting EXL3 opts in to TensorFold's CUDA EXL3 path,
which still has an upstream reference-logit parity warning. TFP6 uses its
[separate runtime](#cyber-frost-tfp6-runtime).

These commands install the text server. Structured output and required
tool calls also need the matching `libtfgrammar.so` in `lib/` alongside
`bin/`. If the toolkit is elsewhere, change both `-Dnvcc` paths.

### Stock fallback

Stop the running server before switching. With both binaries installed,
use the unpatched build for one launch without changing the checkpoint or context.

```sh
./stop.sh --check
./stop.sh
TENSORFOLD_STOCK=1 ./start.sh balanced
```

Substitute `ultra` or `exl3` as needed. Stop the server and run
`./start.sh balanced` to return to 768 rows. Unset `TENSORFOLD_BIN` and
`TF_Q4_FILL_ROWS` first if you previously set overrides. An explicit
`TENSORFOLD_BIN` takes precedence over automatic binary selection.

### Qwen4 checkpoints

Run the corresponding download command only if the profile you want is
missing or incomplete in the cache.

```sh
# Balanced
hf download aakaashj/Qwen4-35B-A3B-TFQ-Balanced

# Ultra
hf download aakaashj/Qwen4-35B-A3B-TFQ-Ultra

# EXL3
hf download aakaashj/Qwen4-35B-A3B-EXL3-5.05bpw
```

The launcher reads the Hugging Face Hub cache in place. It uses
`HF_HUB_CACHE`, then `HF_HOME/hub`, then
`${XDG_CACHE_HOME:-$HOME/.cache}/huggingface/hub`. It looks for a complete
cached `main` revision of the chosen quant first and can fall back to another
complete revision. Use `./start.sh balanced --resolve` or
`./start.sh ultra --resolve` to check a specific profile before starting it.

<details>
<summary>Legacy 16-, 32- and 64-row builds for TFQ</summary>

Use a separate checkout for these older patches. Skip this section for the
768-row build.



If you already have a Qwen4 TFQ-capable CUDA build, set
`export TENSORFOLD_BIN=/path/to/tensorfold-native`. To build the tuned GB10
runtime, run this from the recipe checkout. The recipe includes the
[GB10 CUDA tuning patch](patches/gb10-cuda-tuning.patch) and the
[separate wider-prefill patch](patches/wider-prefill.patch).
[TensorFold CUDA PR #6286](https://github.com/ashhart/TensorFold/pull/6286)
· [CUDA test results](https://github.com/aakaash9/TensorFold/blob/8cd68cd2568a45d975b6910ba1a1da4a036007c7/docs/receipts/qwen4-moe-tfq5/cuda.json)

```sh
recipe_dir=$PWD
tf_src=$(mktemp -d)
git -C "$tf_src" init -q
git -C "$tf_src" fetch --depth 1 https://github.com/aakaash9/TensorFold.git \
  724fab26cedac9150d67d001aa1eefbce6843ca5
git -C "$tf_src" checkout --detach FETCH_HEAD
git -C "$tf_src" apply "$recipe_dir/patches/gb10-cuda-tuning.patch"
(cd "$tf_src" && zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc)
install -D -m 0755 "$tf_src/zig-out/native/bin/tensorfold-native" bin/tensorfold-native-tuned

# Optional 32- or 64-row Balanced prefill build
git -C "$tf_src" apply "$recipe_dir/patches/wider-prefill.patch"
(cd "$tf_src" && zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc)
install -D -m 0755 "$tf_src/zig-out/native/bin/tensorfold-native" bin/tensorfold-native-prefill
```

If your CUDA toolkit is installed elsewhere, point `-Dnvcc` at its compiler.
The build above installs the text-serving binary. Structured output and
required tool calls need the matching TensorFold grammar library in
`lib/` beside the recipe's `bin/`.
[TensorFold build runbook](https://github.com/ashhart/TensorFold/blob/724fab26cedac9150d67d001aa1eefbce6843ca5/RUNBOOK.md#build-a-server-for-one-gpu)

If the 768-row binary is absent, the launcher prefers the legacy tuned binary over stock for Balanced and Ultra.
It applies the tested BF16 projection, router and FP32 expert settings.
The tuned build uses 16-row prefill by default. On Balanced, use
`TF_Q4_FILL_ROWS=64 ./start.sh balanced` for the measured wider path.
`TF_Q4_FILL_ROWS=32` selects the intermediate width with the same prefill
binary. An installed `bin/tensorfold-native` remains the fallback. Select it
explicitly with `TENSORFOLD_STOCK=1`, or set `TENSORFOLD_BIN` to a compatible
binary you built separately.

</details>

### Cyber-Frost TFP6 runtime

`./start.sh --tfp6` selects the complete local
`aakaashj/Cyber-Frost-35B-TFQ6-Ultra-4.50bpw` cache snapshot. Use
`./start.sh --tfp6 --resolve` to check the snapshot before startup.

If you already have a compatible CUDA build with the Qwen4 Ultra tokenizer
bundle, set `TENSORFOLD_TFP6_BIN` to its executable. Otherwise, build the
tested upstream review revision and install it into `bin/` from the
recipe directory. [TFP6 CUDA review](https://github.com/ashhart/TensorFold/pull/6354)

```sh
tf_src=$(mktemp -d)
git -C "$tf_src" init -q
git -C "$tf_src" fetch --depth 1 https://github.com/ashhart/TensorFold.git \
  4b2fe9f66a10d254e9126d9fb657f884efa71da2
git -C "$tf_src" checkout --detach FETCH_HEAD
(cd "$tf_src" && zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc)
install -D -m 0755 "$tf_src/zig-out/native/bin/tensorfold-native" bin/tensorfold-native-tfp6
```

The pinned runtime looks for the Qwen4 tokenizer bundle under
`share/tensorfold/tokenizers/qwen4-ultra/` next to `bin/`. Reuse the
checksum-matched `tokenizer.json` and `chat_template.jinja` if you already
have them. This asset-only command fetches those two files into the
Hugging Face cache when needed.

```sh
snapshot=$(hf download aakaashj/Qwen4-35B-A3B-TFQ-Ultra \
  tokenizer-compat/tokenizer.json tokenizer-compat/chat_template.jinja \
  --revision 4671d4bc01d8e734cea07942a40304162449a367 --quiet)
assets=share/tensorfold/tokenizers/qwen4-ultra
mkdir -p "$assets"
ln -sfn "$snapshot/tokenizer-compat/tokenizer.json" "$assets/tokenizer.json"
ln -sfn "$snapshot/tokenizer-compat/chat_template.jinja" "$assets/chat_template.jinja"
./start.sh --tfp6
```

## Check the API and chat

From a second terminal on the Spark, check the live model and send a test
request. Use the model ID from the table above for the profile you're running.

```sh
curl -fsS http://127.0.0.1:8888/health
curl -fsS http://127.0.0.1:8888/v1/models
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-TFQ-Balanced",
    "messages": [{"role": "user", "content": "What is 6 multiplied by 7? Reply with just the number."}],
    "chat_template_kwargs": {"enable_thinking": false},
    "temperature": 0,
    "max_tokens": 24
  }'
```

Run `./stop.sh` from a second terminal on the Spark to stop the server
started by this recipe. For interactive chat, run `./play.sh` or
`./play.sh --tfp6`. It connects to a matching server on port 8888. If the
port is free, it starts a server for the chat and stops it when you exit.

The default OpenAI-compatible base URL for clients on your network is
`http://<spark-address>:8888/v1`. For access from the Spark only, launch with
`TENSORFOLD_HOST=127.0.0.1 ./start.sh`. If port 8888 is already in use,
stop the current listener in its own terminal before switching models.

## Earlier validation

The Balanced recipe resolved the local cache and served short text and chat
completions on one GB10 with TensorFold 1.3.8, one session and the
1,048,576-token context setting. The chat request above returned `42`.
The CUDA PR separately records Ultra generation on one GB10, including an
11,291-token reply. These tests used shorter prompts than the configured
context window. The M5 Max implementation is documented in the separate
Metal PR. [CUDA validation](https://github.com/ashhart/TensorFold/pull/6286)
· [Metal validation](https://github.com/ashhart/TensorFold/pull/6287)

On one DGX Spark, the 16-row tuned runtime increased median cold prefill around
1K tokens from **53.16 to 121.90 tok/s** for Balanced and from **52.08 to
115.56 tok/s** for Ultra. Median decode rose from **19.34 to 26.26 tok/s**
for Balanced and **18.08 to 24.73 tok/s** for Ultra. The compared replies
matched the original runtime.

In the separate Balanced width test, the 2,875-token cold prompt went from
**123.1 tok/s** at 16 rows to **143.8 tok/s** at 64 rows. All six compared
short replies matched, as did a 6,447-token held-out retrieval. Both builds
used BF16 KV and one session at a configured 1,048,576 tokens.

Cyber-Frost TFP6 Ultra passed health, model discovery, text completion,
and repeated chat on one GB10 with the pinned TFP6 CUDA stack, one session,
and a configured 1,048,576-token context. The test reused the runtime's
checksum-matched Qwen4 tokenizer assets and used short prompts.
[TFP6 test build source](https://github.com/ashhart/TensorFold/tree/4b2fe9f66a10d254e9126d9fb657f884efa71da2)
