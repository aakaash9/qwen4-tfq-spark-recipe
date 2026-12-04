# Qwen4-35B-A3B TFQ on one DGX Spark

Serve **Qwen4-35B-A3B TFQ Balanced or Ultra** with native TensorFold CUDA on
one standalone 128 GB NVIDIA DGX Spark. The recipe serves one session on
port **8888** with a configured context of **1,048,576 tokens** shared by
prompt and response.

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

Once the binary and a complete snapshot are in place, start the server.

```sh
./start.sh
```

The launcher tries Balanced first, then Ultra. To choose explicitly, run
`./start.sh balanced` or `./start.sh ultra`. The server runs in the foreground.
Press Ctrl+C in that terminal to stop it or switch models.

## Choose a model

| Profile | Routed experts | Download size | API model ID |
| --- | ---: | ---: | --- |
| [Balanced](https://huggingface.co/aakaashj/Qwen4-35B-A3B-TFQ-Balanced) | 3.5 bits/weight | 43.04 GB | `Qwen4-35B-A3B-TFQ-Balanced` |
| [Ultra](https://huggingface.co/aakaashj/Qwen4-35B-A3B-TFQ-Ultra) | 4.5 bits/weight | 47.07 GB | `Qwen4-35B-A3B-TFQ-Ultra` |

Balanced saves about 4 GB of disk space. Ultra uses an extra bit per routed
expert weight. Both quantize all 40 routed expert layers directly from
Qwen's BF16 checkpoint and include 20.48 GB of FP8 n-gram tables. Keep those
eight table files in the snapshot. TensorFold reads the needed rows on
demand from those files in the cache, which can live on an SSD.
[Original Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B)

## Unified memory on DGX Spark

Estimated TensorFold allocation budget for **one session at 1,048,576
tokens**, in GiB. The estimates use the checkpoint tensor sizes and the
pinned CUDA runtime's allocation plan.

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

### 1. Set up TensorFold

If you already have a Qwen4 TFQ-capable CUDA build, set
`export TENSORFOLD_BIN=/path/to/tensorfold-native`. To build the GB10
executable yourself, run this from the recipe checkout. The source pin
matches the runtime commit recorded in the CUDA validation results.
[TensorFold CUDA PR #6286](https://github.com/ashhart/TensorFold/pull/6286)
· [CUDA test results](https://github.com/aakaash9/TensorFold/blob/8cd68cd2568a45d975b6910ba1a1da4a036007c7/docs/receipts/qwen4-moe-tfq5/cuda.json)

```sh
tf_src=$(mktemp -d)
git -C "$tf_src" init -q
git -C "$tf_src" fetch --depth 1 https://github.com/aakaash9/TensorFold.git \
  724fab26cedac9150d67d001aa1eefbce6843ca5
git -C "$tf_src" checkout --detach FETCH_HEAD
(cd "$tf_src" && zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc)
install -D -m 0755 "$tf_src/zig-out/native/bin/tensorfold-native" bin/tensorfold-native
```

If your CUDA toolkit is installed elsewhere, point `-Dnvcc` at its compiler.
The build above installs the text-serving binary. Structured output and
required tool calls need the matching TensorFold grammar library in
`lib/` beside the recipe's `bin/`.
[TensorFold build runbook](https://github.com/ashhart/TensorFold/blob/724fab26cedac9150d67d001aa1eefbce6843ca5/RUNBOOK.md#build-a-server-for-one-gpu)

### 2. Cache the checkpoint

Run the corresponding download command only if the profile you want is
missing or incomplete in the cache.

```sh
# Balanced
hf download aakaashj/Qwen4-35B-A3B-TFQ-Balanced

# Ultra
hf download aakaashj/Qwen4-35B-A3B-TFQ-Ultra
```

The launcher reads the Hugging Face Hub cache in place. It uses
`HF_HUB_CACHE`, then `HF_HOME/hub`, then
`${XDG_CACHE_HOME:-$HOME/.cache}/huggingface/hub`. It looks for a complete
cached `main` revision of the chosen quant first and can fall back to another
complete revision. Use `./start.sh balanced --resolve` or
`./start.sh ultra --resolve` to check a specific profile before starting it.

## Check the API and chat

From a second terminal on the Spark, check the live model and send a test
request. For Ultra, use its model ID from the table above.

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

For interactive chat from the recipe directory, run `./play.sh`. It uses an
existing Balanced or Ultra server on port 8888. If the port is free, it
starts a server for the chat and stops that server when you exit.

The default OpenAI-compatible base URL for clients on your network is
`http://<spark-address>:8888/v1`. For access from the Spark only, launch with
`TENSORFOLD_HOST=127.0.0.1 ./start.sh`. If port 8888 is already in use,
stop the current listener in its own terminal before switching models.

## Validation

The Balanced recipe resolved the local cache and served short text and chat
completions on one GB10 with TensorFold 1.3.8, one session and the
1,048,576-token context setting. The chat request above returned `42`.
The CUDA PR separately records Ultra generation on one GB10, including an
11,291-token reply. These tests used shorter prompts than the configured
context window. The M5 Max implementation is documented in the separate
Metal PR. [CUDA validation](https://github.com/ashhart/TensorFold/pull/6286)
· [Metal validation](https://github.com/ashhart/TensorFold/pull/6287)
