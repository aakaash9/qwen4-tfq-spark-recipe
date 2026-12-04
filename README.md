# Qwen4-35B-A3B TFQ on one DGX Spark

Run the [Balanced](https://huggingface.co/aakaashj/Qwen4-35B-A3B-TFQ-Balanced) or
[Ultra](https://huggingface.co/aakaashj/Qwen4-35B-A3B-TFQ-Ultra) checkpoint with
TensorFold's native CUDA backend. The recipe uses one GB10, one session,
port 8888, and a configured context of 1,048,576 tokens.

## Install the runtime

Use a Linux aarch64 DGX Spark with the NVIDIA driver, Python 3, and curl.
Building from source also requires Zig 0.17.0 and the CUDA toolkit. The
recipe requires the Qwen4 TFQ5 changes in
[TensorFold CUDA PR #6286](https://github.com/ashhart/TensorFold/pull/6286).
Run the following from the recipe directory.

```sh
src=$(mktemp -d)
git -C "$src" init -q
git -C "$src" fetch --depth 1 https://github.com/ashhart/TensorFold.git 7ad72fbdf4c55e6055435d429de1cabf508c9e82
git -C "$src" checkout --detach FETCH_HEAD
(cd "$src" && zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc)
mkdir -p bin
install -m 0755 "$src/zig-out/native/bin/tensorfold-native" bin/tensorfold-native
```

If you already have a compatible binary, set `TENSORFOLD_BIN` to its path.
The existing GB10 binary used to test the Balanced recipe has SHA-256
`5421aec2d7da2bf0802cba81f8180217592a98963a3bccfd3752b25308d1160c`.

## Start

The launcher searches the standard Hugging Face cache and prefers a complete
Balanced snapshot, then Ultra. It checks the cached main revision first and
falls back to another complete revision of the same quant. If neither is
cached, download the one you want with the Hugging Face CLI.

```sh
hf download aakaashj/Qwen4-35B-A3B-TFQ-Balanced
./start.sh
```

Use `./start.sh ultra` or `./start.sh balanced` to select a quant explicitly.
Use `./start.sh --resolve` to show the selected model and snapshot without
starting a server. The launcher respects `HF_HUB_CACHE` and `HF_HOME`.
Set `TENSORFOLD_HOST=127.0.0.1` for loopback access.

```sh
curl -fsS http://127.0.0.1:8888/health
./play.sh
```

`play.sh` connects to an existing Qwen4 TFQ server. If the port is free, it
starts its own server and stops that process when you leave the chat. To
stop a foreground server you started with `start.sh`, press Ctrl+C in that
terminal.

The GB10 validation covered short raw and chat completions. The context
setting is the admitted capacity. Structured output and required tool calls
require the matching TensorFold grammar library. [TensorFold build runbook](https://github.com/ashhart/TensorFold/blob/7ad72fbdf4c55e6055435d429de1cabf508c9e82/RUNBOOK.md)
