# Chatterbox Nano ONNX Server

A lightweight local English neural text-to-speech server for Windows, using CPU-only ONNX Runtime. Designed to work with [OpenCode HandsFree Streaming](https://github.com/petermg/OpenCode-HandsFree-Streaming) and clients that support the OpenAI speech API subset described below. Independent community project.

## Quick start (Windows 10/11 x64)

1. Install 64-bit Python 3.12 if necessary: `winget install --id Python.Python.3.12 --exact`. Reopen CMD if needed. This does not replace other Python versions.
2. Download or clone this repository and extract it to a normal writable directory, e.g. `C:\Chatterbox-Nano-ONNX-Server`.
3. Double-click **Install.bat**. Choose KitsuMate V2, Owensong, or both. It creates an isolated `.venv`, installs CPU dependencies, downloads pinned model revisions and downloads a public default reference WAV if none exists. Allow several GB of disk space; the complete model repositories are roughly 2.41 GB and 573 MB respectively, before dependencies and caches. Internet is needed for setup only. Rerun to add the other model or resume a failed download.
4. Double-click **Start.bat**. Select a backend if both are installed. Wait for `Reference voice encoded and cached. Ready.` and Uvicorn listening at `http://127.0.0.1:8012`.
5. Double-click **Test.bat** in a separate window to test the endpoint and listen to the resulting WAV. Leave the server running. Ctrl+C stops it.

## Connect to OpenCode Desktop V2

Close OpenCode first if replacing an existing HandsFree plugin. Keep only one HandsFree plugin enabled; back up your existing configuration. Install:

```cmd
opencode plugin add github:petermg/OpenCode-HandsFree-Streaming
```

Start OpenCode. In HandsFree's voice output settings use:

| Setting | Value |
| --- | --- |
| Engine | Cloud |
| Provider | Manual |
| Base URL | `http://127.0.0.1:8012/v1` |
| API key | `local` (placeholder) |
| Model | `chatterbox-nano` |
| Voice | `default` |
| Response format | `wav` |

Despite the Cloud label, requests stay on localhost. The plugin's sentence queue can synthesize and prefetch audio while the LLM is generating. This server itself returns complete WAVs per request, not streaming audio frames. The client must submit incremental text to speak before an LLM response completes. Short natural gaps may remain.

## Backends and options

With the server stopped, from CMD in the project folder:

```cmd
Start.bat --backend v2 --threads 8
Start.bat --backend owensong --threads 8
Start.bat --backend v2 --port 8013
```

Use `--threads 0` (default) for ONNX Runtime's default threading. Benchmark 4, 8, or 16 threads on your own hardware while your LLM runs; CPU inference may still compete for memory bandwidth and CPU time. No CUDA or PyTorch installation is required. Both backends are pinned to revisions listed in `install_models.py`. The installer downloads all ONNX graphs and external tensor data to preserve their layout.

### Reuse existing local installations (no model downloads)

If the dependencies are already installed in another Python 3.12 environment, invoke its Python directly:

```cmd
C:\Chatterbox-Nano-ONNX\.venv\Scripts\python.exe nano_onnx_server.py --backend v2 --model-dir C:\Chatterbox-Nano-ONNX-V2 --voice-file C:\Chatterbox-Nano-ONNX-V2\reference.wav --port 8013
```

This is useful for testing the packaged server without changing a working installation on port 8012. Set the client's port back when returning to the old server. Existing model directories are read only.

### Voices

The installer downloads a public upstream default reference, which may sound different from a reference you generated previously. To use your own authorized recording, replace `voices/default.wav` while the server is stopped, or pass `--voice-file "C:\path\reference.wav"` to `Start.bat`. A clean 5–15 second sample is a useful starting point. The encoder reads up to 20 seconds. Restart to refresh cached conditioning.

Add other WAV files to `voices/`, e.g. `narrator.wav`. Names must contain only ASCII letters, digits, underscores or hyphens. Restart to register new voices. The default is cached at startup; other voices are encoded on first use and cached until restart. Select `narrator` in a client that supports arbitrary voice IDs. HandsFree's UI may only offer a manual default voice; if so, replace the default reference or use the `--voice-file` option. No recordings are included in Git. Never clone voices without authorization.

## API

- `GET /health` — ready status and active backend.
- `GET /v1/models` — lists `chatterbox-nano`.
- `GET /v1/voices` — available reference IDs (local extension).
- `POST /v1/audio/speech` — JSON with `model`, `input`, `voice`, `response_format`. Supports WAV only, with 24 kHz mono output; up to 12,000 text characters per request. Not a complete OpenAI speech implementation; no speed parameter, audio streaming or hosted API authentication.

```cmd
curl -X POST http://127.0.0.1:8012/v1/audio/speech -H "Content-Type: application/json" -d "{\"model\":\"chatterbox-nano\",\"input\":\"Hello from Nano.\",\"voice\":\"default\",\"response_format\":\"wav\"}" --output speech.wav
```

The API listens on 127.0.0.1 only, with no authentication; do not expose it to the network. Local apps can access it. It loads the four graphs once, caches reference conditioning, splits long text into short chunks, and serializes inference to avoid resource contention. No cloud inference calls are made. Dependencies are not fully locked or security-audited; use trusted downloads and keep software updated. The separate HandsFree plugin's upstream dependency audit previously reported unresolved critical and other vulnerabilities; see its audit output before wider use.

## Initial benchmark (Ryzen 9 5950X, Windows, CPU only)

| Backend | Audio | Generation | Audio seconds / generation second |
| --- | ---: | ---: | ---: |
| Original PyTorch Nano, 16 threads | 13.08 s | 11.12 s | 1.18x |
| Owensong INT4/FP16 | 12.16 s | 6.88 s | 1.77x |
| KitsuMate V2 INT8/FP32 | 12.56 s | 7.08 s | 1.77x |
| KitsuMate V2 persistent server | 22.56 s | 12.35 s | 1.83x |

User-reported single-run results from the development setup, not controlled benchmarks or guaranteed speeds. The ONNX CLI generation timing includes decoding/WAV output but not model loading or reference encoding. The persistent server run used cached conditioning and a different input. Both ONNX versions sounded great to the original tester. No GPU inference was used. The public default reference and new automated setup still need an end-to-end Windows test.

## Troubleshooting

- `Python 3.12` missing: install x64 Python 3.12 and rerun. Python 3.10 cannot install the pinned ONNX Runtime; Python 3.13 cannot install the pinned NumPy.
- Port already in use: stop the old server with Ctrl+C or use `Start.bat --port 8013` and update the client URL.
- Missing graphs: rerun Install.bat and select the desired backend. Keep external ONNX weight files beside their graphs.
- No PyTorch: expected; Transformers is used for tokenization only.
- Audio doesn't start early: check the streaming HandsFree fork is actually installed and the client submits multiple requests during generation. Server alone cannot stream unfinished text.

See [THIRD_PARTY.md](THIRD_PARTY.md) for source attribution and limitations and [LICENSE](LICENSE) for the upstream MIT terms. The server changes are offered under the MIT terms for this release.
