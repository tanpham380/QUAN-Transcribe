# GPUStack STT integration

Conclusion: GPUStack has first-class STT support, but only for known model families (VoxBox for faster-whisper, vLLM for whisper audio models). Our QuanCTC / EmbeddingGemma-2 checkpoints are not in that catalog, so we serve through a custom backend that exposes an OpenAI-compatible `/v1/audio/transcriptions`. That route maps 1:1 onto GPUStack's gateway, and the existing `deploy/gpustack-backend.yaml` already implements this shape. Two changes are worth deciding: the health check path (see "Health and readiness") and `HF_TOKEN` for gated repos (see "Gaps and risks").

## How GPUStack STT integration works

### The three backend types

- **Built-in**: vLLM, SGLang, MindIE, VoxBox. Maintained by GPUStack, cannot be deleted.
- **Community**: pre-verified custom backends from a marketplace. Enable with one click.
- **Custom**: your own Docker image and command. Names must end with `-custom`. Added through the UI form or a pasted YAML file.

### Native STT path

- The Model Catalog has a `Speech-to-Text` category. Deploying one from the catalog auto-selects the VoxBox backend.
- VoxBox (`gpustack/vox-box`) runs faster-whisper checkpoints and exposes an OpenAI-compatible audio API. It does not support streaming.
- vLLM also serves whisper audio models and supports streaming transcription (`stream=true` on `/v1/audio/transcriptions`).
- The GPUStack gateway exposes these OpenAI endpoints: List Models, Create Completion, Create Chat Completion, Create Response, Create Embeddings, Create Image, Create Image Edit, Create Speech, Create Transcription.
- Our model is in neither catalog. So the native path does not fit us; the custom backend path does. Our `POST /v1/audio/transcriptions` is the same route the gateway forwards to, so clients see one OpenAI surface either way.

### Custom backend manifest fields

From `gpustack/schemas/inference_backend.py` (backend level):

| Field | Meaning |
|---|---|
| `backend_name` | Name. Custom backends must end with `-custom`. Immutable after creation. |
| `default_version` | Version preselected at deploy time. |
| `health_check_path` | Path the worker polls. Default when unset for built-ins: `/v1/models`. Unset for a custom backend means "always ready". |
| `description` | Shown in the UI. |
| `default_env` | Env vars for all versions. Referencable in commands as `{{VAR_NAME}}`. |
| `default_run_command` | Fallback command when a version has none. |
| `default_entrypoint` | Replaces the image entrypoint for all versions. |
| `default_backend_param` | Pre-filled "Backend Parameters" at deploy time. |
| `parameter_format` | Renders `--key value` or `--key=value`. Empty keeps input verbatim. |
| `common_parameters` | UI suggestions only. No runtime effect. |
| `version_configs` | Map of version key to per-version config (required). |

Per version (`VersionConfig`):

| Field | Meaning |
|---|---|
| `image_name` | Container image. Must be fully qualified; GPUStack runs `docker pull` verbatim. |
| `run_command` | Appended to the image entrypoint as container args. |
| `entrypoint` | Version-specific entrypoint override. |
| `custom_framework` | User-declared framework (`cuda`, `cpu`). Filters which workers and versions can run the deployment. |
| `built_in_frameworks` | Built-in backends only, from the runner catalog. |
| `env` | Version env vars. Override `default_env`. |

Version resolution: requested version if present, else `default_version`, else the latest configured version.

### Placeholder substitution

Done at schedule time by `gpustack/utils/template.py::render`, shared by run commands and env values:

- `{{model_path}}`: absolute path of the downloaded Hugging Face repo on the worker.
- `{{model_name}}`: the model's name in GPUStack (the deployment name the user chose), not the repo id.
- `{{port}}`: the serving port assigned to the instance.
- `{{worker_ip}}`: the worker's IP. Containers run with host networking, so binding to this IP makes the server reachable.
- `{{gpu_count}}`, `{{gpu_ids}}`: GPUs assigned on the scheduled worker. Custom backends run on a single worker; no multi-worker inference.
- `{{VAR_NAME}}`: any env var from `default_env` or the version `env`.
- Rules: no whitespace inside the braces. Unknown names are left verbatim and logged as a warning. After substitution the command is split POSIX-style (`shlex`).

### How the container is launched

From `gpustack/worker/backends/custom.py`:

1. Image comes from the version's `image_name`.
2. Command comes from the backend or version `entrypoint`, else the image entrypoint. Our image entrypoint is `["quan-asr-server", "--serve"]`.
3. Args come from `run_command` after placeholder substitution, then user backend parameters are appended.
4. Env is built in `base.py::_get_configured_env`: filtered worker env, then backend `default_env` merged with version `env` (version wins), then the deployment's own env (deployment wins). All values are rendered for `{{...}}`.
5. The container gets the assigned GPU indexes as a resource key (for NVIDIA, `nvidia.com/devices`), plus `CUDA_VISIBLE_DEVICES` injection. Host networking, shared memory sized from worker RAM.

## Our backend manifest

### `deploy/gpustack-backend.yaml` (UI paste variant)

- `backend_name: QUAN-ASR-Server-custom`. Ends with `-custom`, as required. Name is immutable after creation.
- `default_version: "1.0.1"`. Pins the CUDA image as the default. The CPU version stays selectable.
- `health_check_path: /health`. Polled by the worker. Problem: our `/health` returns 200 while weights are still loading, so GPUStack marks the instance RUNNING before the model is ready. See "Health and readiness" for the fix.
- `description`. Free text, shown in the UI.
- `default_env`:
  - `PRELOAD: "true"`. Loads weights at startup instead of on first request.
  - `HF_HOME: /cache/huggingface`. Cache for the EmbeddingGemma-2 audio tower download. Never inside `{{model_path}}`, which may be read-only.
  - `LOG_LEVEL: info`. Consumed by `config.py`.
  - Commented examples (`USE_VAD`, `USE_LM`, `BEAM_WIDTH`, `LEFT_CHUNKS`, `API_KEY`) are overrides operators can uncomment.
  - Missing: `HF_TOKEN`. Both `qnguyen3/QUAN-Transcribe-1.0` and `google/embeddinggemma-2` are gated. Without a token the first load fails. Add it here or set it in the deployment env.
- `version_configs."1.0.1"`:
  - `image_name: docker.io/phamthanhtanlop92/quan-asr:1.0.1-gpu`. Fully qualified, as `docker pull` needs.
  - `custom_framework: cuda`. Only workers reporting a CUDA framework can take this version.
  - `run_command`: the four flags. Appended to the image entrypoint, so the final process is `quan-asr-server --serve --model-path ... --served-model-name ... --host ... --port ...`.
- `version_configs."1.0.1-cpu"`:
  - `image_name: ...quan-asr:1.0.1-cpu`, `custom_framework: cpu`.
  - `env`: `DEVICE: cpu` pins the device even on a machine that has a GPU. `MICROBATCH_SECONDS: "0.25"` and `MICROBATCH_MAX_WAIT_MS: "10"` shorten the gather window because CPU coalescing buys little. `MAX_QUEUE: "256"` bounds the decode queue; a full queue returns 503 with `Retry-After`. `SUBBATCH_SECONDS: "30"` caps one forward pass so a long file cannot stall live audio. `USE_VAD: "true"` skips silence.
  - Same `run_command`.

Nothing in this file contradicts the current schema. The fields GPUStack knows and we do not set are optional: `default_run_command`, `default_entrypoint`, `default_backend_param`, `parameter_format`, `common_parameters`, `icon`, `enabled`.

### `deploy/gpustack-backend-source.yaml` (managed source variant)

- Wraps the same document in `apiVersion: gpustack.ai/v1`, `kind: InferenceBackendSource`, with the backend YAML under `spec.content`.
- Use it when GPUStack is configured with a FILE or URL backend source. GPUStack materialises the backend and keeps it in sync.
- Differences from the paste variant:
  - Every version declares `built_in_frameworks: ["cuda"]` or `["cpu"]` instead of `custom_framework`. A source document is authoritative for its versions, so GPUStack moves the framework list into `built_in_frameworks` and clears `custom_framework`.
  - No `enabled` or `is_built_in` flag. A source cannot claim built-in status.
- Unverified: the exact current `InferenceBackendSource` schema (file `gpustack/schemas/inference_backend_source.py` exists but was not read). Re-validate this file against a live GPUStack before relying on it.

## Health and readiness

How the worker probes (`gpustack/worker/serve_manager.py::is_ready`):

- Path resolution order: backend `health_check_path`, then the deployment env `GPUSTACK_MODEL_HEALTH_CHECK_PATH` override.
- The worker GETs `http://{worker_ip}:{port}{path}` every `GPUSTACK_MODEL_INSTANCE_HEALTH_CHECK_INTERVAL` seconds (default 3). Timeout is 1 second for custom backends (5 for SGLang `/health`).
- Only HTTP 200 means ready. 503, 404, timeouts, and connection errors all mean not ready. The instance stays out of RUNNING and the probe keeps polling; there is no failure cap for the readiness probe.
- A custom backend with no `health_check_path` is considered always ready.
- A 404 is tolerated only when no health path is set (custom image case). It confirms the server responds, not that the model is ready.
- The optional inference health check (off by default, `GPUSTACK_MODEL_INFERENCE_HEALTH_CHECK_ENABLED`) posts a minimal inference request. It skips `speech-to-text` and `text-to-speech` categories, so it never runs against us by default.

What our server must return:

- `GET /health` returns 200 with `status: "loading"` while weights load. Only `?ready=true` turns that into 503.
- `GET /ready` (and `/readyz`) returns 200 when loaded, 503 otherwise. This is the strict probe.

Recommendation: set `health_check_path: /health?ready=true` (or `/ready`) in both manifests. The probe concatenates the path into the URL, so a query string passes through (source-verified; UI validation of query strings is unverified). With plain `/health`, GPUStack flips the instance to RUNNING as soon as uvicorn listens, and clients can hit a server that has not loaded weights yet. With `?ready=true`, the instance stays STARTING until the model is loaded, which matches the 900 s Docker `HEALTHCHECK` start period. The 1 s probe timeout is fine because `/health` only reads in-memory flags.

## Env and model path contract

What GPUStack injects into the container:

- Backend `default_env` plus version `env` (version wins), plus the deployment's Advanced Options env (deployment wins). Values are `{{...}}`-rendered.
- Filtered worker env (a whitelist, not everything).
- GPU assignment as a resource key and `CUDA_VISIBLE_DEVICES`.
- Not injected by default: `MODEL`, `HOST`, `PORT`, `DEVICE`, `API_KEY`. Those come from our image `ENV` defaults and the flags. `HF_TOKEN` is a documented worker-level variable for Hugging Face downloads and should also be set for our gated encoder download.

How `app/config.py` consumes them:

- `from_env`: `MODEL_PATH` or `QUAN_MODEL` for the model location; `SERVED_MODEL_NAME` or `MODEL_NAME` for the served name; `DEVICE`, `HF_TOKEN`, `HF_HOME`, `PRELOAD`, `HOST`, `PORT`, `API_KEY`, `LOG_LEVEL`, and the full tuning knob set.
- CLI flags win over env. The manifest passes `--model-path {{model_path}} --served-model-name {{model_name}} --host {{worker_ip}} --port {{port}}`, and `app/cli.py` accepts all four.
- `auto_tune` fills unset knobs from hardware and checkpoint probes. `DEVICE` unset means cuda when `torch.cuda.is_available()`, else mps, else cpu. `SERVED_MODEL_NAME` unset falls back to the basename of `model_path`, but the flag already sets it.
- The model directory arrives as an absolute local path (`{{model_path}}`). GPUStack downloads the Hugging Face repo there before launch. It may be read-only, so the server never writes cache files inside it; `HF_HOME` covers the encoder download.
- Checkpoint identity (`model_type`, `architectures`, `encoder_id`, `frame_rate`, `chunk_frames`, `max_left_chunks`, `blank_id`) is read from the checkpoint's own `config.json` or the `model_config` inside a `*.pt`, never from a hardcoded repo name.

GPU resource fields are not in the backend manifest. They are deployment-level: GPU count, VRAM claim (auto-estimated from model metadata, overridable with `GPUSTACK_MODEL_VRAM_CLAIM` and `GPUSTACK_MODEL_RAM_CLAIM`), and worker/GPU selection. The manifest's only resource lever is `custom_framework`, which filters schedulable workers. `DEVICE` is then chosen by our `auto_tune` unless pinned (the CPU version pins `DEVICE: cpu`).

## Streaming and request shape

- The gateway forwards `POST /v1/audio/transcriptions` with `stream=true` as SSE. Proxy limits: `GPUSTACK_PROXY_TIMEOUT_SECONDS` 1800 for the whole request, `GPUSTACK_PROXY_TTFT_TIMEOUT_SECONDS` 300 for the first chunk, `GPUSTACK_PROXY_STREAM_IDLE_TIMEOUT_SECONDS` 300 between chunks. Our SSE events flow continuously during decode, so the idle limit is not a constraint.
- VoxBox does not stream. vLLM-served audio models do. Our custom backend streams because our server implements it; GPUStack does not strip it.
- The WebSocket route `/v1/audio/transcriptions/stream` is not part of the gateway surface. GPUStack proxies HTTP only. Live clients must reach the worker directly (`worker_ip:port`, host networking) or accept that WS bypasses GPUStack auth and routing.
- Long files: the 1800 s proxy ceiling covers everything under `MAX_UPLOAD_MB` (200) at normal speeds. Backpressure is ours: bounded queue and inflight cap return 503 with `Retry-After`.

## Gaps and risks

1. **Health path too loose.** `health_check_path: /health` returns 200 during load, so the instance shows RUNNING before weights are ready. Fix: `/health?ready=true` or `/ready`. Decision needed.
2. **`HF_TOKEN` missing from `default_env`.** Gated repos fail on first load without it. Add to `default_env` or set per deployment. Decision needed.
3. **WebSocket not proxied.** Live streaming works only when clients reach the worker directly. Likely acceptable for internal callers; unverified whether any GPUStack release proxies WebSocket.
4. **`{{model_name}}` is the GPUStack model name**, not the repo id. Clients must call with the served name. Our `/v1/models` and model check accept the served name, repo id, directory basename, and identity names, so this is workable but should be documented for operators.
5. **Single worker only.** Custom backends do not support distributed or multi-worker inference. A large checkpoint must fit one worker.
6. **Source variant schema unverified.** `gpustack-backend-source.yaml` matches the documented shape but the current `InferenceBackendSource` schema was not read. Re-validate before use.
7. **No start-period grace in GPUStack.** The probe polls until 200 with no timeout. A slow first load (encoder download on first use) keeps the instance STARTING for a long time. Expected, but operators should know.
8. **Inference health check skips STT.** No periodic inference probe runs against us by default, so a hung decoder is only caught by client requests. Likely fine; unverified whether that matters in production.

## Sources

Docs (GPUStack 2.3 unless noted):

- https://docs.gpustack.ai/2.3/tutorials/using-custom-backends/
- https://docs.gpustack.ai/2.3/user-guide/inference-backend-management/
- https://docs.gpustack.ai/2.3/user-guide/built-in-inference-backends/
- https://docs.gpustack.ai/2.3/using-models/using-audio-models/
- https://docs.gpustack.ai/2.3/integrations/inference-apis/
- https://docs.gpustack.ai/2.3/environment-variables/

Source files (github.com/gpustack/gpustack, `main`):

- `gpustack/utils/template.py` (placeholder rendering)
- `gpustack/schemas/inference_backend.py` (manifest schema, version resolution, `replace_command_param`)
- `gpustack/worker/serve_manager.py` (`is_ready`, health path resolution, inference health check)
- `gpustack/worker/backends/custom.py` (custom backend launch)
- `gpustack/worker/backends/vox_box.py` (native STT launch)
- `gpustack/worker/backends/base.py` (env assembly, resources)
