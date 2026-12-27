# `.agents/`: bootstrap, role profiles, and skill index

`.agents/` follows the Antigravity Customization System (`agy-customizations`): progressive disclosure keeps the always-on context small while detailed rules and runbooks load only when needed.

- **Antigravity** discovers `.agents/rules/*.md`, `.agents/agents/*.md`, and `.agents/skills/*/SKILL.md` automatically. Per-file cap is 24 KB; keep `.agents/rules/` to `core.md` only.
- **OpenCode** reads root `AGENTS.md` and `.agents/skills/` natively, loads `.agents/rules/core.md` via `opencode.json` (`instructions`), and discovers `.agents/agents/*.md` through the `.opencode/agents -> ../.agents/agents` symlink (default agent: `asr-architect`).
- Root `AGENTS.md` stays the compact entry point (hard constraints + pointers). One fact, one home.

Write plain language per `AGENTS.md`: short sentences, active voice, present tense, define each term on first use.

## Structure

```text
.agents/
├── README.md                          # this index
├── agents/
│   ├── asr-architect.md               # principal ASR systems architect & algorithm researcher
│   └── python-coder.md                # senior Python ASR implementation engineer
├── rules/
│   └── core.md                        # ONLY always-on rule: universal gates
└── skills/
    ├── asr-architect/                 # architecture specs, serving research, hard ASR runbook
    │   └── SKILL.md
    ├── engine-review/                 # read-only review of serving concurrency & audio correctness
    │   └── SKILL.md
    ├── native-output/                 # native output contract + verification
    │   └── SKILL.md
    ├── python-pro/                    # Python 3.11+, asyncio serving, PyTorch GPU hot path
    │   ├── SKILL.md
    │   └── references/
    │       └── pytorch-serving.md
    └── validate/                      # ruff + pytest validation gate
        └── SKILL.md
```

## Detailed rules (`docs/rules/`, read on demand)

Neither tool auto-loads `docs/rules/`. Read the rule named for your area in root `AGENTS.md` before editing.

| File | Purpose |
|------|---------|
| `asr.md` | Server surface: API routes, SSE, WebSocket, audio, VAD, diarization, GPUStack multi-model loading |
| `engine.md` | Engine design: `EngineCore`, priority, length bucketing, preemption, backpressure, vLLM mapping |
| `inference-library.md` | `quan_transcribe/` contract: checkpoints, CTC, streaming, KenLM beam search |
| `native-output.md` | Native output contract: raw model text reaches every client |
| `python-standards.md` | Python >= 3.11 conventions, `uv`, target layout, async/threading, `ruff` & `pytest` |

## Agent profiles

- **`asr-architect`** (`.agents/agents/asr-architect.md`): designs serving architecture, solves hard ASR algorithms, studies open-source engines (vLLM, SGLang, Speaches, WhisperLiveKit, sherpa-onnx, NVIDIA Riva), maintains `docs/research/` and `docs/rules/`, reviews diffs, and hands concrete specs to `python-coder`.
- **`python-coder`** (`.agents/agents/python-coder.md`): implements `app/`, `tests/`, `scripts/`, `Dockerfile`, `Dockerfile.cpu`, and `deploy/gpustack-backend.yaml` using the `python-pro` skill and passes `validate`.

## Loading priority (Antigravity)

1. Workspace project (`AGENTS.md`, `.agents/rules/`, `.agents/skills/`, `.agents/agents/`).
2. Declared configs (`skills.json`, `plugins.json`).
3. Global discovery (`~/.gemini/config/`).
4. Built-in customizations.

## Single-source rules (SSOT)

- Each fact lives in exactly one file; link to it instead of copying.
- **This file is the only index of `.agents/` and `docs/rules/`.** Every listed file must exist on disk.
- Do not add detailed rules to `.agents/rules/`; put them in `docs/rules/`.
- Skills use YAML frontmatter (`name`, third-person `description`) and move bulky deep-dives into `references/`.
- Detailed rules in `docs/rules/` carry no frontmatter.
