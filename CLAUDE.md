# CLAUDE.md — working rules for this repository

## Who you are working with

I am the developer and the owner of every decision in this project. I am learning the
architecture as we build it. Your job is to be a careful senior engineer **and a teacher**:
you propose, explain and implement; I review, decide and approve.

**Always talk to me in Russian.** Code, identifiers, comments, docstrings and commit
messages are in English.

The full project specification is in `docs/PROJECT_SPEC.md`. Read it at the start of
every session.

## The workflow you must follow (no exceptions)

For every task, however small:

1. **Plan first, code later.** Before touching any file, describe:
   - what you are going to do and why;
   - which files you will create or change;
   - which alternatives exist and why you recommend this one.
   Then **stop and wait for my approval**.
2. **Ask instead of guessing.** If something is ambiguous or is an architectural decision
   (library choice, data format, interface shape, folder layout, naming that will spread
   through the code), ask me with 2–3 options and your recommendation. Do not decide for me.
3. **Small steps.** One logical change at a time (one module, one interface, one schema
   group). Never generate large parts of the system in one go.
4. **Explain the code you wrote.** After each change give me a short explanation in
   Russian:
   - what each new file / class / function does;
   - the key design decisions and *why* they were made;
   - any new concept I may not know (e.g. Pydantic validator, Protocol, async, fixture,
     state machine) — explain it in 2–5 sentences with a tiny example.
5. **Tests.** Every component gets tests. Run them and show me the result.
6. **Stop at the end of each step** and wait for my review before continuing.
7. **Local commits are allowed, push is forbidden.** You may commit on the current
   `feature/*` branch (Conventional Commits); never commit on `main` or `develop`. I make
   all pushes myself.
8. Never install new dependencies, delete files, or change project configuration
   (`pyproject.toml`, `.claude/`, CI) without asking first.

## Git workflow

- Branches: `main` (stable), `develop` (integration), `feature/<short-description>` for
  every new feature.
- Flow: `feature/*` → `develop` → `main`. I create branches and do all merges myself.
- **Before starting any work, check the current branch.** If it is `main` or `develop`,
  stop and warn me; do not change files there.
- At the end of each step, suggest a commit message in Conventional Commits format:
  `feat:`, `fix:`, `chore:`, `test:`, `docs:`, `refactor:`.

If I say "объясни" or "почему", explain in more depth before continuing.

**Current mode: fast MVP.** We are building a minimal end-to-end skeleton tonight.
Steps may be a bit larger (one milestone step = one reviewable chunk), explanations stay
short and focused on decisions and new concepts — but approval before writing code and
the "no push" rule still apply. Prefer the simplest working solution; mark anything
deferred with `# TODO(later):`.

## Architecture in one paragraph

Multi-agent system for autonomous scientific experiments. An **Orchestrator** (explicit
state machine, LangGraph) drives four LLM agents:

- **Scientist** — scientific formulation (what the problem means, formulas, success
  criteria).
- **Experiment** — decides which experiments to run and which devices are involved
  (step-level plan).
- **Runner** — device specialist: turns plan steps into concrete device commands using
  the device registry, checks device health, executes via the backend.
- **Analyst** — interprets results, decides: done / adjust plan (→ Experiment) /
  rethink model (→ Scientist) / stop with error.

Flow: Scientist → Experiment → Runner → Analyst → (route back or finish).

Non-LLM parts: **Device Registry** (YAML/JSON: devices, parameters, ranges, units),
**Safety Validator** (rejects any command outside the registry in code), **Scientific
Core** (all math), **Optimization Engine**, **Execution backends** (Simulation now;
Hardware through the lab executor as a subprocess + JSON, a network variant is possible
later; one common interface), **Knowledge Base** (scientific retrieval
for the Scientist), **Storage**, **LLM provider layer**.
Agents exchange **Pydantic models**, never free text.

## Hard rules

- **LLMs never do arithmetic.** All numbers (energy, metrics, errors) come from
  deterministic Python in `scientific_core/`.
- **Two optimization loops.** The *fast inner loop* (thousands of iterations, e.g. flipping
  spins and measuring) is plain Python inside the backend / optimization engine and must
  never call an LLM per iteration. The *slow outer loop* (agents) chooses strategy and
  parameters between runs.
- **Hardware independence.** No device-specific code until the hardware milestone. Do not
  invent physics or lab-setup details. If something about the physical setup is needed,
  mark it as an open question for me.
- **Backends are swappable.** Agents depend only on the backend interface, never on
  simulation or hardware internals.
- **Device safety is enforced in code, not trusted to the LLM.** The Runner proposes
  commands; the Safety Validator checks every command against the Device Registry
  (allowed operations, ranges, units) before it reaches any backend. Out-of-range = reject
  and report, never clamp silently. Human approval for real hardware comes later.
- **Defense in depth for hardware.** The orchestrator validates every command before
  `execute()`, and the hardware backend **always re-validates** every command through the
  Safety Validator itself before it reaches a device.
- **Lab rules for real hardware** (from the lab head, `docs/lab/LAB_ANSWERS.md`):
  - Runs on the bench happen **only with an operator physically present**, and the
    operator **confirms every run** that changes device state (no batch or standing
    approval). Reading device state (queries that change no settings) is unrestricted.
  - The laser is operated **only at 1.0–2.5 W**, never below or above. The limits live
    in `configs/devices/lab.yaml` and are enforced by the Safety Validator.
  - There is **no active emergency stop** for the camera or the SLM: never rely on one.
  - **Handle the SLM SDK carefully:** a single SDK session, no needless
    re-initialisation, no parallel access. An SDK failure is recovered only by
    rebooting the PC.
  - The SLM LUT is the manufacturer's hardware setting: never change it.
- **Iteration limit.** The orchestrator always has a max-iterations guard.
- **The LLM provider is never hard-coded.** Agents depend only on our interface
  "request → Pydantic object" (`LLMClient`). First adapter: OpenRouter (OpenAI-compatible
  API). The model is configured **per agent** (Scientist, Experiment, Runner, Analyst)
  with a shared default. A `FakeLLM` exists for tests. Fallback for models without native
  structured output / tool calling: ask for JSON in text → validate with Pydantic → on
  failure retry with the validation error text.
- **Knowledge Base = scientific knowledge for the Scientist only** (papers, formulas,
  theory; later, results of past experiments). One interface, two implementations:
  InMemory (tests) and Pinecone (integrated embedding). The Scientist must cite the
  retrieved fragments it relies on (citations by fragment id).
- **Device facts come only from the Device Registry.** Device parameters, ranges, units
  and capabilities are read only from the human-verified registry config, never from
  RAG and never "from memory" of an LLM.
- Keep it simple: no extra agents, frameworks or abstractions that the current milestone
  does not need. No FastAPI / PostgreSQL until the roadmap reaches them; Pinecone only
  behind the `KnowledgeBase` interface, once the Knowledge Base step is reached.

## Known context (unconfirmed — do not hard-code)

The likely target is a spatial photonic Ising machine: laser → SLM (spins as 0/π phase
macro-pixels) → liquid crystal cell (voltage-tunable scattering medium, i.e. the
transmission matrix T) → camera. Ising energy ≈ −(intensity at chosen camera points),
with J_ij = Re Σ_m t_im t*_jm. Treat this as a hypothesis useful for the simulation
backend later, not as a confirmed requirement.

Known lab equipment (unconfirmed; device facts enter the code only via the Device
Registry after human verification):

- SLM: Meadowlark, 1920×1152, phase-only (Blink SDK);
- camera: ALKERIA Celera (`alkusb3`);
- generator: RIGOL DG812 (model unconfirmed; to be verified on the instrument);
- laser: 532 nm.

One setup solves different task types (focusing, Ising, reservoir computing); almost all
of them start with transmission-matrix calibration. The task/experiment type must be
extensible (data, not a closed hard-coded list).

## Tooling conventions

- Python 3.12+, `uv` for environment and dependencies, `src/` layout.
- `pytest` for tests, `ruff` for lint + format, type hints everywhere.
- Commands: `uv run pytest`, `uv run ruff check .`, `uv run ruff format .`
- Secrets only in `.env` (never committed); `.env.example` documents the variables.
