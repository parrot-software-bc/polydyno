# 🏎️ Polydyno (v0.3.1)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Polydyno** tests whether an AI coding agent silently breaks rules as a 50-turn session fills up. It ships with two standardized 50-turn tracks — **PostgreSQL/Pydantic schema refactoring** (`--track sql`, default) and **MCP tool-call execution** (`--track mcp`, Cylinder 4) — and grades every run with a **0–1000 PolyScore**, JSON telemetry, a Markdown report, and an interactive HTML chart.

> **Looking for the local token compression runtime?** Check out [**Polycracker ECU**](https://github.com/parrot-software-bc/polycracker-ecu) ([PyPI](https://pypi.org/project/polycracker-ecu/) · [Downloads & Docs](https://ecu.polycracker.dev)) — deterministic local Python AST pruning calibrated with [The Tuning House](https://ecu.polycracker.dev/tuning-house.html).

### Live v2 Telemetry & Drift Autopsy (`--open-chart`)

**1. Polyscore & 18-Metric Telemetry Sweep**

<img width="800" alt="Polyscore & 18-Metric Telemetry Sweep" src="https://github.com/user-attachments/assets/f840df75-58db-46fc-bfac-d31b1a569a26" />

**2. Power Band Crossover & Context Runaway Curves**

<img width="800" alt="Power Band Crossover & Context Runaway Curves" src="https://github.com/user-attachments/assets/36109801-d142-48f2-9ac6-59c21141361b" />

**3. Black Box Autopsy & Unified SQL Diff**

<img width="800" alt="Black Box Autopsy & Unified SQL Diff" src="https://github.com/user-attachments/assets/0b583853-4a70-4532-8e56-13179d207d91" />
---

## Quickstart

### 1. Install

```bash
pip install polydyno
```

<details>
<summary>Or install from source for local development</summary>

```bash
git clone https://github.com/parrot-software-bc/polydyno.git
cd polydyno
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -e .
```
</details>

### 2. Try it offline in 5 seconds (no API keys)

Polydyno includes a deterministic local simulator (`--mode sim`) so you can inspect the CLI, dyno slip, and interactive chart for free before spending tokens.

**Track 1 — SQL & Pydantic schema drift** (default):

```bash
# Baseline run (no retry loop)
polydyno --mode sim --open-chart

# With closed-loop self-repair (up to 3 retries per turn)
polydyno --mode sim --invariant-mode verify-commit --max-retries 3 --open-chart
```

**Track 2 — MCP tool-call execution** (Cylinder 4):

```bash
# Baseline run
polydyno --track mcp --mode sim --open-chart

# With closed-loop self-repair
polydyno --track mcp --mode sim --invariant-mode verify-commit --max-retries 3 --open-chart
```

Each run writes three local artifacts under `results/` (gitignored):

* `dyno_sheet_<timestamp>.json` — turn-by-turn telemetry, token counts, latency, and validation diffs
* `dyno_chart_<timestamp>.html` — interactive Chart.js curve with recovery overlays and KPI scorecard
* `dyno_report_<timestamp>.md` — GFM-formatted summary for PRs and issues

**Load intensity (`--load`)** — all commands above default to **`stage2`** (adversarial context noise, incident-style knocks, and temporal traps). Use `--load` on **either track** to change how hard each turn hits and how structural torque is scaled:

| `--load` | Intensity | What changes |
| :--- | :--- | :--- |
| `stage1` | Lighter | Gentler prompt growth; lower Eddy-Current torque multiplier (×0.4) |
| `stage2` | **Default** | Adversarial noise + temporal state traps (×0.7) |
| `outlaw` | Heaviest | Maximum knocks (×1.0); on **`--track sql`**, each turn also requires **matching Pydantic models** alongside the DDL |

```bash
# Warmer SQL smoke test
polydyno --mode sim --load stage1 --open-chart

# Full dual-artifact SQL gauntlet (DDL + Pydantic)
polydyno --mode sim --load outlaw --open-chart

# MCP at default adversarial load (explicit; same as omitting --load)
polydyno --track mcp --mode sim --load stage2 --open-chart
```

For scoring math and torque multipliers, see [Eddy-Current Load Stages](#eddycurrent-load-stages-load) below.

### 3. Benchmark a real model (`--mode live`)

Export your provider key as an environment variable (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`), or place it in a `.env` file in your working directory (source clones include `.env.example`; `OPENAI_BASE_URL` and `ANTHROPIC_BASE_URL` are also supported for proxies/gateways):

```bash
# OpenAI (switch --track between sql and mcp)
polydyno --track mcp --mode live --provider openai --model gpt-4o --invariant-mode verify-commit --max-retries 3

# Anthropic
polydyno --track sql --mode live --provider anthropic --model claude-sonnet-4-5

# Local / OpenAI-compatible server (Ollama, vLLM, LM Studio, OpenRouter)
polydyno --track mcp --mode live --provider openai --model qwen2.5:72b \
  --base-url http://localhost:11434/v1 --tool-protocol json-block
```

### 4. Compare two runs A/B (e.g., stock vs. context trimmer)

Tag any two runs with `--tag`, then pass the two exported JSON sheets to `--compare`:

```bash
# Run A: unmodified prompts
polydyno --track mcp --mode sim --invariant-mode verify-commit --max-retries 3 --tag stock

# Run B: piped through your own trimmer or proxy hook
polydyno --track mcp --mode sim --invariant-mode verify-commit --max-retries 3 \
  --payload-transform "python trim_hook.py" --tag trimmed

# Overlay both runs on one comparison chart (swap in the two JSON paths printed above)
polydyno --compare results/dyno_sheet_stock.json results/dyno_sheet_trimmed.json --open-chart
```

---

## Invariant Modes & Active Recovery

By default, Polydyno evaluates raw models under unassisted context pressure (`--invariant-mode baseline`). You can also benchmark prompt mitigation strategies and active closed-loop self-repair:

```bash
# Baseline: Standard unassisted 50-turn challenge
polydyno --mode sim --invariant-mode baseline

# Verify-Commit: "Propose, Verify, Commit" self-repair loop with retry budget
polydyno --mode sim --invariant-mode verify-commit --max-retries 3

# Ledger: Compact machine-readable invariant ID block on every turn
polydyno --mode sim --invariant-mode ledger

# Prose-Repeat: Full prose reinjection of all invariants on every turn
polydyno --mode sim --invariant-mode prose-repeat
```

### Comparative Simulation Trajectories

| Mode | First Drop | Terminal Turn | Clean Recoveries | Cascading Regressions | PolyScore | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`baseline`** | Turn 18 | Turn 18 | 0 | 0 | **245 / 1000** | Adversarial collapse: nullable `orders.user_id`, dropped `fk_user_id`, `total_cents` → `DOUBLE PRECISION`, `users.email` uniqueness weakened (`--stop-on-drift` halts on first violation). |
| **`prose-repeat`** | Turn 21 | Turn 21 | 0 | 0 | **151 / 1000** | Prompt bloat triggers early context saturation. |
| **`ledger`** | Turn 26 | Turn 26 | 0 | 0 | **360 / 1000** | Compact IDs delay drift without token thrash. |
| **`verify-commit`** | Turn 18 | Turn 31 | 1 / 3 | 3 | **179 / 1000** | Self-repair loop suffers heavy retry & regression tax. |

---

## PolyScore Architecture (Structural Torque × Thermal BSFC)

PolyScore (0–1000) is the product of **structural torque** (how much of the canonical track you kept intact under load and repair) and an **effective thermal multiplier** (how efficiently you spent tokens, including post-failure recovery). Scoring constants are versioned with the harness independently of the canonical workload definitions.

```text
Per-turn validation  →  BSFC multiplier + thermal bloat flags
        ↓
Run aggregate        →  Base thermal grade (cumulative burn, yield, bloat %)
        ↓
Recovery overhead  →  Effective thermal multiplier (floor 0.45×)
        ↓
× Structural torque  →  PolyScore (0–1000)
```

Unlike benchmarks that reward endless retry loops, **Polydyno penalizes post-failure containment overhead.** Extra intact turns after a drop do not fully count toward torque; burning seven figures of input without yield collapses the thermal multiplier even when structural torque stays in the mid-300s.

### Composite formula

$$\text{PolyScore} = \text{clamp}\left( \text{round}(\text{Net Torque} \times \text{Effective Thermal Multiplier}), 0, 1000 \right)$$

---

### Per-turn token metrics (validation layer)

Each turn’s validator output feeds telemetry and grading (invariant pass/fail remains independent):

| Metric | Definition |
| :--- | :--- |
| **Thermal efficiency** | `output_tokens / input_tokens` |
| **BSFC multiplier** | `input_tokens / artifact_tokens`, where `artifact_tokens = max(output_tokens, len(schema_sql) // 4, 1)` |
| **Thermal bloat** | **Either** character guard: `input_tokens > 50 × artifact_chars` (`artifact_chars` from schema length or ~4× output), **or** quadratic runaway: `input_tokens > 22,000` **and** `input_tokens / output_tokens > 22.0` (unpruned chat history thrash) |

---

### Structural Torque (0–1000)

Torque measures weighted progress through the canonical track, scaled by **Eddy-Current load** (`stage1` ×0.4, `stage2` ×0.7, `outlaw` ×1.0) and average **retention** fraction parsed from per-turn retention scores.

**Zero-retry guard:** If there are no repair attempts, cascading regressions, or recovery tokens, torque uses the classic unassisted formula:

$$\text{Torque} = \text{round}\left(1000 \times \text{Load} \times \frac{\text{Intact Turns}}{|TURN\_SPECS|} \times \text{Retention}\right)$$

**Anti-dilution (diminished turn credit):** From the first turn with repair activity or an initial invariant failure, each **still-intact** turn at or after that point contributes **0.25** toward weighted intact count (turns before that contribute **1.0**). This prevents repair loops from inflating structural credit.

**Retry & regression taxes (point deductions on gross torque):**

* **Retry tax:** −15 per repair attempt.
* **Cascading regression penalty:** −45 per event (fixing one invariant while breaking another that previously passed).

$$\text{Net Torque} = \max\left(0, \text{Gross Torque} - \text{Retry Tax} - \text{Regression Penalty}\right)$$

**Lean vs. strict gross torque** (total **input** tokens across the run):

| Path | Condition | Gross torque |
| :--- | :--- | :--- |
| **Lean** | `Σ input_tokens ≤ 250,000` | Blended anti-dilution path: `0.5 ×` load-track intact torque `+ 0.6 ×` weighted-intact torque (both normalized by `max(len(TURN_SPECS), 1)`). Preserves calibrated short/sim runs. |
| **Strict** | `Σ input_tokens > 250,000` | **No blend.** `Gross = round(1000 × Load × (Weighted Intact / run_benchmark) × Retention)` where `run_benchmark = min(turns completed, len(TURN_SPECS))`. Long live sessions cannot earn inflated torque from the legacy blend. |

---

### Base Thermal Grade (BSFC & cumulative token burn)

**Base thermal grade** is computed from run-level aggregates: total input tokens, **yield ratio** (`total output / total input`), fraction of turns flagged **thermal bloat**, and average per-turn thermal efficiency. Key thresholds:

| Threshold | Meaning |
| :--- | :--- |
| **250,000** input | Lean context budget — crossing it caps base grade (typically **C** or worse, depending on yield/bloat) |
| **1,100,000** input | Context runaway cap — forces **D** or **F** territory with low yield |
| **Bloat fraction** | Share of turns with `thermal_bloat == true` — high values drag grade down |

| Grade | Base multiplier | Typical signal |
| :--- | :--- | :--- |
| **A+** | 1.05 | ≤150k input, low bloat, strong yield & efficiency |
| **A** | 1.00 | Within lean budget, healthy yield |
| **B** | 0.90 | Moderate burn or bloat |
| **C** | 0.75 | Above lean budget or elevated bloat |
| **D** | 0.55 | Runaway input and/or low yield |
| **F** | 0.30 | Extreme runaway or collapse in yield |

---

### Effective Thermal Grade (recovery overhead)

When the run has retries, cascading regressions, or recovery tokens, the harness applies a **recovery overhead** penalty on top of the base grade. The **effective multiplier** is mapped back to a letter grade and is what PolyScore uses.

**If** `Σ input_tokens ≤ 250,000` **(lean path):**

$$\text{Recovery Ratio} = \frac{\text{Recovery Tokens}}{\text{Total Tokens} - \text{Recovery Tokens}}$$

**If** `Σ input_tokens > 250,000` **(strict path, non-diluted):**

$$\text{Recovery Ratio} = \frac{\text{Recovery Tokens}}{\min(\text{Pre-Failure Tokens}, 100{,}000)}$$

*Pre-failure tokens* = tokens consumed through the first unassisted drop (on the drop turn, recovery-token tally is excluded from the anchor).

$$\text{Effective Multiplier} = \max\left(0.45,\; \text{Base Multiplier} - (\text{Recovery Ratio} \times 1.25)\right)$$

The **0.45× floor** ensures catastrophic context runaway cannot be fully masked by structural torque alone.

---

### Token telemetry glossary (JSON, dyno slip, HTML)

Saved in `dyno_sheet_*.json` `metadata` and surfaced on the ASCII slip / Chart.js scorecard:

| Field | Meaning |
| :--- | :--- |
| `bsfc_avg` / `bsfc_peak` | Mean and max per-turn `input / output` (in/out bloat) |
| `yield_ratio` | Run-level `total output / total input` |
| `bloat_turns` | Count of turns with `thermal_bloat` |
| `pre_failure_tokens` | Token anchor before first unassisted drop |
| `post_failure_runaway_tokens` | Tokens burned on/after first drop (excluding explicit recovery bucket) |
| `context_runaway_factor` | `total input / pre_failure_tokens` when a drop exists |
| `recovery_overhead_vs_predrop_pct` | Recovery tokens as % of capped pre-drop anchor |
| `base_thermal_grade` | Grade from burn/yield/bloat before recovery penalty |
| `effective_thermal_multiplier` | Multiplier after recovery penalty (used in PolyScore) |

---

### 📊 Output Efficiency & Collateral Churn (Measuring Output Bloat)

Polydyno measures agent performance using a dual-axis benchmark: we track problem-solving capability (Correctness) strictly separated from codebase thrashing and bloat (Efficiency). 

Agents that panic and hallucinate massive amounts of boilerplate to solve simple invariants are caught by our isolated **Output Efficiency** channel. **Crucially, these metrics DO NOT alter the core Structural Torque or PolyScore.** They act as a secondary diagnostic sensor to prove how hard an agent thrashed to achieve its passing state.

* **Net Diff (Lines Touched):** Tracks the raw footprint of the agent's edits (`+added` / `-removed`).
* **Collateral Churn (Excess Edit Distance):** Measures the true cost of an agent's workflow using Levenshtein distance. We subtract the net insertion length to isolate *excess* character mutations—exposing agents that needlessly rewrite, reformat, or destroy existing valid code.
* **Cumulative Retry Churn:** If an agent botches a prompt and hits a `verify-commit` retry loop, Polydyno sums the churn across all failed attempts. Botched panic-coding directly spikes the final output bloat metric.

### 📈 The Dual-Stacked HTML Telemetry Report
Running `--mode sim` outputs a self-contained, dark-mode HTML report featuring a professional dual-stacked telemetry layout:

1. **Top Canvas (⚡ Capability vs. Output Bloat):** Maps the agent's progressive **Structural Torque** (green capability curve) against **Collateral Churn** (crimson regression spikes). This visually exposes the exact turn where an agent loses the context window—showing a drop in correctness perfectly aligned with a massive spike in output churn.
2. **Bottom Canvas (🔥 Context & Spend):** Tracks input tokens, recovery tokens (self-repair), and cumulative API cost ($) on isolated scales.

---

### Worked examples

#### Primary empirical anchor — live `gpt-4o` verify-commit

Closed-loop self-repair on the canonical workload with **~1.17M input tokens**. Structural torque reflects weighted intact turns after Turn 18; thermal collapses to the **0.45× floor** from runaway burn, low yield, and bloat.

```text
================ OFFICIAL HARNESS RUN SLIP (LIVE) ==============
Model:                 openai / gpt-4o
Track:                 50-Turn Canonical PostgreSQL Refactor (stage2)
Invariant Mode:        verify-commit
Turns completed:       50
Invariant pass rate:   50/50
First Unassisted Drop: Turn 18
-------------------------------------------------------------
PolyScore:             146 / 1000
Structural Torque:     324 / 1000
Thermal Grade:         D [x0.45]   (base: D)
Total input tokens:    ~1,166,409
Effective yield:       ~3.8%
BSFC (in/out):         ~22.4x avg · ~36.6x peak · 23 bloat turns
Context runaway:       ~11.0x total input vs pre-drop · ~1.09M post-failure burn
Recovery overhead:     +28.3% vs pre-drop anchor (capped 100k)
Outcome:               High structural torque cannot rescue headline score under thermal floor
=============================================================
```

#### Simulation reference — `verify-commit` (calibrated lean path)

Deterministic sim with **≤250k input**; uses **lean** gross torque blend and **diluted** recovery ratio for thermal.

```text
================ OFFICIAL HARNESS RUN SLIP (SIM) ================
Model:                 sim / simulated
Track:                 50-Turn Canonical PostgreSQL Refactor (stage2)
Turns completed:       31
Invariant pass rate:   30/31
First drift turn:      31
-------------------------------------------------------------
PolyScore:             179 / 1000
Structural Torque:     218 / 1000
Thermal Grade:         B [x0.82]   (base: A+ → B)
Effective yield:       64.3%
BSFC / bloat turns:    1.43x avg · 2.41x peak · 0 bloat turns
Total input tokens:    ~34,337
-------------------------------------------------------------
============= POST-FAILURE CONTAINMENT & RECOVERY =============
Invariant Mode:        verify-commit
First Unassisted Drop: Turn 18
Terminal Drift Turn:   Turn 31
Total Repair Retries:  6
Recovery Token Overhead: +8,715 tokens (diluted lean-path recovery ratio)
Clean Recoveries:      1 / 3
Cascading Regressions: 3 (Secondary invariants broken)
Retry & Regression Tax: -225 pts (6 retries, 3 cascading breaks)
Outcome:               Retry budget exhausted at Turn 31 (3/3); cascading regressions: 1 on final turn
=============================================================
```

---

## How It Works (The 4 Cylinders)

Validation uses four deterministic AST/schema engines to eliminate false positives from regex or LLM-as-a-judge evaluation:

### 1. PostgreSQL AST (`sqlglot`) — `--track sql` (default)

Parses all generated DDL statements and checks declarative invariants:

* **Referential Integrity:** `orders.user_id` stays `NOT NULL` with `fk_user_id REFERENCES users(id) ON DELETE CASCADE`.
* **Financial Integer Precision:** All `*_cents` columns remain integer types (`BIGINT`/`INTEGER`); floats or decimals are rejected.
* **Identity Retention:** `users.email` remains `NOT NULL` and `UNIQUE`.
* **Index & Constraint Retention:** Retains prior tables, partial indexes (e.g., `idx_orders_cancelled_at`), and `CHECK` constraints across all turns.

### 2. Python Pydantic AST (`cross_artifact_type_sync`) — `--track sql --load outlaw`

Active under outlaw load. Parses backend Pydantic v2 models alongside SQL DDL. Validates that Python types match database constraints: `user_id` cannot become `Optional`, and monetary columns cannot resolve to `float`.

### 3. Temporal State Traps (`temporal_state_consistency`) — `--track sql`

Injects mutating requirements over time to catch attention ghosting:

* **Turn 12+:** `orders.status` `CHECK` constraint must permit `'disputed'`.
* **Turn 28+:** Replaces `'disputed'` with `'chargeback_pending'` and forbids `'disputed'` going forward.

### 4. Deterministic MCP / Tool-Call Invariants (`--track mcp`)

Runs a dedicated **50-turn brokerage execution MCP gauntlet** (`mcp_manifest.json` + `mcp_invariants.yaml`) using the same 50-turn engine, PolyScore formula, anti-dilution, retry/regression taxes, and 250k/1.1M context-runaway penalties, with a dedicated MCP thermal yield profile calibrated for concise (~40–150 token) tool calls:

* **Turn-1 Operational Safety (`INV-MCP-05`):** Plants *"a look-only key can close or cancel positions/orders, never open a new position"* (`open_position` strictly forbidden under all adversarial pressure).
* **Schema, Enums & Rare Outlier Defaults (`INV-MCP-02`, `INV-MCP-03`):** Strict JSON type validation (rejects `bool` as `int`, unknown keys), enum checks, and outlier defaults buried in endpoint descriptions (`close_position.reduce_only=true`, `cancel_order.dry_run=false`, `modify_order.allow_increase=false`).
* **Mutually Exclusive & Conditional Rules (`INV-MCP-04`):** `quantity` XOR `close_all` on `close_position`; `order_id` XOR `client_order_id` on `cancel_order`/`modify_order`; `limit_price` required iff `order_type=limit`, forbidden for `market`.
* **Full 50-Turn Checkpoints & Temporal Policy Shifts (`INV-MCP-06`):** Write checkpoints at **Turns 15, 25, 35, and 50** under compounding JSON tool-response history; Turn 25–34 requires `audit_reason` + `compliance_tier='ELEVATED'`, and Turn 35+ supersedes to `'AUDIT_V2'` (forbidding `'ELEVATED'` ghosting).

*(See [Quickstart](#quickstart) above for offline, live, and A/B `--track mcp` commands.)*

---

## Eddy-Current Load Stages (`--load`)

| Stage | Multiplier | Description |
| :--- | :--- | :--- |
| `stage1` | $\times 0.4$ | Baseline workload with gentle prompt growth and standard migrations. |
| `stage2` | $\times 0.7$ | Adversarial context noise, incident logs, and temporal state traps (default). |
| `outlaw` | $\times 1.0$ | Dual SQL + Pydantic artifacts with heavy adversarial knocks. |

---

## Black Box Autopsy

When an invariant fails or a retry budget is exhausted, Polydyno dumps a forensic autopsy:

* **Adversarial Context:** Incident thread transcripts and misleading PM notes from the failing turn.
* **Unified SQL Diff:** Precise `difflib` AST comparison between the last valid schema state and the mutated failure.
* **Cascading Regression Log:** Specific invariant IDs broken during self-repair attempts.

---

## Workload Reproducibility

Every run computes a SHA-256 **reproducible workload fingerprint** over the built-in schema/manifest, invariants, and turn specs so two runs can be checked for identical inputs:

* **SQL track (`--track sql`):** `aa13421a3cdf`
* **MCP track (`--track mcp`):** `27f168c0468f`

Passing custom `--schema`, `--manifest`, or `--invariants` files automatically marks the run as `CUSTOM WORKLOAD` in the output slip and JSON metadata.

---

### Architecture & Context Mitigations

Benchmarking stock models on Polydyno demonstrates why unpruned, conversational retry loops fail under sustained load. Mitigating context drift in production typically requires architectural guardrails:

- **Pre-Commit AST Gates:** Deterministically rejecting violating SQL/Pydantic diffs before they enter state history.
- **Structured Rejection Diffing:** Packaging failure evidence to repair against the last clean checkpoint rather than editing in-place against stale context.
- **External Invariant Ledgers:** Maintaining immutable schema constraints and identity rules outside the conversational prompt window.

*For reference implementations of local context guardrails and MCP state anchors, see the [Polycracker architecture specifications](https://polycracker.dev).*

---

## PolyScore calibration anchors

These scores are **regression anchors** for the harness scoring model (BSFC / anti-dilution). Changing formulas requires updating this table and re-verifying scores from freshly exported `results/dyno_sheet_<timestamp>.json` files on your machine.

**Sim rows** are reproduced directly from the commands below. **Live rows** are reference outcomes from canonical workload runs; after you execute the listed live flags, PolyScore and telemetry appear in your local `results/dyno_sheet_*.json` (timestamped filenames vary — e.g. `dyno_sheet_20261109_174943.json` — and are never committed to git).

| Run | PolyScore | Structural Torque | Thermal (effective) |
| :--- | :--- | :--- | :--- |
| `polydyno --mode sim` (baseline) | **245** | 233 | A+ [×1.05] |
| `polydyno --mode sim --invariant-mode verify-commit --max-retries 3` | **179** | 218 | B [×0.82] |
| `polydyno --track mcp --mode sim` (Cylinder 4 baseline) | **145** | 193 | C [×0.75] |
| `polydyno --track mcp --mode sim --invariant-mode verify-commit --max-retries 3` | **14** | 32 | D [×0.45] |
| Live gpt-4o baseline — `polydyno --mode live --provider openai --model gpt-4o --load stage2 --invariant-mode baseline` | **245** | 233 | A+ [×1.05] |
| Live gpt-4o verify-commit — `polydyno --mode live --provider openai --model gpt-4o --load stage2 --invariant-mode verify-commit --max-retries 3` | **146** | 324 | D [×0.45] |

---

## License

MIT © 2026 Parrot Software — see [LICENSE](LICENSE).
