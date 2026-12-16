# selfimprove: an MLflow harness for self-improving agents

The framework from the *Self-Improvement & MLflow* blog series, packaged for **an agent you
bring**. Your agent's instructions become a versioned prompt in MLflow; its traffic becomes
traces; people and judges turn traces into signal; the signal becomes a regression suite with a
hidden holdout; and a candidate (written by you, an LLM analyst, an optimizer, or a coding agent)
ships only when the gate says it measurably helps.

```
        ┌──────── signal ────────┐     ┌──── store ────┐     ┌──── update ────┐
traces ─┤ human labels           ├─────▶ dataset       ├─────▶ candidate      ├──▶ gate ──▶ promote
        │ code checks · judges   │     │ (+ holdout,   │     │ instructions   │   (CI +     (alias
        └────────────────────────┘     │  provenance)  │     │ version        │   holdout)   move)
                                       └───────────────┘     └────────────────┘
```

| | what | where |
|---|---|---|
| **workflows** | the scheduled jobs from Part 3: score, triage, approve, align, improve, gate, monitor, cycle | `selfimprove/workflows/`, the `selfimprove` CLI, `.github/workflows/selfimprove-*.yml` |
| **notebooks** | the manual steps, one idea at a time, with the raw MLflow calls in the cells | `notebooks/` |
| **config** | bring your own agent, models, criteria and guardrails | `.env` (from `.env.example`), `examples/criteria.yaml` |
| **skill** | an agent skill that applies the framework with MLflow and the agent of your choice | [`../skills/`](../skills/README.md), at the repo root |

## Architecture

The harness sits between your agent and MLflow. For MLflow, the server, OpenClaw and Hermes in
detail, see [`docs/architecture.md`](../docs/architecture.md). Your agent only ever answers a question with the
instructions it is handed; everything around that call is the harness, and everything it decides
is stored in MLflow.

```mermaid
flowchart TB
  people(["You and your reviewers"])
  subgraph harness["selfimprove: CLI, cycle, GitHub Actions"]
    signal["Signal<br/>label · score · align"]
    storej["Store<br/>triage, then approve"]
    update["Update<br/>improve: analyst · MetaPrompt · GEPA"]
    gate["Gate<br/>gate · promote · monitor"]
  end
  queue[/"human queue file"/]
  subgraph mlflow["MLflow"]
    traces[("Traces + assessments")]
    dataset[("Evaluation dataset<br/>train + hidden holdout")]
    registry[("Prompt Registry<br/>instructions @production")]
    runs[("Runs<br/>one per job, gate scorecards")]
  end
  subgraph agent["Your agent"]
    adapters["adapter: python · http · command<br/>litellm · openclaw"]
    connector["OpenClaw MLflow connector"]
  end

  people -- "labels" --> signal
  people -- "decisions" --> queue
  people -- "promote" --> gate
  signal -- "verdicts" --> traces
  storej -- "reads failures" --> traces
  storej -- "approved tests" --> dataset
  storej -- "flagged tests" --> queue
  update -- "reads the train split" --> dataset
  update -- "new version, never promoted" --> registry
  gate -- "evaluates train + holdout" --> runs
  gate -- "moves the alias, or rolls back" --> registry
  registry -- "instructions" --> adapters
  adapters -- "one trace per call" --> traces
  connector -- "OpenClaw's own spans" --> traces
```

| MLflow piece | What the harness keeps there | Written by |
|---|---|---|
| Traces + assessments | one trace per agent call, tagged `si_source` (`production` or `eval`) and `si_prompt_version`; human, code and judge verdicts on it | `agents.run`, `label`, `score` |
| Prompt Registry | every version of the instructions, with `author`, `status`, `gate` and promotion tags; the `production` and `previous` aliases | `init`, `improve`, `promote`, `rollback`, `monitor` |
| Evaluation dataset | tests with provenance tags (`source`, `author`, `source_trace`) and a hash-chosen `split` | `init`, `approve`, `queue accept` |
| Runs | one run per job (`si.job`), with outcome, metrics and artifacts; the gate's nested evaluations | every job |

Job checkpoints are experiment tags (`si.checkpoint.<job>`). The only state outside MLflow is the
human queue file and the improvers' scratch workspaces.

### One `cycle`

`selfimprove cycle` runs the whole loop as one MLflow run, with each job nested inside it. The
scheduled GitHub Actions workflow runs the first five jobs nightly and the full cycle weekly.

```mermaid
flowchart LR
  score["score<br/>judges on new traces"] --> monitor["monitor<br/>undo a bad promotion"]
  monitor --> align["align<br/>judge vs people"]
  align --> triage["triage<br/>failures to themes to tests"]
  triage --> approve["approve<br/>merge, or queue for a person"]
  approve --> enough{"enough<br/>failures?"}
  enough -- "yes" --> improve["improve<br/>write a candidate"]
  enough -- "no" --> stop(["stop: no signal, no change"])
  improve --> gate["gate<br/>train + hidden holdout"]
  gate --> auto{"SI_AUTO_PROMOTE?"}
  auto -- "yes, and it passed" --> alias(["move @production"])
  auto -- "no" --> wait(["awaiting a person"])
  align -. "judge drifted and re-alignment failed" .-> halt(["halt: queue for a person"])
```

## Quickstart

First run `make setup` at the repo root ([Setup](../README.md#setup)). It builds the repo's one
venv (`../.venv`), with the harness installed, and creates `harness/.env` from `.env.example`.

```bash
source .venv/bin/activate       # from the repo root: puts selfimprove, mlflow and openclaw on PATH
cd harness                      # add ANTHROPIC_API_KEY (or another provider) to .env, or leave it empty
selfimprove doctor              # shows the config; checks that your agent loads (or: make doctor)
selfimprove init                # instructions v1 -> production; golden cases -> dataset
```

The defaults run the example agent (`examples/support_agent.py`, a support agent for a fictional
product with three seeded flaws). With no API key it falls back to a rule-based stand-in and code
checks, so every command and notebook still runs.

```bash
selfimprove replay examples/questions.txt --repeat 2     # a week of production traffic
selfimprove label                                        # you are the reviewer: p / f / s / q
make review                                              # ...or let three simulated reviewers do it (the repo's Python)
selfimprove score                                        # judges and checks on the new traces
selfimprove triage --force && selfimprove approve        # failures -> themes -> tests -> dataset
selfimprove improve                                      # the analyst writes a candidate
selfimprove gate --promote                               # ships only if it passes
selfimprove report                                       # the baseline numbers, the human queue
```

Or all of it, in order, as one run: `selfimprove cycle`.

### Labeling in the terminal: p / f / s / q

`selfimprove label` shows each unlabeled production trace: the question, the agent's answer, which
instructions version gave it, and what the judge thought, if it has scored it. Then it asks for a
verdict:

| key | meaning | what it records |
|---|---|---|
| `p` | **pass**: you'd accept this answer as it is | a `quality` = pass label from you; it asks `why?` for a one-line reason |
| `f` | **fail**: the answer is wrong | a `quality` = fail label, the reason, and, if you type it at `correct answer`, an `expected_response`. A failure with an expected response can become a dataset test. |
| `s` | **skip**: not sure, or not your call | nothing. The trace stays unlabeled and comes back next time. Any other key also skips. |
| `q` | **quit** | stops the session. Labels already given are kept. |

Your labels are the ground truth: `align` measures the judge against them, and `triage` turns fails
into themes and proposed tests. They're logged under your OS username; set `SI_REVIEWER=name` to
change it. One trace at a time: `selfimprove label TRACE_ID fail --why "..." --expected "..."`.
`make review` has three simulated reviewers do it for you.

### Looking at the data: the MLflow server

```bash
make server        # MLflow on http://127.0.0.1:5003, on the harness's sqlite store; leave it running
```

Run it in its own terminal. It serves whatever `MLFLOW_TRACKING_URI` points at (by default
`.selfimprove/mlflow.db`), so the UI shows the same traces, labels and prompts the CLI writes.
`selfimprove server --port 5010 --db some/other/mlflow.db` does the same with other settings, and
`make server STORE=.selfimprove/notebooks/mlflow.db` serves the notebooks' store. To have the harness
write through the server too (OpenClaw's connector needs this), set `MLFLOW_TRACKING_URI=http://127.0.0.1:5003`.

**If the page at :5003 doesn't show your traces**, another MLflow server probably holds the port
(an old `make ui`, or the notebooks' UI) and is showing a different store. `selfimprove server`
checks the port first and, if it's taken, tells you what is listening there and which experiments
it holds; stop that process or use `--port 5004`. To see what holds a port yourself:
`lsof -nP -iTCP:5003 -sTCP:LISTEN`.

### Starting over

```bash
make reset         # or: selfimprove reset
selfimprove init   # then register v1 and the golden cases again
```

`reset` lists what it will delete and asks you to type `reset`. It deletes everything under
`SI_STATE_DIR` (default `.selfimprove/`, which includes the notebooks' store), the sqlite database
if it lives elsewhere, and the `mlartifacts/` and `mlruns/` folders next to the harness. That's
every trace, label, dataset, prompt version, checkpoint and queued proposal. `selfimprove reset --yes`
skips the question. Stop `make server`, `make ui` and any notebook kernels first. If the store is an
MLflow server rather than a sqlite file, `reset` clears the local state only and tells you so.

## Bring your own agent

Set `SI_AGENT` and one target in `.env`:

| `SI_AGENT` | you provide | example |
|---|---|---|
| `python` | `def answer(question, instructions) -> str` (optionally `workspace`) | `SI_AGENT_TARGET=my_pkg.agent:answer` |
| `http` | a service: POST `{"input", "instructions"}` → `{"output"}` | `SI_AGENT_URL=http://127.0.0.1:8000/answer` |
| `command` | a CLI; `{input}`, `{instructions_file}`, `{workspace}` are filled in | `SI_AGENT_COMMAND=my-agent --system-file {instructions_file} --message {input}` |
| `litellm` | nothing: a chat model with the instructions as system prompt | `SI_AGENT_MODEL=anthropic:/claude-haiku-5-5` |
| `openclaw` | OpenClaw; the instructions become its `AGENTS.md` | `SI_AGENT_MODEL=anthropic:/claude-haiku-5-5` |

Then point `SI_INSTRUCTIONS_FILE` at the text that defines your agent's behavior and
`SI_CRITERIA_FILE` at what "good" means for it. `examples/hermes_agent.py` wraps Hermes Agent's
`AIAgent`; the same pattern wraps any SDK. Already tracing your agent yourself? Set
`SI_PRODUCTION_FILTER` and the harness reads those traces as production signal.

Personal agents are someone's real setup, so the adapters are isolated: OpenClaw runs against a
profile in `.selfimprove/openclaw/` (never `~/.openclaw`, never your gateway's port), Hermes against
a home in `.selfimprove/hermes/` with only `ANTHROPIC_API_KEY`, and the harness's MLflow store is a
local SQLite file unless you point `MLFLOW_TRACKING_URI` elsewhere.

For OpenClaw's own spans (each model call, each tool call, token usage), set
`SI_OPENCLAW_MLFLOW=1` with an HTTP `MLFLOW_TRACKING_URI` and run `selfimprove doctor`. It builds
the MLflow tracing plugin in [`connectors/openclaw-mlflow`](../connectors/openclaw-mlflow/README.md)
and installs it into the isolated profile. OpenClaw then logs a second trace per call to the same
experiment, linked by `openclaw.session_key`. The same `install.sh` connects your everyday OpenClaw
to MLflow.

## The verifier

`examples/criteria.yaml`, cheapest first:

```yaml
quality:            # the alignable judge: same name as the reviewers' feedback
  instructions: "... {{ inputs }} ... {{ outputs }} ..."
checks:             # code: regexes, word limits, required tool spans
  - {name: no_stale_policy, must_not_match: ['30[- ]day'], must_pass: true}
  - {name: looked_up_policy, requires_tool: lookup_policy}
grounded:           # span checks on a tool call, then a judge on the tool's output
  - {name: grounded_in_policy, tool: lookup_policy, requires_input: topic, instructions: "Does ..."}
guidelines:         # LLM judges from plain-English requirements
  - {name: leads_with_answer, guidelines: "The first sentence must directly answer ..."}
reference: [key_facts, correctness]     # need expectations; dataset only
python: my_pkg.scorers:SCORERS               # anything YAML can't express
```

Triage adds `theme_<slug>` judges to MLflow's scorer registry as failure themes are confirmed, so
the verifier grows with the evidence. `must_pass` scorers block any candidate that fails them on any row.

### A cheap first pass with Jev

Set `SI_FAST_JUDGE_MODEL=typesafe:/jev-latest` and `TYPESAFE_API_KEY` (MLflow 3.17+). Jev is a
decision model: a yes/no with a probability, no generated text, cheap enough to judge most
production traffic (Part 3, §3). The `quality` judge and the `grounded` checks then become a
cascade: Jev answers first, and verdicts whose pass probability falls inside `SI_FAST_JUDGE_BAND`
(default `0.5,0.8`) are re-judged by `SI_JUDGE_MODEL`, which writes the rationale. Every verdict
keeps `typesafe.probability` and `si.escalated` in its metadata.

* `selfimprove align` reports how often Jev agrees with people and where its misses fall, and
  suggests the narrowest band that contains every miss. You set the band; alignment (which needs
  rationales) applies to the text judge.
* `selfimprove online` samples Jev server-side at 100% into `quality_first_pass`; `selfimprove score`
  turns each of those into the loop's `quality` verdict, re-judging the uncertain ones.
* Jev's verdicts never become expectations, and triage ignores judge-only failures while the
  judge disagrees with people.

## Workflows

Each job is one MLflow run (tag `si.job`) with its outcome, metrics and artifacts.

| job | Part 3 | does | a person keeps |
|---|---|---|---|
| `score` | §3 | checks + judges (Jev first, if set) on new production traces, no re-run; re-judges the server's uncertain Jev verdicts; `online` registers judges for server-side sampling | golden cases, expectations |
| `triage` | §2 | checkpointed read of new failures; contradictions → queue; analyst themes + criteria; proposes tests | contradictions |
| `approve` | §6 | reproduces? near duplicate? under the theme cap? reviewer agent? merge or queue; registers theme judges | flagged tests, audit sample |
| `align` | §5 | judge-vs-human agreement on a held-out slice; aligns (MemAlign / SIMBA) and registers only if it helped; calibrates Jev's band | the threshold, the band |
| `improve` | §4 | candidate from `analyst`, `gepa`, `metaprompt`, `command` (a coding agent), or `--from-file` | accepting skill/tool changes |
| `gate` | §7 | candidate vs production on train + holdout; must-pass, margin, bloat; promotes if allowed | the margin; `SI_AUTO_PROMOTE` |
| `monitor` | §8 | rolls back a gate promotion if live failures rise by `SI_ROLLBACK_MARGIN` | rollback review |
| `cycle` | all | score → monitor → align → triage → approve → improve → gate | |
| `report` | §1 | traces in, themes out, tests generated, tests a person edited; the queue | |

The human queue (`selfimprove queue list | accept | edit | reject`) holds everything the
automation refuses to decide: reviewer contradictions, failures without an expected answer,
flagged tests, judge-only failures that need a label, halts, and the agent's own reports and
skill proposals (below).

### The agent's side: `selfimprove self`

With the [`self-improving-with-mlflow`](../skills/self-improving-with-mlflow/SKILL.md) skill, a
deployed OpenClaw takes part in its own loop. It runs four commands, each printing one JSON object:
`self status` (its version, last gate, live failure rate), `self note` (a user corrected it: a
`self_reported` note plus a `self_report` queue item, which only becomes a label when a person
accepts it), `self recall` (the confirmed lessons that fit a request) and `self propose` (an
AGENTS.md candidate for the gate, or a skill change for a person). The owner runs
`self lessons` (build the lessons pack from confirmed train-split failures, as a candidate),
`self sync` (write production into the live workspace) and `self setup` (an isolated OpenClaw
profile whose exec allowlist reaches only those four commands). See
[the operator guide](../skills/self-improving-with-mlflow/references/operator.md).

Guardrails (`.env`): `SI_TRIAGE_THRESHOLD`, `SI_TESTS_PER_THEME_CAP`, `SI_HOLDOUT_FRACTION`,
`SI_AGREEMENT_THRESHOLD`, `SI_MIN_ALIGNMENT_TRACES`, `SI_PROMOTION_MARGIN`, `SI_MAX_PROMPT_GROWTH`,
`SI_ROLLBACK_MARGIN`, `SI_FAIL_THRESHOLD`, `SI_MIN_TRACES`, `SI_AUTO_PROMOTE`.

### Scheduling

`.github/workflows/` at the repository root:

* `selfimprove-offline.yml`: the whole loop offline on every change to `harness/` (no keys)
* `selfimprove-regression.yml`: every dataset row as an `@mlflow.test` case on pull requests
* `selfimprove-loop.yml`: nightly score/monitor/align/triage/approve, a weekly `cycle`, and a
  manual trigger for any job

The last two are off until you set the repository variable `SELFIMPROVE_ENABLED=true`, the secret
`MLFLOW_TRACKING_URI` (a server with a database backend, shared with production), and a provider
key. Promotion stays with a person unless `SI_AUTO_PROMOTE=true`.

## Notebooks

| notebook | blog | shows |
|---|---|---|
| [00 · Bring your agent](notebooks/00_bring_your_agent.ipynb) | Pt 2 §1 | the adapter contract, the Prompt Registry, one trace per request, traffic |
| [01 · Signal](notebooks/01_signal.ipynb) | Pt 1 §2, Pt 2 §1, Pt 3 §3 | `log_feedback`/`log_expectation`, checks, Jev first pass, grounded span checks, Guidelines, `make_judge`, `evaluate()` on existing traces |
| [02 · Store](notebooks/02_store.ipynb) | Pt 2 §2 | dataset from labeled failures, dedupe, golden cases, hash-based holdout, provenance |
| [03 · Update and gate](notebooks/03_update_and_gate.ipynb) | Pt 2 §3-4 | a hand-written v2, side-by-side evaluation, the gate, `@mlflow.test`, promotion |
| [04 · Triage and approve](notebooks/04_triage_and_approve.ipynb) | Pt 2 §5-6, Pt 3 §2, §6 | reviewer disagreement, the failure report, themes, the approver, the human queue, the four numbers |
| [05 · Verifier and optimizer](notebooks/05_verifier_and_optimizer.ipynb) | Pt 3 §3-5, §7 | judge agreement and alignment, calibrating Jev's band, online scoring, `optimize_prompts`, the holdout margin |
| [06 · The loop runs itself](notebooks/06_automate.ipynb) | Pt 3 | `cycle()`, auto-promotion, rollback, scheduling, what stays with a person |

```bash
make notebooks        # JupyterLab on notebooks/ with the "Python (self-improving-agents)" kernel
```

They share one store in `.selfimprove/notebooks/` (notebook 00 starts it fresh), separate from the
CLI's. A live pass on the default models (Claude Haiku 5.5 agent, Claude Opus 5.5 judges) costs a
few dollars, most of it in notebooks 03 and 05.

## The skill

Both skills live at the repo root, in [`skills/`](../skills/README.md): `self-improving-agent`
teaches a coding agent to apply this harness, its workflows and the OpenClaw connector, and
`self-improving-with-mlflow` is loaded by OpenClaw itself to use the `selfimprove self` commands.

## Layout

```
selfimprove/
  config.py        .env -> settings            agents/       adapters + the traced entry point
  instructions.py  Prompt Registry, promote, rollback
  traces.py        queries, assessment conventions
  signals.py       the verifier from criteria.yaml + theme judges
  store.py         dataset, holdout, checkpoints, the human queue
  improvers.py     failure report, analyst, optimizers, coding agent
  approver.py      approval checks                gate.py      scorecards + promotion rules
  feedback.py      human labels, review queues    workflows/   the scheduled jobs (+ deployed.py)
  agentside.py     `selfimprove self` commands the agent runs   lessons.py  the lessons pack
  cli.py           `selfimprove <command>`
examples/          the support agent, its instructions, criteria, golden cases, reviewers, Hermes
notebooks/         the walkthrough
tests/             offline loop (CI) + the regression suite (SI_REGRESSION=1)
```

## Notes

* Requires MLflow 3.17.2 or later (TypeSafe/Jev judges). `EvaluationResult.passed` treats
  expectation columns as assertions, so the gate and the regression suite check scorer columns
  only (`gate.scorer_failures`).
* The regex answer key is the expectation `key_facts`, not `expected_facts`: MLflow's
  Correctness judge reads `expected_facts` and refuses rows that also have `expected_response`.
  The scorer that checks it is named `has_key_facts`: in `evaluate()`'s `result_df`, a feedback
  with the same name as an expectation comes back as NaN, so the gate would skip those rows.
* litellm 1.106.1 imports `mcp` without depending on it, so the harness stays below 1.106. Some
  litellm versions can deadlock in a finalizer at interpreter exit; the CLI flushes MLflow's
  trace queue and exits immediately, so scheduled jobs never hang after finishing.
* Code `@scorer`s cannot be registered for server-side sampling on open-source MLflow; `score`
  runs them, and `online` registers only the LLM judges.
