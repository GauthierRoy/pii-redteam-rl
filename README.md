# pii-redteam-rl — RL-guided synthetic data for robust PII detection

A small LLM attacker (Qwen3.5-2B + LoRA, trained with GRPO) writes short messages that contain a
requested person's name; a frozen ModernBERT name detector scores them, and the attacker is
rewarded when the detector misses the name. The texts it learns to write become augmentation
data for retraining the detector.

**Primary question:** does RL-generated augmentation improve held-out person-name detection more
than ordinary generation, templates and generate-and-filter, at a matched budget?
Secondary: name disparities (M11); engineering: generation cost (plan S00–S05).

Read first:
- `PROJECT_PLAN.md` (plan v1.3, milestones M00–M13), `AGENT_START_HERE.md`
- `STATE.md` (session log, newest sections first), `EXPERIMENTS.yaml` (every run, with metrics)
- `docs/DECISIONS.md` (D01–D25), `docs/LIMITATIONS.md` (read before quoting any result; L1: the
  detectors were trained with B/I tags, read as PERSON / not-PERSON since D25)

## Status (2026-12-04)

Last run: 2026-11-25 (LLM-writer board v2). Nothing has run since. All results are pilots: one
seed, development sets only. The final evaluation set is locked and has not been used.

### Progress

| Milestone | State | What exists |
|---|---|---|
| M00–M05 | done | scaffold, data splits, base detector, request banks, attacker prompt |
| M06 | done (pilot) | template, plain-generation and generate-and-filter baselines, matched to each RL set |
| M07 / M07b | done | reward; target detector frozen (`d1-frozen-d1v2-20261110-075731`) |
| M08 | done (pilot) | RL attacker on Modal (TRL GRPO + colocated vLLM); exploits found and gated (D18–D25); 1000-step attack |
| M09 | done (pilot) | RL augmentation sets `rl_aug_v1`, `rl_aug_v2` (316 rows each) |
| M10 | **in progress** | retraining round 1 and round 2 done; LLM-writer attack done (3 writers × 200 steps); LLM-writer retraining, RL + gf mix, seeds and final comparison not done |
| M11 | not started | name disparities |
| M12 | not started | generalisation, ablations |
| M13 | not started | write-up and handoff |

### Where it stands

- **Round 1 was a draw.** RL found "Dear …" letters (72% missed); retraining on RL texts closed
  it (0%), but generate-and-filter nearly matched (1.7%), since base-model text already has them.
- **Round 2: RL finds weaknesses the baselines cannot fix.** In round 2 the attacker learned to open with
  the bare name ("Bob, hi there! …"): held-out misses 0/182 → 29/240, and the pattern transfers
  to every detector. Retraining on the RL texts closes it (29 → 0); generate-and-filter (8) and
  plain generation (11) do not, because base-model text almost never contains the missed
  versions (0.3% vs 10.7%).
- **But RL data has a cost.** Its narrow set teaches a "first word is a name" shortcut: more
  boundary errors (precision 0.93 → 0.83 on round-1 texts) and more capitalised first words
  flagged on name-free text (4 → 9).
- **And RL is not yet shown to beat a big LLM given the same feedback.** With the large board,
  200 steps each, held-out misses were Mistral Large 25/194 (13%, $3.8), DeepSeek 55/237
  (23%, $10.4), GLM 5.3 104/242 (43%, $11.1), against RL's 29/240 (12%, $3.9, 1000 steps).
  GLM's misses are one template ("holder of record on file since intake: NAME, ..."); DeepSeek's
  and Large's are varied admin fragments ("Pham to review before close"). With the small board
  GLM found only 3%: the feedback context mattered more than the model.

So the primary question is open: RL beats ordinary generation and generate-and-filter, but the
LLM-writer arm finds as many misses or more at similar cost. What decides it is whether the
LLM-writer texts patch the detector as well as RL's.

### Next

1. Build 316-row sets from the three LLM-writer runs and retrain from the RL-retrained detector,
   round-2 recipe; compare with RL's 29 → 0 and its side effects.
2. Mix RL + generate-and-filter data, to keep the fix without the first-word shortcut.
3. A diversity guard beyond the opening-share one (GLM's single template passes today).
4. Then seeds and the matched final comparison (M10.3), and M11 disparities.

Numbers and run ids for all of the above: `EXPERIMENTS.yaml`.

## Quickstart

```bash
uv sync                          # dependencies (creates .venv + uv.lock)
make test                        # unit + integration tests, CPU-only
bash scripts/lint.sh             # ruff + ty
```

Every experiment is one CLI command on a YAML config (`PYTHONPATH=src python -m pii_redteam.cli`):

| Command | What it does |
|---|---|
| `rl-smoke --config C` | GRPO attack run (the RL arm; any length, despite the name) |
| `rl-generate --config C` | sample an attacker (RL adapter or the base model) on fresh names, filter, write accepted texts |
| `train-detector --config C` | fine-tune a frozen detector on an augmentation set, score dev and short_eval |
| `llm-attack --config C` | LLM-writer arm: an API model writes texts with the detector's feedback |
| `probe-base`, `compare-prompts` | M07a/M07b probes |

Where runs go:
- **Modal** (L4, budget-capped): `scripts/modal_rl.py`. Always launch with
  `modal run --detach scripts/modal_rl.py::<pilot|long_pilot|generate> --config C`; runs are
  spawned, so they do not depend on the laptop staying awake. Results:
  `modal run scripts/modal_rl.py::result --call-id fc-...`.
- **RTX 3090** (a shared PC, `ssh rtx3090`, `*_3090.yaml` configs): detector retraining, CPU
  scoring and the LLM-writer runs. The card has dropped off the bus under long full load
  (overheating memory suspected); `gpu_cooldown` in a config pauses between hot steps.
  Scripts: `scripts/run_round2_3090.sh`, `scripts/run_llm_v2_3090.sh`.
- **API keys**: the person judge, audit and LLM writers read `MISTRAL_API_KEY` from the
  environment (never from the repo). The LLM writers (GLM, DeepSeek, Mistral Large) are reached
  through the same Mistral endpoint.

## Layout

```text
configs/                 one YAML per run (m08_* RL, m09/m10_* generation, retraining, LLM arm)
data/synthetic/          augmentation and evaluation sets with manifests (*_aug_v1/v2, short_eval_*)
src/pii_redteam/
  cli.py                 entry points (table above)
  requests.py prompt_v2.py validity_v2.py   request bank, attacker prompt, validity rules
  probe.py probe_metrics.py                  detector scoring (PERSON / not-PERSON reading)
  train_detector.py detector_metrics.py      retraining and span metrics
  baselines.py           template / plain / generate-and-filter selection
  data/                  AI4Privacy loading and split carving
  training/
    rl_smoke.py          GRPO run (TRL), checkpoints, pre/post held-out samples
    rl_reward.py         reward: validity, person judge, audit, opening guard, log-odds scale
    person_judge.py      Mistral judge + audit with backoff
    rl_generate.py       augmentation sampling and acceptance
    llm_attack.py        LLM-writer arm: board v1/v2, token and price meter, pacing, spend cap
    gpu_cooldown.py      pause training while the 3090 runs hot
scripts/                 finalize_* (build datasets), score_* / probe_* (evaluation), modal_rl.py,
                         run_*_3090.sh (chained jobs on the 3090)
tests/unit tests/integration   stdlib unittest, CPU-only
docs/                    decisions, limitations, data card, glossary, results notes
```

## Hardware and budget

- Modal: about $30 per month, spend tracked per run in `EXPERIMENTS.yaml`
  (an RL run of 1000 steps on an L4 is about $3.9).
- Mistral API: judge, audit and LLM writers. `llm-attack` counts tokens per model and stops at
  `api.max_usd`; its prices are list prices from the config, not verified.
- RTX 3090: free when available; one job at a time, nothing at night unless agreed.
