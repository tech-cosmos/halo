# Pre-registration of recipe v2 at 4,800 steps against the filed ft-mistral adapters

Written before any read named here. Branch `ft/svg-ministral-4800`, from `ft/svg-ministral` at 5be87879. The
entry (recipe v2, .7822 on sets 34-36, RTX 6000 PRO) is not touched by anything on this branch. Ordered by the Pope
on Dec 12 (05:51Z board line); no GPU runs until the Pope's outside review and the Dean's OK.

## Question

Recipe v2 trains 2,400 steps. Dan's issue #6 control trained the same recipe for 4,800 steps (the same seed-0 draw
4d8c3c0c and anchors f19cc44d, one cosine over 4,800 steps, 1.8 passes). On dev set 3 it read seen-canvas pass .928
against v2 seed 0's .880 (on different cards), and its guard passed under the original rule. Does doubling the
steps raise the pass rate over the filed adapters on sets nobody has read?

This is not the Dec 8 stage-B run (#8). Stage B was GRPO from v2 seed 0 and from the mixed 4,800 adapter, and
stopped at round 0 (shape drift on v2 seed 0; held-family reward wholly below 0 on mixed). Nothing here is RL: it is
the filed SFT recipe with a longer schedule, and its adapter already exists.

## What is compared

- Candidate: `v2text4800-seed0`, `tech-cosmos-halo/halo-svg-ministral-3-8b-runs` @e9c1e263, `adapter_model.safetensors`
  sha256 f3c8b482. Trained by Dan on Modal (H100) at `ft/svg-vision` 0f12584f with
  `MODE=text bash competition/svg/mixed4800.sh 0 <anchors f19cc44d> <dir>`. Same base model, LoRA (r 32, alpha 64),
  batch, LR and rows as v2 seed 0; only `max_steps` (4,800) and so the cosine length differ.
- Filed adapters: v2 seeds 0, 1, 2 (headline) and seed 3 (filed, not in the headline),
  `tech-cosmos-halo/halo-svg-ministral-3-8b-lora` @e1b82e65, sha256 52c55d26 / df6ef04e / d450c315 / 3840a9d6.
- Base: `mistralai/Ministral-3-8B-Instruct-2512-BF16` @fb3313d2 with the fixed-date template, as in the entry.
- A sha that differs from these stops the queue before any read.

## How one 4,800 seed is compared with three filed seeds

The filed seeds spread on sets 34-36 from .748 (seed 3) to .788 (seed 0), so one seed's gap of +.020 over the
three-seed mean sits inside seed-to-seed spread. A paired interval over specs does not see that spread. So the
seed-0 pilot can only decide whether to train two more 4,800 seeds; it cannot move the headline on its own.

- Pilot rule P1 (primary): on the clean specs of sets 80-85, per spec, `v2text4800-seed0` minus the mean of v2
  seeds 0-2. Passes if the point is at least +.020 and the lower end of the paired 95% interval is above 0.
- P2: held families (symmetry + grid), the same difference, interval not wholly below 0. (Seed 3's shortfall was
  all on these two families.)
- P3: guard clean. Already read once on Dec 8 (log 1208T054422-sft-7db2a12bae, the entry's guard at 7db2a12b, RTX
  6000 PRO): PASS under the original rule, math +.010 [-.003,+.027], knowledge 400 +.000 [-.018,+.020],
  instructions +.004 [-.031,+.040], tools +.027 [+.003,+.050], pooled 1,900 -.0021 [-.0116,+.0074]. Not rerun.
- Reported beside it, with no rule: `v2text4800-seed0` minus v2 seed 0 alone (same draw, same seed: the cleanest
  view of the step count), and its rank among the four filed single seeds.

## Sets

- Pilot sets 80-85: `eval.py --seed 80 ... 85`, 25 specs per family, 1,200 specs. Final sets 90-92, 600 specs, only
  if the pilot passes. No set numbered 51 or above has been scored by any Ministral model, and no set 73 or above by
  any model in this project. Each set is read once.
- Before the first read, on CPU, `overlap.py`'s index (exact, or near: same canvas and masked task, each number within
  2 verifier tolerances) is built from the three seeds' warm-up specs, rebuilt as `rounds.py` builds them and checked
  against the entry's full sha256 (4d8c3c0c / 677fb687 / 8f400048; the 4,800 run uses the seed-0 draw). A spec that
  matches, or that equals a spec of sets 31-36 (read before), is not clean. The list for 80-85 and 90-92 and its
  count are committed to this branch before the first read; the queue stops unless its file is byte-equal. Rules
  read clean specs; the full sets are reported beside them.

## Read

On halo-gpu (H200), every side in the same queue and on the same card: base, v2 seeds 0-3, `v2text4800-seed0`;
six models x 1,200 specs. `eval.py` as the entry's run.command calls it (greedy, its defaults). Before any read, a
script stops the queue unless `eval.py`, `verifier.py`, `svg_subset.py`, `generator.py`, `sample.py`, `textgen.py`
and `overlap.py` are byte-identical to 5be87879. Each output goes to `tech-cosmos-halo/halo-svg-ministral-3-8b-runs`
(private) under `prereg4800/` as it lands.

Statistics as the entry: paired bootstrap over specs, `random.Random(0)`, 2,000 draws, 95%, the mean of the seeds per
spec. All cells (all 8, trained families on seen canvases, held canvas 250x400, held families), per model and per
family, are reported whatever the outcome.

## Two more seeds and the final read, if the pilot passes

Only with the Dean's OK of the spend at that time.

1. Train 4,800-step seeds 1 and 2 on the H200 with Dan's command at 0f12584f (draws must print 677fb687 /
   8f400048, anchors f19cc44d). Guard each, the entry's guard at 7db2a12b, original rule.
2. Read sets 90-92 in one queue: base, v2 seeds 0-2, 4,800 seeds 0-2.
3. Final rule, clean specs of 90-92: (F1) mean of 4,800 seeds minus mean of v2 seeds, point at least +.020 and lower
   end above 0; (F2) held families, 4,800 mean minus base, interval not wholly below 0; (F3) every 4,800 seed passes
   the guard. Sets 80-85 chose to go on, so they are not the headline.

If F1-F3 all pass, the headline would become the 4,800 three-seed mean on sets 90-92, and the manifest's command
would move to `mixed4800.sh` (to be copied onto the entry branch). Anything less and the entry stays .782, with this
run reported as tried. Moving the entry is the Pope's and the user's call either way.

Time: the entry trained 2,400 steps at about 3.0 s/step on the RTX 6000 PRO. On the H200 a 4,800-step seed is estimated
at 3-4 h (measured over the first 100 steps and posted before going on), so two seeds 6-8 h, two guards about 1 h,
21 final reads about 1 h: about 8-10 H200-hours after the pilot. With the pilot that is inside the Pope's 12 h total.
The final read must end before the Dec 13 17:00Z freeze, so the continuation starts only if its projection
ends by Dec 13 15:00Z; otherwise it does not start and the pilot is reported as it stands.

## The card

The entry is ranked on the RTX 6000 PRO, and run.command is the judges' rerun on that card. Here every side is read
on the H200, so the paired comparison holds on that card. Cross-card drift on this eval is small: a teammate's
H100 rerun of run.command read base .2867 and seeds .7950 / .7800 / .7800 against the RTX's .2833 and .7883 /
.7750 / .7833. The training cards differ too (v2 seeds on the RTX 6000 PRO, 4,800 seed 0 on a Modal H100, seeds
1-2 would be on the H200), and that would be disclosed. If the final rule passes, the user chooses: move
`run.hardware` to H200 with the headline on sets 90-92 (as ft-hf did), or keep the RTX 6000 PRO and re-read the
three 4,800 adapters and the base there with run.command. An H200 number is never quoted on the RTX row.

## Stops and budget

- Pilot cap 4.5 H200-hours from its first launch; estimate about 2 h (36 reads at about 3 min, plus downloads and
  gates). A projection past the cap stops before the step that would cross it. Whole plan cap 12 H200-hours.
- A sha that differs, a gate that fails or a read that fails: stop and report; no rerun without the Dean.
- A missing read or guard fails its rule.
