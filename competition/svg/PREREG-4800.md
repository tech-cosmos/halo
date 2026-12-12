# Pre-registration of recipe v2 at 4,800 steps against the filed ft-mistral adapters

Written before any read named here. Branch `ft/svg-ministral-4800`, from `ft/svg-ministral` at 5be87879. The
entry (recipe v2, .7822 on sets 34-36, RTX 6000 PRO) is not touched by anything on this branch. Ordered by the Pope
on Dec 12 (05:51Z board line); no GPU runs until the Pope's outside review and the Dean's OK. Amended on Dec 12
after the outside review (Pope 06:02Z, fixes 1-7), still before any read. Only the pilot is approved.

## Question

Recipe v2 trains 2,400 steps. Dan's issue #6 control trained the same recipe for 4,800 steps (the same seed-0 draw
4d8c3c0c and anchors f19cc44d, one cosine over 4,800 steps, 1.8 passes). On dev set 3 it read seen-canvas pass .928
against v2 seed 0's .880. Those two reads ran on different cards (.928 on Dan's Modal H100, .880 on the RTX 6000 PRO)
and are not a paired comparison. Its guard passed under the original rule (on the RTX 6000 PRO). Does doubling the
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

## What else differs between the two trainings

Checked on Dec 12 at $0, before any read:

- Code: the filed seeds 0-2 trained at 12c2b7e4 (seed 3 at 09726bc0), the 4,800 run at 0f12584f. 12c2b7e4 is an
  ancestor of 0f12584f, and nothing under `halo/`, `scripts/training/`, `jinja-templates/`, `examples/`, `pyproject.toml`
  or `uv.lock` changed between them. In `competition/svg/` the changes add `--mode image|mixed`; with `--mode text`
  (the 4,800 run's) the rows, the anchors (second dataset) and the config `rounds.py` writes are the recipe's.
- Config: `mixed4800.sh` reads the recipe's drawn `config.yaml` (it refuses one that is not batch 8 x accumulation 2,
  2,400 steps) and changes `max_steps` 2,400 -> 4,800, `save_steps` -> 600, `save_only_model` -> false (a resumable
  checkpoint) and `output_dir`. LR 5e-5, cosine, `warmup_steps` 5 (fixed, not a ratio), seed and data seed 0, max length
  2,048 are the same. So the cosine is twice as long, and the run sees the draw 1.8 times where v2 seed 0 sees 0.9 of it.
- Files shipped with the adapters: `adapter_config.json` (8955063f), `chat_template.jinja` (7926c8d2, the fixed-date
  template) and `tokenizer_config.json` (421c79ac) are byte-equal between v2 seed 0 and `v2text4800-seed0`.
- Run: v2 seed 0 trained on the RTX 6000 PRO in chunks resumed from checkpoints; the 4,800 run on one Modal H100.
  Step-1 loss .3676 (v2 seed 0) and .3672 (4,800), the same first batch on two cards. These card and chunking
  differences are disclosed beside any result; nothing else differs.

## How one 4,800 seed is compared with three filed seeds

The filed seeds spread on sets 34-36 from .748 (seed 3) to .788 (seed 0), so one seed's gap of +.020 over the
three-seed mean sits inside seed-to-seed spread. A paired interval over specs does not see that spread. So the
seed-0 pilot can only decide whether to train two more 4,800 seeds; it cannot move the headline on its own.

- Pilot rule P1 (primary), on the clean specs of sets 80-85, two gates that must both hold:
  (a) per spec, `v2text4800-seed0` minus the mean of v2 seeds 0-2: point at least +.020 and the lower end of the
  paired 95% interval above 0;
  (b) matched draw, `v2text4800-seed0` minus v2 seed 0 (same draw, same seed): point at least +.020 and lower end
  above 0. Seed 0 is the best filed seed on 34-36, so the mean alone would flatter the candidate.
  The differences against v2 seeds 1, 2 and 3 alone are reported beside them, with no rule.
- P2: held families (symmetry + grid), clean specs, `v2text4800-seed0` minus the mean of v2 seeds 0-2: point at least
  -.010 and the interval not wholly below 0. (Seed 3's shortfall was all on these two families.) The candidate
  minus base on the held families is reported beside it, with no rule.
- P3: guard clean, for the pilot only. Read once on Dec 8 on the RTX 6000 PRO (log 1208T054422-sft-7db2a12bae, the
  entry's guard at 7db2a12b): PASS under the original rule, math +.010 [-.003,+.027], knowledge 400 +.000
  [-.018,+.020], instructions +.004 [-.031,+.040], tools +.027 [+.003,+.050], pooled 1,900 -.0021 [-.0116,+.0074].
  Not rerun for the pilot.
- Also reported, with no rule: the candidate's rank among the five single adapters.

## Sets

- Pilot sets 80-85: `eval.py --seed 80 ... 85`, 25 specs per family, 1,200 specs. Final sets 90-92, 600 specs, only
  if the pilot passes. No set numbered 51 or above has been scored by any Ministral model, and no set 73 or above by
  any model in this project. Each set is read once.
- Before the first read, on CPU, `overlap.py`'s index (exact, or near: same canvas and masked task, each number within
  2 verifier tolerances) is built from the four v2 seeds' warm-up specs, rebuilt as `rounds.py` builds them and
  checked against their full sha256 (4d8c3c0c / 677fb687 / 8f400048 / acf9b2c3; the 4,800 run uses the seed-0 draw).
  A spec is not clean if it matches a trained spec, or matches (exact or near) a spec read before (dev set 3, sets
  31-36), or, for sets 90-92, matches a spec of sets 80-85. The list for 80-85 and 90-92 and its
  count are committed to this branch before the first read; the queue stops unless its file is byte-equal.
  Committed: `competition/svg/overlap-80-92.jsonl`, sha256 1cb98d0d. All four draws rebuilt to their sha256. Not clean:
  12 of 1,200 in sets 80-85 (6 exact, 6 near; count 6, absolute 4, relative 1, row 1), 2 of 600 in sets 90-92
  (absolute 1, count 1). None matches dev set 3 or sets 31-36, and no spec of 90-92 matches one of 80-85. The held
  families have no match. Built on CPU by the script kept outside the repository (`s571-overlap80.py`). Rules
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

## After the pilot

Only the pilot is approved. When its read is in, the numbers are posted and the work stops; the Pope and the user
decide whether anything follows. The continuation below is a plan, not pre-approved: its honest cost is 9-11
H200-hours, and it competes with ft-gemma seed 2 and the ft-nemotron reproduce for the one GPU. If it is approved:

1. Train 4,800-step seeds 1 and 2 on the H200 with Dan's command at 0f12584f (draws must print 677fb687 /
   8f400048, anchors f19cc44d). Guard all three 4,800 seeds (seed 0 again: the Dec 8 read covers the pilot
   only), the entry's guard at 7db2a12b, original rule, on the H200.
2. Read sets 90-92 in one queue: base, v2 seeds 0-2, 4,800 seeds 0-2.
3. Final rule, clean specs of 90-92: (F1) mean of 4,800 seeds minus mean of v2 seeds, point at least +.020 and lower
   end above 0; (F2) held families, 4,800 mean minus v2 mean, point at least -.010 and interval not wholly
   below 0 (minus base reported beside it); (F3) every 4,800 seed passes
   the guard. Sets 80-85 chose to go on, so they are not the headline.

If F1-F3 all pass, the headline would become the 4,800 three-seed mean on sets 90-92, and the manifest's command
would move to `mixed4800.sh` (to be copied onto the entry branch). Anything less and the entry stays .782, with this
run reported as tried. Moving the entry is the Pope's and the user's call either way.

Time: the entry trained 2,400 steps at about 3.0 s/step on the RTX 6000 PRO. On the H200 a 4,800-step seed is estimated
at 3-4 h (measured over the first 100 steps and posted before going on), so two seeds 6-8 h, guards on all three
4,800 seeds (the Dec 8 guard covers the pilot only) about 1.5 h, 21 final reads about 1 h: 9-11 H200-hours after the
pilot.
The final read must end before the Dec 13 17:00Z freeze, so the continuation starts only if its projection
ends by Dec 13 15:00Z; otherwise it does not start and the pilot is reported as it stands.

## Continuation as amended after the outside review (Dec 12, before any guard or read of sets 90-92)

The Pope's outside review of the pilot (09:19Z) held it with caveats and asked for these tightenings, written before any
further GPU read. They replace steps 1-3 above where the two differ, and add to them otherwise; nothing is loosened.

- Order on halo-gpu, one card (H200): (1) the guard of `v2text4800-seed0`, whose run also reads the base side on the
  H200: a kill switch, cap 1.5 H200-hours; if it fails, everything stops and is reported. (2) Train seed 1, then guard
  it. (3) Train seed 2, then guard it. A seed that fails its guard stops the queue (F3 has failed). Cap 8 H200-hours
  for the two trainings. (4) Then one queue with every read of sets 90-92; no output of 90-92 is looked at before.
  Cap 3 H200-hours for the two seed guards and the final read together.
- Guard: the entry's `general_check.py run --adapter <checkpoint-4800>` with `general_check.py`, `general_tasks.py`,
  `textgen.py`, `sample.py`, `generator.py` and `verifier.py` byte-equal to 7db2a12b, original rule (no area whose
  interval lies wholly below 0). Each guard run scores the base and the adapter in one process; the base side of
  every guard run is compared item by item with the first one's and the count of differing items is reported.
- Final rule on the clean specs of sets 90-92, all of which must hold:
  - F1 as above: mean of the three 4,800 seeds minus mean of v2 seeds 0-2, point at least +.020, lower end above 0.
  - F1-fresh: mean of 4,800 seeds 1-2 minus mean of v2 seeds 1-2 (seeds whose 4,800 run has not been read before),
    point at least +.020, lower end above 0.
  - F1-pair: each matched pair, 4,800 seed N minus v2 seed N for N = 0, 1, 2: point at least +.010.
  - F2 as above (held families pooled), and symmetry and grid each reported on its own with its interval.
  - F2-canvas: held canvas 250x400, mean of 4,800 seeds minus mean of v2 seeds, point at least -.010 and the
    interval not wholly below 0.
  - F3: every 4,800 seed passes the guard.
- Reported if it passes: the three-seed 4,800 mean on sets 90-92 on the H200, beside v2 and base from the same queue,
  with the paired delta, the fresh-seeds delta and a training card per seed. Never claimed: a new number minus .782 as
  the lift, .874 or +.104 as the headline, any pooling with sets 80-85, held-family generalization, or an H200 number
  on the RTX row. If only one more seed is done by the freeze, the entry stays .782 and the pilot is reported beside it.

## Control arm, added Dec 12 11:30Z (before any read of sets 90-92)

The v2 seeds trained on the RTX 6000 PRO and log gradient norms of 5-26 at the base weights, against 2-4 on Hopper
cards, with clipping at 1.0 on both. So the 4,800 seeds and the v2 seeds differ in the training card as well as the
step count. The Pope ordered one control to tell the two apart. It is reported for attribution only. F1, F1-fresh,
F1-pair, F2, F2-canvas and F3 stay exactly as amended at 922b0240.

- Training: recipe v2 as filed, seed 1, on the H200 after seed 2's guard. It runs the `config.yaml` that `rounds.py`
  drew for seed 1, which the 4,800 seed-1 run left on the box. The queue checks the sha256 of its draw, 677fb687, and of
  its anchors, f19cc44d, and checks that it holds the recipe's 2,400 steps, batch 8 x accumulation 2, seed and data
  seed 1. Only `output_dir` changes. `scripts/training/sft.py` runs from the 0f12584f worktree, whose `halo/` and
  `scripts/training/` equal the filed seeds' 12c2b7e4. The run is not split into resumed chunks, and it saves once,
  at step 2,400.
- Dev set 3 at checkpoint 2,400 is read and reported, with no rule. The entry's guard, with files byte-equal to
  7db2a12b, runs on the control too. Its result is reported and gates nothing.
- Final read: the control joins the sets 90-92 queue as an eighth model, `v2-H200-s1`, read once per set beside the
  others. If the control has not finished, the final read runs without it and the arm is reported as not read.
- Cap: 2 H200-hours for the control. Training, the dev-3 read and the guard must end within 6,600 s of the control
  queue's start. The other 600 s are for its three reads, added to the final read's cap.
- Wording, fixed now, on clean specs of 90-92, all eight families:
  - `v2-H200-s1` minus v2 seed 1, trained on the RTX, lower end above 0: the writeup says the gain is partly or wholly the
    training card.
  - 4,800 seed 1 minus `v2-H200-s1`, both trained on the H200, lower end above 0: the writeup says the steps add on top.
  - Either interval reaching 0: that effect is not shown, and the writeup says so.
- Whatever passes, the entry text names the training card and never says "same recipe, longer" without it.
- Queue files, outside the repository: `s595-q-control.sh` and the final read `s595-q-4800-final.sh` with its rule
  `s595-rule-final.py`. These are the Dean-OK'd s586 files with the control arm added and nothing else changed. The
  rule's F lines print the same as s586's on a synthetic set, with or without the arm.

## The card

The entry is ranked on the RTX 6000 PRO, and run.command is the judges' rerun on that card. halo-gpu is an H200. Every
pilot side (base, v2 seeds 0-3, the 4,800 adapter) is read on that one H200 in one queue, so the paired comparison
holds on that card. Earlier numbers came from three cards: the headline .782 and v2 seed 0's dev-3 .880 from the RTX
6000 PRO, the 4,800 adapter's dev-3 .928 from a Modal H100, the Dec 8 guard from the RTX 6000 PRO. Any report of the
pilot states this mix of cards. Cross-card drift on this eval is small: a teammate's
H100 rerun of run.command read base .2867 and seeds .7950 / .7800 / .7800 against the RTX's .2833 and .7883 /
.7750 / .7833. The training cards differ too (v2 seeds on the RTX 6000 PRO, 4,800 seed 0 on a Modal H100, seeds
1-2 would be on the H200), and that would be disclosed. If the final rule passes, the user chooses: move
`run.hardware` to H200 with the headline on sets 90-92 (as ft-hf did), or keep the RTX 6000 PRO and re-read the
three 4,800 adapters and the base there with run.command. An H200 number is never quoted on the RTX row.

## Stops and budget

- Pilot cap 4.5 H200-hours from its first launch; estimate about 2 h (36 reads at about 3 min, plus downloads and
  gates). A projection past the cap stops before the step that would cross it. The pilot is all that is approved.
- A sha that differs, a gate that fails or a read that fails: stop and report; no rerun without the Dean.
- A missing read or guard fails its rule. Nobody looks at any output of sets 80-85 before the Dean's OK of this text.

## Log

- Dec 12 07:35:21Z, try 1: the pilot stopped 7 s in, after its gates (eval-side files equal to 5be87879, overlap
  list, all five adapter shas) and before any read: the base-model fetch ran `from sample import ...` with the repo
  root on `PYTHONPATH`, and `sample.py` lives in `competition/svg/`. No set 80-85 output exists, so the relaunch is
  not a second look. The fix is that one line of the queue (`PYTHONPATH=$PWD/competition/svg` for that command),
  proven in the image (log 1212T074425-sft-60881159d6). The 4.5 h clock restarts at the relaunch; try 1 used 7 s.
- Dec 12 07:47:47Z, try 2 (at 74bf6474, the fix in): gates and all five adapter shas passed again, then the
  base-model fetch hit "No space left on device" 24 s in, with 12 GB free on halo-gpu's disk. No read had started.
  The Dean removed an unused model cache (74 GB free after). Try 3 took the GPU 07:50:29Z and began the first read,
  base on set 80, at 07:50:50Z; its 4.5 h clock starts at 07:50:31Z.
- Dec 12 09:04:33Z, try 3 ended `P48_DONE` after 4,442 s, 1.23 H200-h of the 4.5 h cap. All 36 reads uploaded to the
  runs repo under `prereg4800/read/`, repo head 5f3021c7. The rule script, sha 91b8640f, first stopped on "the reads
  and the overlap list hold different specs": it compared the 1,200 specs read with all 1,800 ids of the overlap list,
  which also holds sets 90-92. It printed no cell. The one fix keeps the list's rows of sets 80-85 (sha df14d552);
  nothing else in it changed. Outcome, clean specs, 4,800 seed 0 minus:
  - P1a, mean of v2 seeds 0-2: +.104 [+.086, +.124], n 1,188. PASS.
  - P1b, v2 seed 0: +.091 [+.069, +.114], n 1,188. PASS.
  - P2, held families, mean of v2 seeds 0-2: +.214 [+.160, +.269], n 300. PASS.
  - Reported: v2 seed 1 +.111 [+.088, +.135], seed 2 +.110 [+.088, +.135], seed 3 +.122 [+.099, +.144]; held families
    minus base +.407 [+.340, +.480]. Pass on all 8 families, clean: base .265, v2 seeds 0-3 .783 / .763 / .763 / .752,
    4,800 seed 0 .874, first of the five adapters.
  - P3 is the Dec 8 guard, not rerun. The pilot rule passes. Seeds 1-2 at 4,800 steps and the final read on sets 90-92
    are not approved; they wait on the Pope and the user.
- Dec 12 09:14Z, the Pope started the continuation's first step, the training of 4,800-step seeds 1 and 2; the final
  read on sets 90-92 and the guards wait on the outside review and the Dean. Set at 09:20Z, before any read of these
  seeds:
  - Command: Dan's, at 0f12584f, `MODE=text bash competition/svg/mixed4800.sh <seed> <anchors> <dir>`, on halo-gpu
    (H200), seed 1 then seed 2 in one queue; the script refuses a draw other than 677fb687 / 8f400048.
  - Anchors: no copy of f19cc44d is reachable from halo-gpu, so the queue regenerates them with `anchors.py` at
    0f12584f, as the Dec 6 fresh sandbox did on the RTX 6000 PRO, and stops unless the file's sha256 is f19cc44d.
  - Dev-3 mark: `mixed4800.sh` reads dev set 3 at checkpoints 2,400, 3,600 and 4,800. A seed whose seen pass at
    checkpoint 4,800 is below .85 (the recipe's settle mark; v2 seeds 0-2 read .880 / .904 / .888) stops the queue.
    The other dev-3 cells are reported with no rule.
  - Cap 8 H200-hours for the two trainings, counted from the queue's launch. The rate over the first 100 steps and
    the projection are printed; a seed that projects past the cap is stopped, and seed 2 starts only if seed 1's
    measured time fits what is left.
  - Cards: seed 0 trained on a Modal H100, seeds 1-2 on the H200, the v2 seeds on the RTX 6000 PRO. Disclosed beside
    any result.
- Dec 12 09:30Z: the training queue set at 09:20Z had not started (it waited for the GPU behind another job) and was
  stopped, so that the guards run first as the amendment above orders. Nothing of seeds 1-2 was trained or read.
- Dec 12 09:50Z, items 1 and 2 of the outside review, at $0 and before any guard or read of sets 90-92:
  - Training logs (`trainer_state.json` of v2 seed 0 at lora@e1b82e65 and of `v2text4800-seed0` at runs@e9c1e263):
    the same rows in the same order (per-step token counts equal on all 2,397 shared steps outside the resumes), 2,666
    steps per epoch on both, so the same draw and effective batch. v2 seed 0 resumed at steps 601, 1,401 and 2,201
    with the LR and epoch continuous; the 4,800 run never resumed. LR peak 5e-5 at step 6 on both, then each cosine
    runs to its own end. One difference the section above missed: the logged gradient norm. At equal loss (step 1:
    .3676 and .3672) v2 seed 0 logs 11.0 and the 4,800 run 2.2; the median over steps 1-300 is 5.27 against .30,
    over 2,101-2,400 .84 against .17. v2 seeds 1-3 log what seed 0 does (medians 3.9-4.9 over steps 1-300). Both
    clip at 1.0. Not explained; seeds 1-2 train at 0f12584f on the H200 and their logs will show which side they
    follow. Disclosed beside any result.
  - Reads, rescored with the verifier (0 differences from the stored verdicts): no answer hit the token cap, no
    verifier gate failed on any adapter, answer lengths match (median 134 tokens for v2 seed 0 and the 4,800 run).
    Against v2 seed 0, the 4,800 run fixes 64 grid answers (all with a wrong position) and breaks 5; fixes 31 row
    answers (27 position, 4 spacing) and breaks 2; fixes 11 symmetry answers and breaks 20, all on the symmetry
    constraint.
  - Clean, per set 80-85, 4,800 seed 0 minus the mean of v2 seeds 0-2: +.087 to +.122, positive on all six sets.
  - Clean, per family, 4,800 seed 0 minus the mean of v2 seeds 0-2: count +.095 [+.023, +.160], absolute +.002,
    relative +.087 [+.049, +.132], row +.201 [+.143, +.260], z_order +.002, composition +.013, symmetry +.018
    [-.044, +.080], grid +.411 [+.336, +.487]. Symmetry against v2 seed 0 alone: -.060 [-.133, +.007]. Held canvas on
    trained families: +.074 [+.033, +.113].
- Dec 12 10:00:52Z, step (1) of the amended order: the guard of `v2text4800-seed0` (sha256 f3c8b482) PASSES, on the
  H200 at 922b0240 with the guard files byte-equal to 7db2a12b, 1,173 s from the queue's start. The base side was read
  in the same process; it is the first guard run of this queue, so the base sides of seeds 1-2 are compared with it.
  Adapter minus base, by area: math -.007 [-.023, +.007] n 300; knowledge -.003 [-.020, +.015] n 400; instructions
  -.002 [-.043, +.038] n 446 (unresolved); tools +.033 [+.010, +.060] n 300. No interval lies wholly below 0. Rows
  uploaded to the runs repo under `prereg4800/guard/4800-s0`, revision 3ef08440. The queue went on to the anchors and
  seed 1's training.
- Dec 12 10:15:32Z: the queue stopped at its anchors gate before seed 1. `anchors.py` at 0f12584f, regenerated on the
  H200, wrote a different file: sha256 dd76f3a9, 4,263 rows, against f19cc44d, 4,262 rows, the file `v2text4800-seed0`
  and the filed v2 seeds trained on. Greedy anchor replies do not reproduce across cards, so a rerun has to use the
  stored file, not regenerate it. The H200 file is kept aside on the box and is not used.
- Dec 12 10:2xZ: f19cc44d was copied by the Dean from the user's Modal volume (`svg-probe-hf-cache:/svg/anchors-v2-f19cc44d`,
  written Dec 5) and uploaded to the runs repo as `anchors/f19cc44d.../anchors.jsonl`, revision 41f23727 (sha256 and
  4,262 rows checked before upload). The same bytes are also in the filed dataset `halo-svg-ministral-3-8b-data` at
  82020be8 (`anchors/anchors.jsonl`, sha256 checked). The queue restarts from seed 1's training with this file, gated
  on its sha256; nothing else changes. Guard `4800-s0` stands and is not rerun. The 8 h training clock counts the 880 s
  the failed regeneration took and not the idle time after it.
- Dec 12 11:27Z, the grad-norm gap (Pope 10:53Z): the 4,800 runs train with the YAML and `halo/` of
  v2. They differ in `max_steps` (4,800 against 2,400: a cosine twice as long), saves every 600 steps
  with optimizer state against every 100 without, and v2's three resumes. None reaches steps 1-2: at
  lr 0 both see the untouched base weights and the same rows. Seed 0: loss .3676 vs .3672, grad norm 11.0 vs 2.2.
  Seed 1 (draw 677fb687), steps 1-2: loss .3983/.3388 vs .3995/.3378, grad norm 18.1/26.4 vs 4.06/2.23.
- The v2 seeds trained on the RTX PRO 6000 (sm_120, Blackwell image; its saved logs do not name the attention
  kernel); the 4,800 seeds on a Hopper H100 or H200 (seed 1's log: `flash_attention_2`, no FA3 in that image).
- So the grad-norm gap comes with the card and image, not with the recipe. In the comparison of 4,800 seeds 1-2 with v2
  seeds 1-2, the step count and the card change together. The writeup can say "the same recipe trained twice as long"
  only beside the line that the v2 seeds trained on another card, whose gradient norms at identical weights read 4-12x
  higher. Clipping at 1.0 and Adam's scaling hide the size of a gradient but not its direction. Sources: v2 seeds 0-2
  `trainer_state.json` at `halo-svg-ministral-3-8b-lora` e1b82e65, 4800-s0 at the runs repo e9c1e263, seed 1's
  `train.log` on the H200.
- Dec 12 13:23:36Z: `v2text4800-seed1` trained on the H200 at 0f12584f (draw 677fb687, anchors f19cc44d, config
  b4630af5), 10,802 s for the stage, train_runtime 8,793 s, train_loss .1277. Dev set 3, seen pass at checkpoint
  2,400 / 3,600 / 4,800: .880 / .904 / .968, so it clears the .85 sanity mark. Checkpoint-4800 adapter sha256 e58671a4;
  uploaded to the runs repo under `prereg4800/train/v2text4800-seed1`, revision c948eb48.
- Dec 12 13:42:53Z: the guard of `v2text4800-seed1` PASSES, 1,157 s, guard files as for seed 0. Adapter minus base, by
  area: math -.007 [-.020, +.007] n 300; knowledge -.013 [-.030, +.003] n 400; instructions +.029 [-.009, +.070]
  n 446; tools +.027 [+.003, +.053] n 300. No interval lies wholly below 0. Rows under `prereg4800/guard/4800-s1`,
  revision c7d53e34. Seed 2 started at 13:42:53Z with 15,956 s of the training cap left.
- Dec 12 16:42:59Z: `v2text4800-seed2` trained on the H200 at 0f12584f (draw 8f400048, anchors f19cc44d), 4,800 steps
  in 2:26:40. Dev set 3, seen pass at checkpoint 2,400 / 3,600 / 4,800: .936 / .960 / .912, so it clears the .85 sanity
  mark. Checkpoint-4800 adapter sha256 ae3293a2; uploaded to the runs repo under `prereg4800/train/v2text4800-seed2`,
  revision b0596de3.
- Dec 12 17:03:06Z: the guard of `v2text4800-seed2` FAILS, guard files as for seed 0. Adapter minus base, by area:
  math -.010 [-.027, +.007] n 300; knowledge -.022 [-.040, -.005] n 400; instructions +.000 [-.040, +.040] n 446;
  tools +.037 [+.010, +.063] n 300. Knowledge's interval lies wholly below 0. The base side equals seed 0's guard
  base side on all 1,446 items (seed 1's too). Rows under `prereg4800/guard/4800-s2`, revision cf5a9fe0. By the
  amended order the queue stopped there and F3 has failed, so the final rule cannot pass: the entry stays .782.
  The read of sets 90-92 and the control arm were not started; whether either runs as a report only is the Pope's call.
- Dec 12 17:05Z, final: the Pope accepted the seed-2 guard failure as pre-registered. The continuation ends here. Sets
  90-92 were not read under this pre-registration and the control arm was not trained. The guard is not rerun and no
  seed is swapped. The entry stays .782 and nothing from the pilot or the 4,800 seeds is claimed.
