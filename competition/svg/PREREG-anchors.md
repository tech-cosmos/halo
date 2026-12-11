# Pre-registration of the anchor rows for the ft-hf SVG recipe on Qwen3-4B-Instruct-2507

Written before any anchor row, adapter or read exists. Branch `ft/svg-qwen-anchors`, from `ft/svg` at ee3ce308.
Ordered by the Pope on Dec 11, 17:20Z; no GPU runs until the Dean OKs this file.

## Question

The entry's recipe, CW2400 over three seeds, lifts the pass rate .152 -> .670 on sets 7-9 but loses on the two held-out families:
symmetry + grid .200 -> .120, -.080 [-.136,-.029], wholly below 0. The Ministral entry trains the same SVG rows plus
about 10 percent anchor rows (the base model's own greedy replies to general prompts, `anchors.py`). Does adding
anchor rows to the Qwen3-4B recipe raise the pass rate over the current adapters without the held-out families
falling below the base?

## What changes, and nothing else

- Port `competition/svg/anchors.py` from `ft/svg-ministral` (7a9d1873, unchanged at its tip 5be87879) to Qwen3-4B-Instruct-2507 at revision
  cdbee75f: same families and sizes (tools 1,300, short 1,300, chat 1,300, math 500 prompts; replies cut at the cap
  or looping dropped), same `ANCHOR_SEED` 20261205, same train sources and revisions, same filter: a prompt sharing a
  10-word run with GSM8K test, MMLU test, IFEval or BFCL is dropped. Only the model, its chat template (the hub
  template; it renders no date) and its tool-call format change. `rounds.py --anchors` and its row check come from
  the same commit. Every port change is in `competition/` with tests; nothing under `halo/`. The port is commit
  87e6369e (ruff clean; `test_anchors.py`, `test_rounds.py`, `test_build_dataset.py`, `test_general_check.py`: 126
  passed in the Halo image, the render-back test on the hub tokenizer at cdbee75f).
- Before any read, a script stops the queue unless `eval.py`, `verifier.py`, `svg_subset.py`, `general_check.py`,
  `general_tasks.py`, `generator.py`, `sample.py` and `textgen.py` are byte-identical to ee3ce308.
- Anchor rows are built once on the H200, their sha256 and per-family counts recorded, and frozen before training.
  If the file is lost it is copied back from HF, never rebuilt.
- Training: the entry's command unchanged plus `--anchors`:
  `python competition/svg/rounds.py --out <run dir> --seed N --train-split train-wide --warmup-steps 2400 --rounds 0 --eval-sets --anchors <anchors.jsonl>`,
  seeds 0, 1, 2. The SVG draws must print the entry's train.jsonl sha256 4d8c3c0c / 677fb687 / 8f400048; a
  different sha stops the run. Recipe yaml, LoRA, LR, steps and batch are the entry's.

## Sets

- Final sets 70, 71, 72: `eval.py --seed 70/71/72`, 25 specs per family, 600 specs. No set numbered 60 or above
  has been scored by any model in this project. They are read once, after all three anchor adapters exist.
- No dev set chooses anything: the recipe, step count and anchor sizes are fixed above.
- Sets 70-72 against the training draws: before any read, on CPU, `overlap.py`'s index (exact, or near: same
  canvas and masked task, each number within 2 verifier tolerances) is built from the three seeds' SVG warm-up specs and
  every spec of sets 70-72 is marked clean or not; the list and its count are committed before the first read. Rules 1
  and 2 are computed on the clean specs only (all of them if none overlaps). The full sets are reported beside them.
- The list is `overlap-70-72.jsonl` (sha256 c199b1e1), built on CPU by rebuilding each seed's warm-up `train.jsonl`
  as `rounds.py` does and checking its full sha256 against the entry's (4d8c3c0c / 677fb687 / 8f400048, all three equal).
  Index: 115,182 trained specs. Not clean: 7 of 600 (exact 6, near 1): count 4, relative 3; both held-out families clean.
  Rule 1 reads 593 specs, rule 2 all 150. The queue stops unless the file is byte-equal to this commit's.

## Read

On the same H200, with `eval.py` at the branch tip (greedy, max 1,024 new tokens, batch 32), one queue: base; the
current adapters seed 0, 1, 2 (`tech-cosmos-halo/halo-svg-qwen3-4b-lora` @cba10aed); the anchor adapters seed 0, 1,
2. Seven models x 600 specs. Each output goes to a new private HF repo, `tech-cosmos-halo/halo-svg-qwen3-4b-runs`, as it lands.

Before the read, the three current adapters fetched from @cba10aed must hash to the entry's 1f043e22 / 6c960622 /
54be19f1 (`adapter_model.safetensors` sha256); a mismatch stops the queue.

Then the guard on each anchor adapter: `general_check.py` as the entry ran it (GSM8K 300, MMLU 400, IFEval 446,
BFCL 300), adapter minus base, paired 95%. `general_check.py run` scores the base and the adapter on the same items in
one process, so each guard's base side runs on the same H200 in the same queue as its adapter; the three base sides
are greedy and must agree item for item, and any disagreement is reported.

Statistics as the entry: paired bootstrap over specs, `random.Random(0)`, 2,000 draws, 95%, the mean of the three
seeds per spec.

## Rule (fixed now)

The anchor recipe replaces the entry's .670 only if all three hold:

1. All 8 families, clean specs of sets 70-72: anchor mean minus current mean, interval lower end above 0.
2. Held-out families (symmetry + grid, 150 specs), clean specs of sets 70-72: anchor mean minus base, interval not wholly below 0.
3. Every anchor seed passes the guard: no area's interval wholly below 0.

A read or guard that is missing, for any reason including the budget or the Dec 13 06:00Z stop, fails the rule.
Otherwise the entry stays as it is, and this run is reported as tried. Every number is reported either way: all
seven models, all cells (all 8, trained families on seen canvases, held canvas 250x400, held families), per seed and
per family, with no seed dropped. If the rule passes, the entry's headline moves to sets 70-72 on the H200 (base and
anchor read in the same queue), and sets 7-9 stay as the earlier result. The manifest's `run.hardware`
then reads H200, and the manifest and SUBMISSION.md say that the sets and the GPU changed and how many anchor rows the
warm-up held and their share of its rows.

## Stops

- A draw sha that differs, an anchor file that differs from its recorded sha, or a train or read that fails: stop
  and report; no rerun without the Dean.
- No read starts after Dec 13, 06:00Z.
- Budget about 5 H200-hours. Estimate: anchors 0.5 h, three trainings 1.5 h, seven reads 1.2 h, three guards 0.8 h,
  about 4 h. A projection past 5 h stops before the step that would cross it.
- Budget change, decided before any read (Pope, Dec 11 19:45Z): the cap is 6 H200-hours, counted from the same
  first launch (18:44:19Z). The overrun is the single-thread spec draw, about 25 minutes a seed, not the method.
  Nothing else changes. The running queue keeps its 5 h check; if it stops there, the same queue resumes on the
  same commit with a 6 h check and skips the finished stages. A missing read or guard fails the rule at 6 h.
- Each set is read once. No second read of 70-72 for any model, except a byte-for-byte rerun the Dean asks for.

## Outcome (Dec 11, 23:42Z, after the last guard)

The queue finished at 23:42:05Z, 17,866 s (4.96 H200-hours) after the first launch, with every read and guard done.
Source: HF `tech-cosmos-halo/halo-svg-qwen3-4b-runs` at `d2d80f41` (`read/`, `guard/`), scored by the rule script.
All 8 families pass rate (mean of three seeds): base .205, current .666, anchor .752.

1. PASS. Anchor minus current, clean specs: +.088 [+.066, +.108], n 593.
2. PASS. Held families, anchor minus base, clean specs: +.024 [-.040, +.093], n 150 (current minus base: -.131 [-.196, -.067]).
3. PASS. No area wholly below 0 on any seed. Seed 0: math +.010, knowledge +.010, instructions +.013, tools +.013 [+.003, +.027].
   Seed 1: +.010, +.020 [+.007, +.035], +.007, +.007. Seed 2: +.013, +.018 [+.003, +.035], +.004, +.010. Same base side on all three (0 of 1,446 items differ).

The anchor recipe replaces the entry's .670 under this rule.
