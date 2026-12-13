# Writeup facts: ft-nemotron ASM entry (NVIDIA Nemotron 3.5 Lightning writes x86-64 assembly)

This is a facts sheet for the user to write SUBMISSION.md and the writeup from. It is not prose for the entry. Every number
names its source. Branch `ft/asm-nemotron`; the facts were gathered at 27bbc075 (Dec 9) and the entry text checked
against the manifest at 7c584f57 (Dec 13). SUBMISSION.md is written from this sheet and the manifest.

Source keys:
- COORD = .conclave/COORD.md. "Pope HH:MMZ" is a line in Pope's decisions. "Dean sNNN VERIFIED" is a Dean Results line; these
  outrank a Cardinal's own claim.
- "sft sNNN", "bake sNNN" and "Dean sNNN" also refer to the lanes' NOTES files: state/sft/NOTES-sft.md, state/bake/NOTES-bake.md
  and state/dean/NOTES-dean.md.
- README = competition/asm/train/README.md (at 27bbc075 it sat in a folder named after the cluster, renamed since).
- HF = the private model repo `tech-cosmos-halo/asm-nemotron-runs`, written as folder @ revision.
- run.command downloads `asm-nemotron-runs` at `--revision 315ca70f36685a40ff0ec803808a2cae9f041c17` (HF main at 06:21Z Dec 12); the pin was added after the run.minutes timing (COORD Pope 06:14Z Dec 12). gcc, binutils and bubblewrap are apt packages of the host, versions not pinned (YAML limitations).
- HF final79 = the sets 7-9 rows, uploaded by the Dean (s425) from the copies bake s187 used, at revision 315ca70f; each file's
  sha256 equals the halo-gpu original (final79/remote.sha, 12 of 12 checked after the upload).

All dates are Dec 9, 2026 (UTC).

## 1. Entry

| Field | Value | Source |
|---|---|---|
| Track | ft-nemotron | Pope 00:25Z (B); manifest `track` (filled in 3ace59a1) |
| Model | nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 | recipe yaml `model_revision`; README (replay "revision a9904d24") |
| base_commit | 85b2d5569cf63d621ebe72243f0675e353854675 (the Halo `competition` branch commit "README: note the Dec 4 fixes"). The first ASM commit 2874ed8e has it as parent | Pope 00:25Z "off 85b2d556"; `git log origin/ft/asm-nemotron` |
| Branch tip | 7c584f57 before the Dec 13 paperwork commit; the recipe and eval code are those of 27bbc075, and the later commits change text, the manifest, the folder name `train/` and base.py's opt-in `--unsafe-no-sandbox` (2b96c83d) | `git log 27bbc075..origin/ft/asm-nemotron` |
| Diff vs base | 22 files, +3,896 / -28 at 7c584f57; besides the competition/ manifest, SUBMISSION.md and this sheet, only new files: competition/asm/** (generator, checker, base scorer, sft.py, textgen.py, tests, train/), examples/sft/nemotron_h/nemotron-3.5-lightning-asm-lora.yaml and jinja-templates/nemotron-h/nemotron-3.5-lightning-no-thinking.jinja. Nothing under halo/ | `git diff --stat 85b2d556 origin/ft/asm-nemotron` |
| Named adapter | V2 seed 0, checkpoint-750. Fixed BEFORE sets 7-9 were read | Dean s402 (COORD Requests 09:35Z); Pope 10:10Z |
| Named adapter on HF | HF V2/seed0 @ 901958fa (`adapter/` = weights, config and trainer_state of checkpoint-750) | bake s176 (UPLOADED line); Dean s401 VERIFIED from HF (Dean gave no revision); README "Output" |
| Commit V2 seed 0 ran at | d0600283 = a71e27d1 plus a 3-line preflight in run_seed.sh; recipe unchanged | Dean s401 VERIFIED (HF COMMIT file) |
| Recipe | examples/sft/nemotron_h/nemotron-3.5-lightning-asm-lora.yaml: LoRA r32 / alpha 64 / dropout 0 on q,k,v,o,in_proj,out_proj; lr 5e-5 cosine with 5 warm-up steps; 8 x 2 = 16 rows a step; max_length 2,048; moe_balancing none; seed 0. V2 overrides: max_steps 750 (12,000 rows / 16) and the train-mix dataset | yaml; run_seed.sh `V2) STEPS=750 ... REPLAY=2400` |
| Training command | `OUT_DIR=... HF_HOME=... HF_TOKEN=... bash competition/asm/train/run_seed.sh 0 V2`, run inside the Halo image from a clean clone. It runs `python scripts/training/sft.py <run>/config-chunk.yaml` (one GPU). Seeds 1 and 2: same command with SEED 1 / 2 and GUARD=0, at e99a7bee | run_seed.sh; README "Run"; sft s394 |
| Training rows | 9,600 ASM rows (sft.py: the seed's train items, gold = gcc -O2) plus 2,400 instruction-replay rows (a fifth of the mix) = 12,000 rows, 750 steps; each ASM row is seen once | README table; run_seed.sh |
| Seed-0 draw | train.jsonl sha256 6adba733dcb09b787f81cff53c969ff05adcde5d7d936d8942e83e04269eec5f (run_seed.sh refuses seed 0 otherwise); replay 393c1c01; train-mix 64714219 | run_seed.sh SEED0_TRAIN_SHA; sft s387 |
| Seed 1 / 2 draws | 73a0830d / b3faf410 | sft s396, s402; bake s181 |
| Generator | competition/asm/generator.py: 10 C-function families. 7 trained (arith, loop, reduce, map, bits, branch, search) and 3 held out (string, struct, recursion), which train never draws. Each item has a C reference, a Python model for the expected output and 12 hidden tests. Dev set 3; final sets 7, 8 and 9 (25 a family each); train skips dev/final reference and stdin keys | generator.py constants; Dean s370 review (COORD Handoffs 00:58Z) |
| Gold | gcc -O2 (gcc 13.3.0, binutils 2.42 in the image). Every gold of the eval sets passes the checker | bake s156, s158 |
| Checker | competition/asm/checker.py. It assembles and links the answer and runs it against the hidden tests inside bubblewrap (no network), with rlimits and a seccomp no-fork filter. The screen refuses libc/reference calls, syscalls, .incbin/.include and extra globals. Stages: screen, assemble, link, run, abi, compare, ok | bake s156-s160; Dean s368, s370 reviews |
| Replay rows | train/replay.jsonl.gz: 2,436 rows (sha 67a7367d, uncompressed). They are the base model's own greedy no-thinking replies (cap 1,024 tokens; replies cut at the cap dropped) from the Lightning anchor set b9b23b1a (competition/svg/anchors.py @ 3603ca15) | README "Instruction replay" |
| Replay sources and licences | `chat`: 1,271 requests from databricks/databricks-dolly-15k train @ bdd27f4d, CC BY-SA 3.0. `format`: 1,165 from allenai/tulu-3-sft-personas-instruction-following train @ fe0c7d35, ODC-BY | README |
| Replay dedup | A row is dropped if its prompt or reply shares a 10-word run with the guard sources (GSM8K test, MMLU test, IFEval 541, BFCL v3; 16,742 texts): 17 + 1 dropped, 0 of 2,436 overlap. Each job rechecks its 2,400 (0/2,400 on every run) | README; sft s387, s396, s409, s413 |
| Replay disclosure | The format family is IFEval-style constraint prompts, the same task type as the instructions guard. It was added after a guard read of the same 446 IFEval items, so the recipe choice is not blind to the guard | README; Dean s386 (COORD Requests 05:35Z, disclosure 1) |
| Training data on HF | Dataset `tech-cosmos-halo/asm-nemotron-sft` @ ea2217b8 (private): `train.jsonl` + `replay.jsonl` of V2 seeds 0-2 and V2H seed 0, byte copies of `asm-nemotron-runs` @ 315ca70f, `SHA256SUMS`, card with `license: other` and a TODO. Each run folder of the model repo also holds `config-variant.yaml` | sft s425 (Pope 18:00Z); Dean s426 matched all 8 files' LFS sha256 or git blob id with the runs repo |
| Hardware: Daytona halo-gpu, one NVIDIA RTX PRO 6000 (97 GB) | step-1 base (cap 1,024); 1-shot base probe on dev 3 (the base rows every dev-3 read pairs with); V0 seed 0 train, read and guard | sft s387 ("IT IS AN H200 NOW ... not the RTX PRO 6000 of every earlier sandbox"); README timing table |
| Hardware: Daytona halo-gpu, one H200 (141 GB, 24 CPUs), up 07:11Z-16:15Z | V2 seeds 0-2 (train, dev-3 read, V2 s0 guard); base 3-shot; final 7-9 read; V2H with holdout10; V2O1 with fresh13, its guard and confirm14 | sft s387; Pope 08:45Z; Dean STATE s423/s424 |
| Hardware: a Slurm cluster (H200 and H100 nodes) | No ASM number. V1-V4 were submitted (jobs 1321874-77) but never ran: the H200s were busy and the H100 nodes hit mmap ENOMEM at load. They were dropped when V2 won | Pope 05:45Z, 07:05Z, 09:25Z |
| Image | Every Daytona run used public.ecr.aws/whitecircle/halo:blackwell-1.3.0, the H200 included. The README's Slurm line names hopper-1.3.0 | ~/infra/Dockerfile.halo-gpu `FROM` (current file); ~/.local/bin/halo-run header; README |
| Agents | Claude Code: Cardinals sft (lead) and bake (checker, splits) on claude-opus-5-5, the Dean on claude-fable-5-2. Devils rounds 0816Z and 1006Z (advisors, no shipped code): neon = google/gemini-4-neon via OpenRouter, astra = gpt-6.2-astra via OpenAI, fable = claude-fable-5-2 | `conclave status` (sft, bake "claude / opus"); logs/loop-dean.log (claude-fable-5-2); devils/2026-12-09T0816Z.md, T1006Z.md headers; earlier manifest agents line "Claude Code opus-5-5, fable-5-2" (COORD 06:35Z Dec 4) |
| final_review, run.minutes | final_review false; run.minutes 82: run.command as in the clone's YAML, rc 0, 4,911.3 s (06:11:41-07:33:33Z Dec 12), fresh clone of 2b96c83d, one H200 node with 24 CPUs, GPU idle before, bubblewrap OK; HF cache held neither the Nemotron base nor RUNS (both downloaded in the run); toolchain gcc 13.3.0, binutils 2.42 | submission.yaml; log `state/bake/logs/s258-holder-r2.log`; COORD Dean s641 VERIFIED |

## 2. Final sets 7-9 (read once, after the named adapter was fixed)

Setting: eval sets 7, 8 and 9, 10 items a family (300 items: 210 trained families, 90 held). Greedy, 1-shot worked example,
cap 2,048 new tokens, checkpoint-750. Base and adapters were read on the same H200 at b6886811 (sft s395, s402-s406).
Intervals are paired item bootstraps.

| Model | ALL pass | gain vs base, 95% CI | trained families (210) | held families (90) | Source |
|---|---|---|---|---|---|
| Base | 1/300 = .003 (eval7 0, eval8 1 (search), eval9 0) | | .005 | 0 | sft s403; Dean s410 |
| V2 seed 0 (NAMED) | 88/300 = .293 (25/33/30) | +.290 [.240,.343] | .419; +.414 [.348,.481] | 0/90 | Dean s410 VERIFIED; sft s404; bake s186 |
| V2 seed 1 | 87/300 = .290 (26/29/32) | +.287 [.237,.340] | .405; +.400 [.333,.467] | 2/90 (string), +.022 [.000,.056] | Dean s411 VERIFIED |
| V2 seed 2 | 95/300 = .317 (32/29/34) | +.313 [.260,.367] | .448; +.443 [.376,.514] | 1/90 (asm-eval-800097) | Dean s412 VERIFIED |
| 3-seed mean | .300 | +.297 [.250,.344] (Dean, 20k draws); +.2967 [.2511,.3433] (sft, 2k draws); +.297 [.250,.344] (bake) | .424; +.419 [.360,.479] (Dean), [.3587,.4810] (sft) | .011; +.011 [.000,.030] | Dean s412 VERIFIED; sft s406; bake s187 |

Per family, sets 7-9, passes of 30 (counted from HF final79 @ 315ca70f; the totals match Dean s410-s412 and the Dean's s425 recount):

| Family | base | s0 (named) | s1 | s2 |
|---|---|---|---|---|
| arith | 0 | 2 | 1 | 2 |
| loop | 0 | 10 | 7 | 10 |
| reduce | 0 | 23 | 20 | 24 |
| map | 0 | 19 | 22 | 22 |
| bits | 0 | 4 | 4 | 6 |
| branch | 0 | 10 | 12 | 9 |
| search | 1 | 20 | 19 | 21 |
| string (held) | 0 | 0 | 2 | 1 |
| struct (held) | 0 | 0 | 0 | 0 |
| recursion (held) | 0 | 0 | 0 | 0 |
| total | 1 | 88 | 87 | 95 |

- 7-9 rows on HF: final79/{base,V2-seed0,V2-seed1,V2-seed2}-eval{7,8,9}.jsonl @ 315ca70f, with final79/remote.sha (the
  halo-gpu sha256 of each, e.g. base-eval7 8025f459, V2-seed0-eval7 f05406cc). Dean s425 recomputed from them: base 1/300, s0 88,
  s1 87, s2 95; s0 +.290 [.24,.34], 3-seed +.2967 [.251,.343] (5,000 draws, Random(0)).

Dev set 3 (10 a family, 100 items). These reads were used for SELECTION (the V2 pick and the GRPO bar), not for the headline.
Adapters were read on the card named; the base rows came from the RTX PRO 6000 (see section 8).

| Model | card | ALL | paired vs base | trained | held | Source |
|---|---|---|---|---|---|---|
| Base, 1-shot (rows c288fb1e) | RTX PRO 6000 | .01 (arith 1/10) | | .014 | 0/30 | sft s371; Dean s374 VERIFIED |
| Base, 3-shot | H200 | .02 | +.01 [-.02,+.05] vs 1-shot base | .029 | 0 | sft s394. Below .10, so the 1-shot base stays the baseline (Pope 08:30Z item 3) |
| V0 seed 0 (rows 0dd087ea) | RTX PRO 6000 | .32 | +.31 [.21,.41] | .457, +.443 [.314,.571] | 0/30 | sft s371; Dean s377, s378 VERIFIED |
| V2 seed 0 (rows dde5f252) | H200 | .32 | +.31 [.22,.41] | .443, +.429 [.30,.557] | 1/30, +.033 [0,.10] | Dean s401 VERIFIED (HF V2/seed0) |
| V2 seed 1 | H200 | .30 | +.29 [.20,.39] | .414, +.40 [.271,.529] | +.033 [0,.10] | sft s398 (HF V2/seed1 @ 28583c1a) |
| V2 seed 2 | H200 | .32 | +.31 [.21,.41] | .457, +.443 [.314,.571] | 0 | sft s402; Dean s407 (HF V2/seed2 @ 09d1ae44) |
| V2H seed 0 | H200 | .27 | +.26 [.17,.35] | .371, +.357 [.243,.471] | +.033 [0,.10] | sft s410; Dean s415 (descriptive) |
| V2O1 seed 0 | H200 | .36 | +.35 [.26,.45] | .514, +.50 [.386,.614] | 0 | sft s415; Dean s417 (descriptive, post hoc) |

V2 seed 0 dev 3 by family: arith 0, loop .2, reduce .6, map 1, bits .2, branch .3, search .8, string .1, struct 0, recursion 0
(sft s390).

Training cost (seconds, peak GPU memory):

| Run | Seconds | Peak memory | Source |
|---|---|---|---|
| V0 s0, RTX, 600 steps | 2,017 | 67.9 GiB | sft s371 |
| V2 s0, H200 | 1,438 | 69.7 GiB | sft s391 |
| V2 s1, H200 | 1,474 | 69,886 MiB | sft s398 |
| V2 s2, H200 | 1,476 | 70,531 MiB | sft s402 |

sft s414 gives V2 s0 as "2,017 s/67.9 GiB on the older H200 run". That figure is V0's RTX run (sft s371/s391).

## 3. Guard (original guard, code 3603ca15)

Areas: math (GSM8K test, 300), knowledge (MMLU, 400, plus 1,500 more for a pooled 1,900), instructions (IFEval, 446) and tools
(BFCL, 260). Item-id shas are asserted equal across runs. Base (adapter off) and adapter were scored in one process on the same
GPU.
RULE: FAIL if any area's 95% paired interval, or the pooled knowledge interval, lies wholly below 0 (README "The guard").
Pope 10:25Z item 5 framing: "about 1 point lost on average, not significant (pooled -.009 [-.020,+.002])", not "no regression".

| Area | n | base (H200) | V2 s0 (named) | diff [95%] |
|---|---|---|---|---|
| math | 300 | .9433 | .9400 | -.003 [-.023,+.017] |
| knowledge | 400 | .7650 | .7525 | -.013 [-.043,+.015] |
| instructions | 446 | .7422 | .7197 | -.022 [-.058,+.011] |
| tools | 260 | .7538 | .7385 | -.015 [-.058,+.023] |
| knowledge pooled | 1,900 | | | -.009 [-.020,+.002] (sft: -.0095 [-.0200,+.0021]) |
| Verdict | | | | PASS: no area wholly below 0 |

Sources: Dean s401 VERIFIED from HF guard-summary; sides from sft s390, s391, s394. HF: V2/seed0/guard/ and guard.log @ 901958fa.
ext (1,500 MMLU) sides .7567 / .7480 (sft s394).

| Area | V0 seed 0 (RTX PRO 6000) diff, base -> adapter | V2O1 seed 0 (H200) diff, base -> adapter |
|---|---|---|
| math | +.003 [-.023,+.030], .940 -> .943 | -.007 [-.030,+.017], .943 -> .937 |
| knowledge | -.013 [-.037,+.013], .775 -> .762 | -.015 [-.037,+.007], .765 -> .750 |
| instructions | -.040 [-.076,-.004], .749 -> .709: WHOLLY BELOW 0 | -.018 [-.052,+.016], .742 -> .724 |
| tools | +.019 [-.023,+.058], .731 -> .750 | +.004 [-.038,+.046], .754 -> .758 |
| pooled knowledge | -.0068 [-.0179,+.0037] | -.0053 [-.0147,+.0037] |
| Verdict | FAIL | PASS (eligible) |
| Source | sft s373; COORD Results 04:16Z | sft s419; Dean s421 (checked the intervals, not the label); HF V2O1/seed0/guard @ 4caea440 |

- IFEval split (bake s177, descriptive). V0 lost 43 items and won 25. Count/length instructions .714 -> .676, others
  .861 -> .841. V2 lost 38 and won 28. Count/length .725 -> .679, others .844 -> .849. bake: "replay fixed the non-count losses;
  what is left is count/length".
- Seeds 1 and 2 had no guard (Dean s402: variance only).

## 4. Template disclosure

A template is an item's C source with integer constants masked and whitespace collapsed (bake s177; `generator.template_key` =
sha256 of the same mask, equal on 20,200 sources per bake s182). The seed-0 draw has 3,175 templates.

| Fact | Value | Source |
|---|---|---|
| Share of eval items whose template is in the seed-0 train draw (25 a family) | dev 3 136/250 (54.4%); finals 7-9 405/750 (54.0%). Trained-family items only: 77% | bake s177 |
| ... by family (dev 3; finals) | loop, reduce, map, search 100% / 100%; branch 21/25, 64/75; bits 15/25, 40/75; arith 0/25, 1/75; held 0 | bake s177 |
| Pinned 7-9 read (10 a family, 300 items), per seed's own draw | s0 157 (52.3%), s1 155 (51.7%), s2 161 (53.7%), union 169; arith 0 in every seed | bake s179, s181 |
| With operators masked too | dev 3 148/250, finals 449/750 | bake s177 |

Dev-3 split, V2 seed 0 vs base, 1-shot (Pope 09:25Z item):

| Group | n | gain [95%] | Source |
|---|---|---|---|
| template seen | 53 | +.566 [.434,.698] (base 0 -> 30) | bake s178; Dean s402 VERIFIED (byte-identical rerun) |
| template unseen (arith 10, bits 5, branch 2) | 17 | +.000 [-.176,+.176] (1 -> 1) | same |
| held families | 30 | +.033 [0,+.100] | same |
| all unseen incl. held | 47 | +.021 [-.043,+.106] | bake s178 |

7-9 split (descriptive only by Pope 10:25Z item 1: on 7-9 the unseen items are only arith/bits/branch, so it measures family
difficulty, not transfer):

| Group | n | gain [95%] | Source |
|---|---|---|---|
| s0 (named) template seen | 157 | +.529 [.452,.605] (1 -> 84) | bake s186, s187 |
| s0 template unseen | 53 | +.075 [.019,.151] (0 -> 4: arith 2/30, bits 1/16, branch 1/7) | bake s186 |
| s0 held | 90 | 0/90 | bake s186; Dean s410 |
| 3-seed template seen | 169 | +.511 [.442,.578] | bake s187 |
| 3-seed template unseen | 61 | +.082 [.033,.142] | bake s187 |
| 3-seed held | 90 | +.011 [.000,.030] | bake s187 |
| Within family, (item, seed) pairs seen vs unseen | | bits 10/44 vs 4/46; branch 28/69 vs 3/21 | bake s187 |

Dose-response, 3-seed. Pass gain by the number of the seed's train rows sharing the item's template (bake s187;
/tmp/bake-final/dose.out):

| Rows sharing the template | 0 | 1 | 2-3 | 4-7 | 8-15 | 16-31 | 32+ |
|---|---|---|---|---|---|---|---|
| n | 61 | 19 | 22 | 24 | 40 | 38 | 74 |
| gain | +.08 | +.16 | +.25 | +.35 | +.53 | +.59 | +.64 |

The gain rises with every bin. Gold-asm skeleton among template-seen items (immediates masked in the gold): skeleton seen
+.554 (n 135) vs new skeleton +.365 [.239,.495] (n 37, mostly branch) (bake s187).

Pinned headline rules and their outcome:
- Pope 09:25Z. If the unseen-template gain is about 0, the headline becomes "learns seen templates". Outcome on dev 3: +.000,
  n=17. Flagged to the Pope (Dean s402, COORD 09:35Z).
- Pope 10:10Z, pinned before 7-9. On V2 s0 7-9: unseen-template CI lo > 0 gives "learns to write correct asm for new functions
  within trained families"; otherwise "learns trained problem templates (new constants); no measured transfer to new templates
  or held families".
- Pope 10:25Z, amending 10:10Z before any 7-9 row: the unseen split is DESCRIPTIVE only and carries no headline. The framing
  for the writeup is "the gain is confined to trained templates with new constants (54% of eval items share one, disclosed);
  none on held families or arith". Transfer is decided by the V2H ablation instead (section 5).
- Outcome against the 10:10Z wording: the measured s0 7-9 unseen CI is [.019,.151], so lo > 0. No Pope or Dean line records a
  verdict under the 10:10Z rule, because 10:25Z superseded it.
- Pope 17:35Z Dec 9: the writeup uses the 10:25Z framing. The transfer claim rests only on the pre-registered V2H result
  (section 5); the 7-9 unseen-template split (+.075 [.019,.151]) is descriptive and family-confounded (arith/bits/branch only).

## 5. V2H template-holdout transfer (pre-registered, Pope 10:25Z item 3)

- Recipe: V2 with every template whose key is 0 mod 5 held out of the draw. 648 of 3,175 templates; 2,091 of 9,600 seed-0
  rows replaced from 596 other templates; 7,509 rows shared with V2 s0. Draw sha de653274; commit 8e39767f. Trained 1,485 s,
  peak 70,391 MiB, H200. Sources: bake s182; Dean s406; sft s400, s409.
- Eval: holdout set 10, map/search/reduce/loop, 25 held-template plus 25 trained-template items a family (200 items).
  22 distinct held templates: loop 8, map 1, reduce 8, search 5. Read on the H200, 1-shot greedy cap 2,048 (sft s400, s411).
- Rule, pinned before the read (Dean s406): a template-clustered paired bootstrap on the held-template group, V2H vs base
  (22 templates, 2,000 resamples, Random(0)). CI lo > 0 means "transfers to new templates within trained families".

| Item | Value | Source |
|---|---|---|
| held template: base -> V2H | .01 -> .22, +.210, CLUSTERED [+.077,+.471] -> TRANSFERS | Dean s416 VERIFIED (own script = bake probe-s183); bake s190 |
| held template, item-level (descriptive) | [+.12,+.30] (Dean), [+.120,+.300] (bake), [.13,.30] (sft) | Dean s416; bake s190; sft s411 |
| trained template, V2H | .03 -> .64, +.610 [+.448,+.776] (clustered, 47 templates) | Dean s416 |
| V2 s0 on the same items (it trained these templates, so not clean) | held template .65, +.640 [+.430,+.796]; trained template +.610 | Dean s416; sft s411 |
| Retention | V2H held / V2 s0 held = .210/.640 = 0.33 (Dean, sft); V2H held / V2H trained = .210/.610 = 0.34 (bake) | Dean s416; bake s190 |
| Per family, held-template gain | reduce +.40, loop +.32, search +.12, map 0 (one template x 25) | Dean s416; bake s190 |
| V2H pass by family over both halves | map .30, loop .32, reduce .62, search .48 | sft s411 |
| Wins / losses, held template | 22 / 1 | Dean s416; bake s190 |
| Rows sha | base be310a42, V2H fd4d4ae6, V2 s0 3843f81e | Dean s416 |
| HF | holdout10 @ b1f683a7; V2H/seed0 @ b36bd24a | sft s411; sft s410; Dean s415 |

V2H only supports a claim about the recipe. The named adapter stays V2 s0 (Pope 10:25Z item 3).

## 6. V2O1: post-hoc labelled finding (never the named adapter)

- Recipe: V2 with gold at gcc -O1, and bits answers' immediates written in hex (same .text, checked by objcopy on 1,605 of 1,605
  seed-0 bits answers). Prompt and -O2 worked example unchanged. Commit 27bbc075; trained 1,437 s, peak 69,906 MiB, H200.
  Sources: Pope 12:25Z; sft s408, s414; Dean s414 review.
- The $0 gate passed first: dev 3 250/250 pass at -O1, max row 1,097 tokens (bake s188).
- Label: the effect read is -O1 and hex bits together. The gain is the hex bits immediates, not -O1 (Dean s414, s419).

| Read | Value | Source |
|---|---|---|
| fresh13 (set 13, arith+bits, 100 a family, 200 items; 195 templates, so no clustering) | base .045, V2 s0 .07, V2O1 .29 | sft s416; bake s193 |
| Rule (pinned 12:25Z): V2O1 - V2 s0, arith+bits | +.220 [.160,.285] -> PASS (Dean: own 10k bootstrap, same interval; sft identical) | Dean s419 VERIFIED; sft s416 |
| Split | bits 7 -> 50 of 100, +.43 [.33,.53]; arith 7 -> 8, +.01 [-.04,.06] | Dean s419 |
| V2 s0 vs base, fresh13 | +.025 [-.02,+.065] | sft s416 |
| fresh13 rows sha / HF | base 3a615c76, V2s0 180adf4f, V2O1 eb0d1515; HF fresh13 @ d394c839 | sft s416; Dean s419 |
| V2O1 guard | PASS / eligible (table in section 3) | sft s419; Dean s421 |
| confirm14 rule (Pope 14:25Z (A)): sets 14-16, all 10 families, 10 a family. Decided on the 298 distinct items (Dean s419 pin; 2 search duplicates dropped: asm-eval-1500092 = 1400020, 1600099 = 1400065, Dean s423). V2O1 - V2 s0 ALL CI lo > 0 AND guard eligible means the user MAY switch | | Pope 14:25Z; Dean s419, s423 |
| confirm14, distinct 298, V2O1 - V2 s0 | +.037. Dean: boot 10k [-.010,+.084], normal [-.009,+.083]. sft [-.007,+.087]. bake [-.007,+.087]. -> FAILS. V2 s0 stays named | Dean s423 VERIFIED; sft s421; bake s201 |
| pooled 300 | +.037. sft/bake [-.010,+.083]; Dean [-.0100,+.0833] | sft s421; bake s201; Dean s423 |
| template-clustered (210 templates, secondary) | +.037. sft [-.008,+.084]; bake [-.010,+.084] | sft s421; bake s201 |
| bits n=30 | .033 -> .467, +.433 [.267,.600] (all three) | Dean s423; sft s421; bake s201 |
| non-bits n=268 | -.007. sft/bake [-.056,+.037]; Dean [-.052,+.037] | same |
| vs base, distinct 298 | pass base .017, V2 s0 .312, V2O1 .349. V2 s0 +.295: sft/bake [.242,.349], Dean [.242,.352]. V2O1 +.332: sft [.279,.386], Dean [.279,.389] | sft s421; Dean s423 |
| held families (90) | .011 both | sft s421 |
| confirm14 rows sha (sets 14/15/16) | base 0ffc9e33/31ca2554/39edffa6; V2s0 00e299c4/65ada151/93ae8b83; V2O1 b8a3db45/66b6cef8/55fb7485 | sft s421 |
| HF | confirm14 @ 8d755a8a (19 files, byte-identical to /scratch, Dean s423); V2O1/seed0 @ edf0318a(af4e); V2O1/seed0/guard @ 4caea440 | sft s415, s421; Dean s423 |

The CIs differ between sft, bake and the Dean only through the bootstrap draws (sft: 2,000 resamples, seed 0, as base.paired;
Dean: 10,000; Dean s423 "CIs differ only by draws"). The verdict is the same in every read.

## 7. Dropped, and why

| Item | Why | Source |
|---|---|---|
| Base cap 1,024 without an example (step 1: .01, format 45 cut at the cap) | Replaced by the fair eval setting: 1 worked example, cap 2,048 | Pope 01:30Z (b); sft s369, s371 |
| GRPO, round 1 (after V0) | Pope 03:20Z: guard first, GRPO only on PASS. The V0 guard FAILED (instructions -.040 [-.076,-.004]), so no GRPO. The reward (bake/asm-checker 29509021; merged for its test on bake/asm-grpo f6864ed2, 108/108 tests pass on the H200) was never used to train | Pope 03:20Z; sft s373; bake s164, s176 |
| V0 recipe (no replay) | Guard FAIL (above). Pope 05:20Z: fix the recipe (option b) | Pope 05:20Z |
| V1 (V0 read at ckpt-300), V3 (0.5x lr), V4 (V2+V3) | V2 met the pinned rule first (guard eligible), so the others were not needed. Their Slurm jobs never ran | Pope 05:20Z rule, 09:25Z; Dean s401 |
| LoRA scaled at inference (0.75x, 0.5x) | Fail-path item only. V2 passed, so it never ran | Pope 08:30Z item 2; sft s391 |
| Base with 3 worked examples as the baseline | Measured at .02 (+.01 [-.02,+.05]), not above .10, so the 1-shot base stays | Pope 08:30Z item 3; sft s394 |
| pass@8 and GRPO, round 2 | Dropped by all 3 Devils (1006Z). pass@8 answers a sampling question, not transfer; GRPO has no reward signal where the model scores 0 (arith, unseen templates); the hour went to the template holdout. Code b6886811 (base.py --samples) stays on the branch, never run | Pope 10:25Z item 2; devils/2026-12-09T1006Z.md; sft s400 |
| Hex immediates in seeds 1-2 | A recipe change, so not allowed for the pinned seeds. Tried later only as part of V2O1 | Dean s401 |
| V2O1 as the named adapter | The confirm14 rule FAILED (+.037 [-.010,+.084]) | Pope 14:25Z; Dean s423 |
| Tuning on held families | Never done: held 0/30 is disclosed plainly | Pope 03:20Z |
| Nemotron SVG entry (context) | Closed before ASM began. ft/svg-nemotron is kept and nothing is filed from it | Pope 00:25Z (A) |

## 8. Eval-setting caveats

| Caveat | Fact | Source |
|---|---|---|
| Prompt | Instructions plus ONE worked example: asm-train-9900000, family reduce, train seed 99 (seed 99 is refused for training), disjoint from dev/final keys, with its C source and gcc -O2 gold; then the item. The same prompt is used for base, training rows and every read | Pope 01:30Z (b); sft s371; Dean s372 review |
| Decoding | Greedy (temperature 0), one completion an item, no-thinking chat template (f1b747df), batch 64 | run_seed.sh read step; sft s395 ("k=1 path ... temp 0 default"); README |
| Cap | 2,048 new tokens. The base answer is cut at the cap in .17 of items on dev 3 (1-shot); V0 in .01 | sft s371 |
| Items | 10 a family (prefix of the 25-a-family sets), 12 hidden tests an item | run_seed.sh; generator.py |
| Base rows on RTX vs H200 | Dev-3 base rows (c288fb1e) are from the RTX PRO 6000. Every dev-3 adapter read from V2 on (V2 s0-2, V2H, V2O1) was on the H200 and paired against those RTX rows (disclosure 3). Sets 7-9, holdout10, fresh13 and confirm14 read the base and adapters on the same H200 | sft s387; Dean s386 (disclosure 3) |
| Do the two cards agree on the base? | Not measured on the ASM eval: the 1-shot dev-3 base was never re-read on the H200, and the 3-shot H200 base is a different prompt. The guard base sides (same item lists) differ by card: math .940 RTX vs .9433 H200, knowledge 400 .775 vs .7650, instructions .749 vs .7422, tools .731 vs .7538. README: "A Hopper GPU does not repeat the RTX PRO 6000's arithmetic bit for bit" | sft s373 (RTX), sft s390/s391/s394 (H200); README |
| Rescore | The V0 and base dev-3 rows were rescored with the final checker (940d5df4/5b69e5f2): 0 verdict changes | sft s372; Dean s378 VERIFIED |
| The checker's known limit | The answer binary is static non-PIE, so an indirect call to a hard-coded libc address is not blocked (judged implausible) | bake COORD Handoffs 00:40Z |

## Open questions (not sourced)

Resolved in s425: the 7-9 rows are on HF (final79 @ 315ca70f). V2/seed0 @ 901958fa is HF's own commit "V2/seed0 at d0600283". The sft Cardinal ran on Claude Code with Claude Opus (`conclave status`: "sft (claude / opus)").

1. The licence of the generated rows, the replay rows and the adapter is the user's to set (dataset card: `license: other`, TODO).
2. Resolved (Pope 17:35Z): the 10:25Z framing; see section 4.
3. The RTX vs H200 agreement on the ASM base is not measured (only guard base sides differ by card).
4. V0 seed 0 (dd89fca7 ckpt-600) adapter and rows are not on HF (hq ~/svg-artifacts/asm-sft-seed0-dd89fca7 only).
5. The image on the H200 sandbox is taken from today's Dockerfile.halo-gpu (blackwell-1.3.0); the Dec 9 07:11Z create log was not
   re-read.
6. The ASM total spend was NOT FOUND as one figure. The last tally is "~$32 of $80" projected at sft s387; the H200 stayed up to
   16:15Z under the $150 cap.
