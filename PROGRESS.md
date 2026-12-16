# PROGRESS.md — Token Alignment & Arithmetic Errors in Small LMs (COMS 4705)

Last updated: Dec 15, 2026

## READ FIRST
- Code lives in `src/` (common.py, data.py, train.py, run_all.py, check_tokenization.py, diag.py) and `analysis/` (viability.py, h1_regression.py, per_length.py). Read it before changing it; extend rather than rewrite.
- A run is done iff `runs/<run_id>/results.json` exists. `train.run_one` skips done runs and resumes unfinished ones from `last.pt` (saved every `eval_every` steps). To change a config, use a NEW `tag` (otherwise the old results.json makes it skip).
- NEVER call `model.train()` / `model.eval()` directly. Use `train.set_mode(model, True/False)`. The installed transformers makes a Hugging Face "kernels" API request on every call, which causes 429 rate-limit crashes (see Known issues).
- Do not over-claim. Several earlier statements in this project were wrong and had to be corrected (see "Corrections"). Verify with data before concluding.
- After any task: tick the checklist, update Findings, add a Session log line. Do not edit between the RUNS_TABLE markers (the table is regenerated automatically; it may be stale in a copy of this file).
- User constraints: wants all code shown in the chat (not separate files). Wants explicit step-by-step instructions (exact file, location, command). Jay is near usage limits, so keep responses tight. Design changes do not need TA sign-off (TA said we're good).

## STATUS SUMMARY (Dec 15, 2026)
- All planned experiments and analyses are DONE: 160M grid (9 runs), 410M seed 0 (3 runs), H1 (3 seeds + robustness + 410M), H2(a) and H2(b), error profile, few-shot baseline. No more training is required.
- Remaining: (1) eyeball a few few-shot predictions, (2) figures (analysis/figures.py -> figures/), (3) writeup (the bulk), (4) optional: 410M default seeds 1 and 2 (~100 min GPU) to make the size claim 3-seed; digit-level boundary analysis.
- Headline results for the writeup: (a) format effect: 160M default 0.791 +- 0.022, commas 0.997, spaced 1.000; 410M default 0.929, commas/spaced 1.000. (b) H1: negative misalignment coefficient in 3/3 seeds (-0.11 to -0.31), survives len_a x len_b interaction and token count (shrinks 11-36%), small log-loss gain; 410M -0.091. (c) H2(b): the default-vs-reformatted gap grows with misalignment but is also present at mis=0, so alignment is not isolated. (d) H2(a): no cross-format transfer. (e) Errors are digit slips, carry-heavy. (f) Few-shot untuned Pythia is at the floor.

## Research question
Does token misalignment between operands in integer addition predict errors in a small pretrained LM (Pythia 160M/410M) beyond digit length and carry structure, and does input reformatting that improves alignment reduce errors?
- H1: misalignment score predicts exact-match failure after controlling for len_a, len_b, carry_count, longest_chain (logistic regression; LR test + held-out log loss vs. length+carry-only baseline).
- H2: reformatting reduces errors, esp. for problems misaligned under the default format. (a) default-trained model evaluated on reformatted inputs (no retraining); (b) separately fine-tuned models per format. Both grouped by DEFAULT-format misalignment, same test problems.
- Stretch: does the benefit shrink with model size (160M vs 410M)?
- Team: Jay = data, formatting, labeling, training. Gyuri = evaluation, regression, error analysis. Both write.

## Fixed design decisions
- Input formats: default `48731 + 9205 =`; commas `48,731 + 9,205 =`; spaced `4 8 7 3 1 + 9 2 0 5 =`.
- ANSWER FORMAT (changed Dec 13): digits REVERSED, one token per digit, i.e. 57936 -> ` 6 3 9 7 5` + EOS (config `ans='revspaced'`; tokens 'Ġ6','Ġ3','Ġ9','Ġ7','Ġ5'). Held fixed across all three input formats and both model sizes, so H1/H2 are unaffected (misalignment is computed on input operands only). `parse_ans` undoes the reversal, so preds.parquet always stores the normal sum string and exact match compares to `str(sum)`. Loss on answer tokens only. This replaces the original plain ` 57936` answer, which learned too slowly (see Findings).
- Data: operands 1-8 digits (independent lengths), half of problems carry-boosted; pool of 200k train / 5k dev / 10k test / 5k lengen (9-10 digits). Disjoint by UNORDERED operand pair. Fixed seeds (pool seed 0, lengen seed 1).
- TRAINING SET SIZE (changed Dec 13): the grid trains on the FIRST 20,000 train rows (`max_train=20000`), same subset for every seed/format. Reason: with all 200k problems the 160M model reaches 0.996 test accuracy (~40 errors in 10k), which leaves too few errors for H1/H2 to be testable. Dev/test/lengen are unchanged. Disclose in the writeup that N was chosen to leave measurable error variance, and that it was picked after looking at seed-0 test accuracy.
- Grid config (160m): lr 1e-4, bs 128, epochs 40, warmup 100, eval_every 500, patience 10, dev_n 1000, ans='revspaced', max_train=20000.
- Misalignment score: for k in 1..min(len_a,len_b)-1 digits from the right, count k where exactly one operand has a token boundary after k digits (Pythia tokenizer, offset mapping). Columns: mis_default, mis_commas, mis_spaced.
- Models: EleutherAI/pythia-160m, pythia-410m (same tokenizer). Seeds 0,1,2 (seed only controls data order; Pythia has no dropout, so CIs reflect order variance only; say so in the writeup). 18 runs planned.
- Eval: greedy decoding, exact match. Default-format runs also evaluate test/lengen under the other two formats at the end (inference-time reformatting), saved in preds.parquet.
- Same hyperparameters across formats within a model size.

## Environment
- Current: Windows desktop, RTX 3060 12 GB, Python 3.12 venv (`.venv312`, now in .gitignore), CUDA build of torch, project at `C:\Users\jayhk\NLP-Final`, shell = CMD in VS Code. Earlier work (tokenization check, dataset, analysis scripts) was done on a Mac at `~/nlp_token_alignment`, then moved via GitHub.
- GCP: NOT set up (skipped). Colab: not used.
- Project root = repo folder, or `$NLP_PROJECT` if set. `data/`, `runs/` are git-ignored; `data/problems.parquet` was REBUILT on the desktop.
- Device is auto-selected (cuda/mps/cpu) by `train.get_device()`. bf16 autocast works on the 3060.
- Launch: `python src/run_all.py {smoke|sweep|160m|410m}`. Safe to Ctrl+C and re-run: finished runs are skipped, the unfinished one resumes from `last.pt` (lose at most ~500 steps).
- Speed: full 200k-problem run (8 epochs, revspaced) = 12,496 steps, 38.7 min. 20k-problem runs (40 epochs, ~6k steps) estimated ~20 min each.
- 410M: fp32 weights + AdamW is ~7 GB before activations; tight in 12 GB (1.1 GB used by Windows). Options: smaller batch + grad accumulation, 8-bit optimizer, or a rented GPU. Decide after 160M works.
- Hugging Face: user has an account (university email). Whether `hf auth login` was completed is unconfirmed. The set_mode patch is the real fix.

## Current state of src/train.py (all edits made on the desktop, check they are committed)
- Device patches: `get_device()`, `amp_ctx(device)`, GradScaler only on cuda without bf16, `torch.load(..., map_location='cpu')`, conditional `empty_cache`.
- `set_mode(model, training)` = `torch.nn.Module.train(model, training)`; used in `generate_answers`, once before the training loop, and after each `evaluate`.
- `max_len` config option: filters train and dev to problems with len_a, len_b <= max_len (test/lengen stay unfiltered, so their accuracy is meaningless for these runs).
- Answer-format support (Dec 13): `ans_str(s, mode)` and `parse_ans(txt, mode)` above `encode_prompts`; modes `plain` | `rev` | `revspaced`. `encode_answers(tok, df, mode)`, `evaluate(model, tok, df, fmt, ans='plain', bs=256)`; `run_one` does `cfg.setdefault('ans','plain')` and passes `cfg['ans']` to encode_answers and both evaluate calls.
- DEFAULT_CFG['160m'] = the grid config above. DEFAULT_CFG['410m'] = lr 5e-5 (untuned), bs 128, epochs 40, warmup 100, eval_every 500, patience 10, max_train 20000, ans='revspaced' (matches 160M except lr). The eval print in run_one now also shows elapsed minutes.
- `torch_dtype=` in from_pretrained is deprecated (harmless); `dtype=` works (diag.py uses it).
- Optional, not implemented: `make_extra_train` / `extra=True` (more unique training data); not needed now.

## Drive/disk layout
- data/problems.parquet: pid, a, b, sum, split, len_a, len_b, carry_count, longest_chain, mis_default, mis_commas, mis_spaced
- runs/<model>_<fmt>_s<seed>[_<tag>]/: last.pt (resume), best.pt, status.json, results.json (done marker), preds.parquet (pid, split, eval_fmt, pred, correct)
- RENAMES (Dec 13): `runs/160m_default_s0` (full 200k data, test 0.996) was renamed to `160m_default_s0_full` (ceiling reference only). `runs/160m_default_s0_n20k` was renamed to `160m_default_s0` so the grid treats it as the done seed-0 default run. Its results.json cfg still shows max_train=20000.
- Runs to EXCLUDE from H1/H2 analysis: smoke, smoke2, `*_len3*` (len3, len3long, len3rev, len3revsp), `*_lr*` (sweep; plain answer format), `160m_default_s0_full`.

## Checklist
- [x] Phase 0: environment set up (desktop)
- [x] Phase 1: tokenization verified
- [x] Phase 2: dataset built; H1 viability OK
- [x] Phase 3: smoke test + kill/resume verified; diag.py ruled out generation/padding bugs
- [x] Phase 4: LR sweep (lr=1e-4 chosen)
- [x] Phase 4b: model learns addition: reversed one-token-per-digit answers fixed it (len3 dev 1.000; full data test 0.996). Training size set to 20k to leave error variance (seed-0 test 0.804).
- [x] Phase 5: 160m runs (3 formats x 3 seeds) done Dec 14 (all 9 hit the 6240-step cap)
- [x] Phase 6: 410m runs done (seed 0 only): default 0.929, spaced 1.000, commas 1.000; bs=128 fits in 12 GB; 50.7 / 59.1 / 56.5 min
- [x] Phase 7: few-shot baseline (analysis/fewshot.py, 410m, 8-shot, first 5000 test problems): at the floor (default 0.012, commas 0.000, spaced 0.000); eyeball a few predictions to rule out a parsing artifact before writing it up
- [x] Phase 8: H1 on real preds: analysis/h1_real.py (3/3 seeds significant) and analysis/h1_robust.py (survives len_a x len_b interaction and token count); 410M seed 0 coef -0.091
- [x] Phase 9: H2(b) grouped comparison (analysis/h2b.py) and H2(a) collapse done; writeup pending
- [x] Phase 10: error categorization (analysis/errors.py, 160m default); optional digit-level boundary analysis not done
- [ ] Phase 11: figures + writeup

## Runs (auto-generated)
<!-- RUNS_TABLE_START -->
| run | status | step | best dev | test | lengen |
|---|---|---|---|---|---|
| 160m_default_s0_len3 | done | 675 | 0.077 | 0.004 | 0.000 |
| 160m_default_s0_len3long | done | 5400 | 0.540 | 0.034 | 0.000 |
| 160m_default_s0_lr0.0001 | done | 3124 | 0.130 | 0.117 | 0.000 |
| 160m_default_s0_lr0.0003 | done | 3000 | 0.102 | 0.094 | 0.000 |
| 160m_default_s0_lr3e-05 | done | 3000 | 0.086 | 0.070 | 0.000 |
| 160m_default_s0_smoke | done | 20 | 0.000 | 0.003 | 0.000 |
| 160m_default_s0_smoke2 | done | 20 | 0.000 | 0.003 | 0.000 |
<!-- RUNS_TABLE_END -->

## Findings so far

### Tokenization (Phase 1)
- Pythia BPE chunks numbers irregularly, not in fixed 3-digit chunks: `48731` -> '487','31'; `123456789` -> '12345','6789'. Answers also chunk irregularly: ` 57936` -> 'Ġ5','79','36'; ` 123456801` -> 'Ġ12','345','68','01'. The misalignment score reflects Pythia's merges, not GPT-style 3-digit chunking. State this in the writeup.
- Commas does NOT force 3-digit chunks: `48,731` -> '48', ',', '7', '31'. It is only a partial alignment fix. Spaced is the only fully aligned format (mis_spaced == 0 for all problems).

### Dataset (Phase 2)
- Sizes: 200000 train / 5000 dev / 10000 test / 5000 lengen. Over all 220000 problems: mis_default = 0 for 134000 (~61%), nonzero for ~39% (max 8). Mean mis: default 0.816, commas 0.25, spaced 0.0.
- H1 viability (on train): R2 of mis_default from cell means over (len_a,len_b) = 0.474; + carry_count = 0.476; + longest_chain = 0.477. So ~52% of misalignment variance is independent of length/carries. 82% of (len_a,len_b,carry_count) groups with n>=30 have >1 distinct mis_default. corr(mis_default, len_a+len_b) = 0.595.
- mis_default is mechanically 0 when min(len_a,len_b) == 1 (18.8% of problems). Regression uses categorical length controls.
- Commas vs default: better for 31.9% of problems, same 61.4%, worse 6.7%.
- Mean mis_default rises with length: ~0 for 2-digit operands, ~2.5 for 7-8 digit pairs.

### Training with the plain answer format (Phases 3-4, before Dec 13)
- Smoke tests pass; kill/resume verified (smoke2 resumed from step 80/117).
- LR sweep (160m, default fmt, seed 0, 2 epochs = 3124 steps, 1000 dev problems, PLAIN answers): lr 3e-5 -> dev 0.086; 1e-4 -> 0.130; 3e-4 -> 0.102. Differences within noise; lr is not the main factor. lr = 1e-4 chosen. lengen = 0.000 everywhere (expected: unseen lengths).
- Gate failed with plain answers: dev 0.13, far below the ~0.5 needed. Diagnostic `src/diag.py` (200 short dev problems; generation bs=256 0.090, bs=1 0.080, teacher-forced 0.105) showed generation/padding/checkpoint loading are NOT broken; the model just hadn't learned addition.
- Error pattern: right magnitude and leading digits but wrong lower digits/carries (117+292 -> 399 vs 409; 192+58 -> 260 vs 250), consistent with the left-to-right output order being hard.

### Answer-format experiments (Dec 13; max_len=3 train/dev, 40 epochs = 5400 steps, lr 1e-4, seed 0, single run each)
Dev exact match (1000 dev problems with len<=3):

| answer mode | dev @ step 2000 | dev @ step 5400 | notes |
|---|---|---|---|
| plain (len3long) | 0.243 | 0.540 | still climbing at the end; curve recovered from results.json: 0.018 @500, 0.086 @1000, 0.104 @1500, 0.243 @2000, 0.320 @3000, 0.466 @4000, 0.528 @5000 |
| rev | 0.264 | 0.935 (best 0.941) | |
| revspaced | 0.843 | 1.000 (from step 4750) | learns much faster |

- Reading: reversing the digits (carry order) is the large effect (0.54 -> 0.94); one token per digit adds the rest and speeds learning. Both hypotheses (left-to-right carry order; irregular answer chunking) look supported on this 3-digit setup, with a single seed. Plain is not ruled out as unlearnable: it was still improving.
- The `test`/`lengen` numbers in these len3 runs are meaningless (those splits were not filtered to <=3 digits).
- Dev is disjoint from train by operand pair, so dev 1.000 is generalization.

### Full data and the 20k decision (Dec 13; default format, revspaced, seed 0)
- Full 200k train, 8 epochs (12,496 steps, 38.7 min): best dev 0.998, test 0.996, lengen 0.001. Test accuracy by max length L: 2 1.000, 3 0.997, 4 1.000, 5 0.999, 6 0.997, 7 0.996, 8 0.990. By mis_default 0..4+: 0.998, 0.995, 0.991, 0.987, 0.995. ~40 errors in 10k: too few to analyze, so this became the "ceiling" run (`160m_default_s0_full`).
- n20k run (20k train problems, 40 epochs, patience 10): test 0.804. By L: 2 1.000, 3 0.948, 4 0.935, 5 0.916, 6 0.839, 7 0.773, 8 0.638. By mis_default 0..4+: 0.897, 0.790, 0.652, 0.482, 0.463.
- Accuracy by length (rows) x mis_default (cols 0..4+), n20k test:

  | L | 0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | 2 | 1.00 | | | | |
  | 3 | 0.95 | 0.94 | | | |
  | 4 | 0.96 | 0.89 | 0.83 | | |
  | 5 | 0.95 | 0.89 | 0.80 | 0.91 | |
  | 6 | 0.90 | 0.83 | 0.71 | 0.62 | 0.67 |
  | 7 | 0.88 | 0.75 | 0.65 | 0.55 | 0.56 |
  | 8 | 0.80 | 0.63 | 0.49 | 0.32 | 0.39 |

  Within a fixed length, accuracy falls as misalignment rises (e.g. L=8: 0.80 -> 0.32). This is encouraging but NOT an H1 result: carry_count and longest_chain are not controlled here.
- H2(a) (default-trained model, full-data run, evaluated on other input formats with no retraining): test_acc_as_commas 0.103, test_acc_as_spaced 0.000 (lengen 0.0 for both). The model does not transfer across input formats; spaced is perfectly aligned yet scores 0, so this comparison cannot show an alignment benefit. Report as "no cross-format transfer"; H2(b) (fine-tuned per format) carries H2. (This was measured on the full-data run; check the same numbers for the n20k run in its results.json.)

### Grid results (Dec 14; 160M, 20k train problems, revspaced, 6240 steps each; 10k test problems)
| format | test accuracy, mean +- sd over 3 seeds | per seed |
|---|---|---|
| default | 0.791 +- 0.022 | 0.804, 0.765, 0.803 |
| commas | 0.997 +- 0.002 | 0.995, 0.998, 0.998 |
| spaced | 1.000 +- 0.000 | 1.000, 0.999, 1.000 |

- All 9 runs used the full 6240 steps (no early stop). Default s0 dev was still rising at the cap (0.795 @5500, 0.804 @6000, 0.810 @6240; LR is near its floor by then), so default is not converged. The gap is a sample-efficiency gap under a fixed budget (full-data default reached 0.996).
- Error rate by mis_default (mean over seeds), default / commas / spaced: mis0 0.102/0.0018/0.0003; mis1 0.245/0.0035/0.000; mis2 0.376/0.0021/0.0007; mis3 0.548/0.0089/0.0011; mis4+ 0.615/0.0105/0.0018.
- Length held fixed (error rate, default vs commas gap): L=8: gap 0.176 at mis0, 0.393 at mis1, 0.507 at mis2, 0.686 at mis3, 0.664 at mis4. L=4: 0.046, 0.131, 0.190 for mis0-2. So the gap grows with default misalignment.
- BUT default also errs on mis=0 problems (about 5-18% at L>=3) while commas is ~0. The benefit of reformatting is therefore NOT limited to default-misaligned problems. mis=0 only means operand token boundaries line up (a number can still be one opaque multi-digit token); commas and spaced also move tokenization toward single digits, and spaced is fully digit-level. Alignment is not isolated. Phrase the claim as "reformatting reduces errors, more so as default misalignment rises", not "alignment causes errors".
- Paired counts (default wrong & commas right 6240 vs reverse 48; spaced 6271 vs 7) restate the aggregate; not an independent test.
- Commas/spaced have too few errors (85 / ~10 of 30,000) for an H1-style regression on their own mis score (complete separation). Do not run it.

### H1 on default-format models (Dec 14; analysis/h1_real.py; outcome = exact-match correct, test split)
Main controls: C(len_a)+C(len_b)+has1+carry_count+longest_chain (has1 = min operand length is 1, where mis is mechanically 0). Predictor: mis_default.

| seed | test acc | coef (se) | odds ratio per unit mis | LR p | CV log loss base - full |
|---|---|---|---|---|---|
| 0 | 0.804 | -0.111 (0.026) | 0.895 | 1.7e-5 | 0.0009 |
| 1 | 0.765 | -0.263 (0.026) | 0.769 | 4.5e-25 | 0.0052 |
| 2 | 0.803 | -0.308 (0.026) | 0.735 | 2.2e-32 | 0.0070 |

- Same results with categorical carry_count/longest_chain (coefs -0.108, -0.263, -0.307) and on the min-length>=2 subset (-0.110, -0.263, -0.309).
- Pooled over seeds (cluster-robust SE by problem): coef -0.225 (se 0.019), OR 0.80. This SE treats the three models as one and ignores between-seed variance; the per-seed coefficients differ by ~3x (more than the within-seed SE). Report per-seed estimates and range; do not headline the pooled p-value.
- Held-out log-loss gain is small (0.2-1.7% of base). Statistically detectable and same sign in 3/3 seeds, but modest.
- Robustness to len_a x len_b interaction and total prompt token count: see 'H1 robustness' below.
- Descriptive length x mis table (n20k seed 0) in the section above; it is not an H1 result by itself.

### 410M (Dec 15; seed 0 only; 20k train, 6240-step budget, lr 5e-5, bs 128)
| format | 410M test (1 seed) | 160M test (mean of 3 seeds) |
|---|---|---|
| default | 0.929 | 0.791 +- 0.022 |
| commas | 1.000 | 0.997 |
| spaced | 1.000 | 1.000 |

- Run times 50.7 / 59.1 / 56.5 min (default / spaced / commas). lengen 0.000 for all (expected).
- Default-vs-spaced gap shrinks from ~0.21 (160M) to ~0.07 (410M); default error ~21% -> ~7%. Answer to the stretch question: at this fixed budget the larger model needs reformatting less.
- Caveats: single seed (no CI); lr differs from 160M and is untuned; same fixed budget so this is sample efficiency, not capacity; 410M default dev over the last evals: 0.889 @4000, 0.896, 0.920, 0.936, 0.938 @6000, 0.923 @6240 (near plateau, noisy on 1000 dev problems).

### Error profile, 160M default, 3 seeds, test (Dec 15; analysis/errors.py)
- 6277 errors: 6110 same-length (97.3%), 155 wrong length (2.5%), 12 non-numeric (0.2%). Errors are digit slips, not format breakdown.
- Wrong digits per same-length error: 1 -> 3681 (60%), 2 -> 1665 (27%), 3 -> 574 (9%), 4 -> 149, 5 -> 30, 6 -> 11.
- Digit error rate by position from the right (0 = units): pos0 0.0043, pos1 0.0318, pos2 0.0694, pos3 0.0798, pos6 0.0392, pos7 0.020, pos8 0.0 (positions 4-5 not shown in the paste). Units digit almost always right; errors peak around positions 2-3 and fall at high positions. Hypothesis (untested): at high positions often only one operand has a digit (copy + carry), which is easier.
- Digit error rate by carry into the position: no carry 0.0378 (n=121,079), carry 0.077 (n=64,571). About 2x; descriptive only (position and carry are confounded).

### H1 robustness (Dec 15; analysis/h1_robust.py; 160M default, test, per seed)
Subset: problems with max length >=3, in (len_a, len_b) cells with >=10 correct and >=10 errors (39 cells, n ~6700 per seed). Cell selection uses outcome counts, but the `main` row on this subset matches the full-data fit.

| seed | main | + len_a x len_b | + len x len + n tokens |
|---|---|---|---|
| 0 | -0.100 (0.026), p 1.1e-4 | -0.064 (0.027), p 0.018 | -0.080 (0.028), p 0.0038 |
| 1 | -0.256 (0.026), p 1e-23 | -0.215 (0.027), p 5.5e-16 | -0.246 (0.028), p 5.6e-19 |
| 2 | -0.298 (0.027), p 1.9e-30 | -0.264 (0.027), p 1e-22 | -0.295 (0.028), p 2.7e-26 |

- Coefficient shrinks 11-36% with the interaction; adding token count brings it back to within 1-20% of the original. Negative with p < 0.02 in every row. Seed 0 is the weakest. H1 survives these confounds; effect partly overlaps with length-pair structure.
- An earlier version of the script (all cells, no filter) diverged (separation); those numbers are invalid.

### Size comparison, default format, test (Dec 15; analysis/size_compare.py)
| mis_default | 160M error (3 seeds pooled) | 410M error (seed 0) | ratio |
|---|---|---|---|
| 0 | 0.1023 | 0.0286 | 3.6x |
| 1 | 0.2445 | 0.0820 | 3.0x |
| 2 | 0.3757 | 0.1349 | 2.8x |
| 3 | 0.5482 | 0.2209 | 2.5x |
| 4+ | 0.6149 | 0.2316 | 2.7x |

- By max length L (160M -> 410M): L3 0.0655 -> 0.0034; L4 0.0763 -> 0.0134; L5 0.1023 -> 0.0305; L6 0.1785 -> 0.0490; L7 0.2479 -> 0.0807; L8 0.3654 -> 0.1495. Overall 0.2092 -> 0.0712.
- Larger model reduces error 2.5-3.6x at every misalignment level, but the misalignment penalty persists: error at mis 4+ is 8.1x that at mis 0 for 410M vs 6.0x for 160M.
- H1 on 410M default seed 0 (n=10000, acc 0.929): coef -0.091 (se 0.033), OR 0.913, p 0.006. Same sign and similar size to the 160M seeds; single seed.

### Few-shot baseline (Dec 15; analysis/fewshot.py; Pythia-410M, untuned, 8 shots, plain-digit answers, first 5000 test problems)
- Accuracy by format: default 0.012, commas 0.000, spaced 0.000. By max length (default): L2 0.000, L3 0.020, L4 0.018, L5 0.014, L6 0.016, L7 0.014, L8 0.003.
- At the floor, so no H1 test is possible; the default mis=0 accuracy of 0.021 reflects short problems, not alignment. Role: shows the fine-tuned accuracies reflect learned addition.
- TODO: print a few predictions to confirm this is not a parsing artifact.

## Corrections to earlier statements (for honesty and for the writeup)
- An earlier progress update said mis_default is nonzero for ~33%; that was wrong. The 134000 zeros are over all 220000 problems (~39% nonzero).
- Early speed estimate (30-60 min per 160m run) was too pessimistic; measured is ~3.5 min/epoch of 200k.
- The sweep was first described as "undertrained, will be fixed by a higher LR". The sweep showed LR is not the main factor.
- The len3 run (675 steps) was initially treated as a pass/fail test for the pipeline; it was too short to be conclusive.
- The len3long result (dev 0.540) was missing from this file; the original logs were lost but the curve was recovered from results.json (above).
- The training-set size (20k) was chosen to produce measurable error variance, after seeing seed-0 test accuracy. It is a design choice, not a neutral default.

## Known issues / open questions
- BUG (fixed, verified): transformers' model.train()/eval() triggers an HF kernels lookup per call -> 429 rate limit after ~1000 steps. Fixed with set_mode. Fallbacks if it returns: `pip uninstall -y kernels`; `hf auth login`; HF_HUB_OFFLINE=1 (untested).
- FIXED and verified (Dec 14): analysis/h1_regression.py `C` -> `reg` rename. Fake no-effect case p=0.58, log loss equal; fake-effect case p~0, full 0.570 < base 0.579. sklearn prints a harmless FutureWarning (`C` deprecated in favor of `alpha=1/C`); analysis/h1_real.py suppresses it. h1_regression.py's own main still prints it.
- h1_real.py still contains an EXPLORATORY commas block that fails (separation); delete it (from the `print('\nEXPLORATORY...` line to the end).
- Seed-to-seed variance of the H1 coefficient is large (-0.11 to -0.31); only 3 seeds, so between-model variance is poorly estimated.
- Optional sensitivity check (not run): train one default seed much longer (e.g. epochs=80, new tag) to see whether the misalignment effect persists when errors shrink.
- Dataset rebuilt on the desktop; match with the Mac's report not explicitly confirmed (expect 134000 mis_default zeros, corr 0.595, 317 groups, 0.82).
- Check that desktop edits to train.py, run_all.py, diag.py, analysis/per_length.py are committed and pushed.
- 410M: DEFAULT_CFG not finalized (see train.py section); memory feasibility on 12 GB unresolved.
- Exact-match errors are sparse at short lengths. Planned: add a continuous outcome (teacher-forced per-problem answer log-loss) as a secondary H1 check.
- Seed only controls data order (no dropout), so seed CIs understate variance; the 20k subset is the same for all runs.
- Gyuri's CPU-side work not started: H2(b) grouped comparison, per-digit accuracy, error categorizer, few-shot baseline script (can be debugged on existing preds.parquet files).

- The first h1_robust.py run (full len_a x len_b interaction) failed numerically: coefficients ~1e13, negative LR statistics = separation in cells with (almost) no errors; those numbers are invalid and must not be reported. Script rewritten to keep only (len_a, len_b) cells with >=10 correct and >=10 errors and to flag non-converged rows. Re-run done Dec 15 (see 'H1 robustness').
- Environment: a stray older `.venv` (no torch) exists; the project env is `.venv312` (CUDA torch). Use `.venv312` (check VS Code interpreter). If requirements.txt came from pip freeze, the torch line is a CUDA build (`+cuNNN`) and needs the PyTorch index URL on another machine.

## NEXT STEPS (in order)
1. Print a few few-shot predictions (default format) to rule out a parsing artifact.
2. `python analysis\figures.py` -> figures/fig1_accuracy_by_format.png, fig2_error_by_misalignment.png, fig3_h1_coefficients.png (Fig 3 numbers are hard-coded from the script outputs); check they look right.
3. Optional (GPU, ~100 min): `python -c "import sys; sys.path.insert(0,'src'); import train; [train.run_one('410m','default',s) for s in (1,2)]"` to give the size comparison 3 seeds for default; then re-run size_compare.py with seeds (0,1,2) for 410m.
4. Writeup. Structure: setup (task, Pythia tokenization is irregular, misalignment score, 3 formats, splits); design decisions with reasons (reversed one-token-per-digit answers with the len3 evidence; 20k training size chosen after seeing seed-0 test accuracy; fixed budget); results (format effect; H1 per-seed range, not pooled p; H2(b) with the mis=0 caveat; H2(a); 160M vs 410M; error profile; few-shot floor); limitations (seed variance = data order only; 410M single seed and untuned lr unless step 3 is run; default not fully converged at the cap; Pythia-specific tokenization; spaced confounds alignment with digit-level tokens).
5. Optional: digit-level analysis of errors vs token boundaries (needs common.py's boundary code); teacher-forced log-loss outcome.
6. Housekeeping: regenerate the runs table (`python -c "import sys; sys.path.insert(0,'src'); import common; common.update_progress_md()"`), commit analysis/, src/train.py, PROGRESS.md (not runs/, data/, figures/).

## Session log
- (Dec 8, 2026) Jay (Mac): tokenization checked, dataset built, viability.py run (H1 testable), h1_regression.py debugged on fake data.
- (Dec 11, 2026) Jay (desktop): moved to desktop via GitHub, fixed CUDA torch build, rebuilt data, smoke + kill/resume verified, found/fixed HF 429 (set_mode), LR sweep done (lr 1e-4), gate failed (dev 0.13). Per-length diagnostic, len3 sanity run (inconclusive), diag.py (pipeline verified, model undertrained).
- (Dec 13, 2026) Jay (desktop): added .venv312 to .gitignore. len3long (plain) reached dev 0.540. Added `ans` modes to train.py; len3 comparison: rev 0.935, revspaced 1.000. Set revspaced as default. Full-data run test 0.996 (too few errors) -> n20k run test 0.804 chosen; renamed run folders; set DEFAULT_CFG['160m'] (20k, 40 epochs, patience 10); launched `run_all.py 160m` (default s0 done, rest in progress). H2(a) collapse measured (commas 0.103, spaced 0.000). Next: finish grid, h1_regression re-run, wire analysis to real preds.
- (Dec 14, 2026) Jay (desktop): 160m grid finished (default 0.791+-0.022, commas 0.997, spaced 1.000). reg fix verified. H1 (h1_real.py): negative mis coefficient in 3/3 seeds, magnitude varies 3x, small log-loss gain. H2(b) (h2b.py): large gap, grows with mis but also present at mis=0. Next: h1_robust.py, 410M smoke test + seed-0 runs, errors.py.
- (Dec 15, 2026) Jay (desktop): h1_robust first version failed (separation); fixed script. 410M seed-0 runs done (default 0.929, spaced 1.000, commas 1.000). errors.py run on 160m default (97% same-length digit slips; carry-receiving positions ~2x error). Next: h1_robust re-run, 410M convergence check, size_compare.py, fewshot.py, figures + writeup.
- (Dec 15, 2026, later) Jay (desktop): h1_robust (fixed) shows H1 survives len x len interaction and token count; 410M default dev near plateau; size_compare: error falls 2.5-3.6x at every mis level, penalty persists, 410M H1 coef -0.091; few-shot baseline at floor (default 0.012). All experiments done; remaining: few-shot sanity check, figures, writeup (optional: 410M default seeds 1-2).