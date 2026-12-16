# PROGRESS.md — Token Alignment & Arithmetic Errors in Small LMs (COMS 4705)

Last updated: Dec 13, 2026 (Jay, Windows desktop)

## READ FIRST (instructions for any Claude picking this up)
- Code lives in `src/` (common.py, data.py, train.py, run_all.py, check_tokenization.py, diag.py) and `analysis/` (viability.py, h1_regression.py, per_length.py). Read it before changing it; extend rather than rewrite.
- A run is done iff `runs/<run_id>/results.json` exists. `train.run_one` skips done runs and resumes unfinished ones from `last.pt` (saved every `eval_every` steps). To change a config, use a NEW `tag` (otherwise the old results.json makes it skip).
- NEVER call `model.train()` / `model.eval()` directly. Use `train.set_mode(model, True/False)`. The installed transformers makes a Hugging Face "kernels" API request on every call, which causes 429 rate-limit crashes (see Known issues).
- Do not over-claim. Several earlier statements in this project were wrong and had to be corrected (see "Corrections"). Verify with data before concluding.
- After any task: tick the checklist, update Findings, add a Session log line. Do not edit between the RUNS_TABLE markers (the table is regenerated automatically; it may be stale in a copy of this file).
- User constraints: wants all code shown in the chat (not separate files). Wants explicit step-by-step instructions (exact file, location, command). Jay is near usage limits, so keep responses tight. Design changes do not need TA sign-off (TA said we're good).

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
- DEFAULT_CFG['160m'] = the grid config above. DEFAULT_CFG['410m'] was NOT finalized: it was edited to epochs=8, patience=8, ans='revspaced', max_train=None. It needs revisiting once 160M results are in (likely max_train=20000 and longer epochs, to match 160M).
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
- [~] Phase 5: 160m runs (3 formats x 3 seeds): launched Dec 13 with `python src/run_all.py 160m`; default s0 done; about half of the remaining 8 finished at time of writing
- [ ] Phase 6: 410m runs (config not finalized)
- [ ] Phase 7: few-shot prompted Pythia baseline
- [ ] Phase 8: H1 analysis on real preds (script exists, validated only on fake labels; re-run after the `reg` fix)
- [ ] Phase 9: H2 analysis (not written; H2(a) already known to collapse, see Findings)
- [ ] Phase 10: error categorization (not written)
- [ ] Phase 11: figures + writeup

## Runs (auto-generated)
<!-- RUNS_TABLE_START -->
| run | status | step | best dev | test | lengen |
|---|---|---|---|---|---|
| 160m_commas_s0 | done | 6000 | 1.000 | 0.995 | 0.000 |
| 160m_commas_s1 | done | 6000 | 0.997 | 0.998 | 0.000 |
| 160m_commas_s2 | done | 5500 | 1.000 | 0.999 | 0.000 |
| 160m_default_s0 | done | 6240 | 0.810 | 0.804 | 0.000 |
| 160m_default_s0_full | done | 12000 | 0.998 | 0.996 | 0.001 |
| 160m_default_s0_len3 | done | 675 | 0.077 | 0.004 | 0.000 |
| 160m_default_s0_len3long | done | 5400 | 0.540 | 0.034 | 0.000 |
| 160m_default_s0_len3rev | done | 5250 | 0.941 | 0.060 | 0.000 |
| 160m_default_s0_len3revsp | done | 4750 | 1.000 | 0.066 | 0.000 |
| 160m_default_s0_lr0.0001 | done | 3124 | 0.130 | 0.117 | 0.000 |
| 160m_default_s0_lr0.0003 | done | 3000 | 0.102 | 0.094 | 0.000 |
| 160m_default_s0_lr3e-05 | done | 3000 | 0.086 | 0.070 | 0.000 |
| 160m_default_s0_smoke | done | 20 | 0.000 | 0.003 | 0.000 |
| 160m_default_s0_smoke2 | done | 20 | 0.000 | 0.003 | 0.000 |
| 160m_default_s1 | done | 6000 | 0.770 | 0.765 | 0.001 |
| 160m_default_s2 | done | 6000 | 0.802 | 0.803 | 0.001 |
| 160m_spaced_s0 | done | 4500 | 1.000 | 1.000 | 0.000 |
| 160m_spaced_s1 | done | 4000 | 1.000 | 0.999 | 0.000 |
| 160m_spaced_s2 | done | 5000 | 1.000 | 1.000 | 0.000 |
| 410m_commas_s0 | done | 6000 | 1.000 | 1.000 | 0.000 |
| 410m_default_s0 | done | 6000 | 0.938 | 0.929 | 0.000 |
| 410m_default_s0_smoke | done | 50 | 0.000 | 0.000 | 0.000 |
| 410m_spaced_s0 | done | 4500 | 1.000 | 1.000 | 0.000 |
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

## Corrections to earlier statements (for honesty and for the writeup)
- An earlier progress update said mis_default is nonzero for ~33%; that was wrong. The 134000 zeros are over all 220000 problems (~39% nonzero).
- Early speed estimate (30-60 min per 160m run) was too pessimistic; measured is ~3.5 min/epoch of 200k.
- The sweep was first described as "undertrained, will be fixed by a higher LR". The sweep showed LR is not the main factor.
- The len3 run (675 steps) was initially treated as a pass/fail test for the pipeline; it was too short to be conclusive.
- The len3long result (dev 0.540) was missing from this file; the original logs were lost but the curve was recovered from results.json (above).
- The training-set size (20k) was chosen to produce measurable error variance, after seeing seed-0 test accuracy. It is a design choice, not a neutral default.

## Known issues / open questions
- BUG (fixed, verified): transformers' model.train()/eval() triggers an HF kernels lookup per call -> 429 rate limit after ~1000 steps. Fixed with set_mode. Fallbacks if it returns: `pip uninstall -y kernels`; `hf auth login`; HF_HUB_OFFLINE=1 (untested).
- BUG (fixed on Mac, not re-verified): analysis/h1_regression.py had a parameter named `C` shadowing patsy's C(); renamed to `reg`. Need to re-run the script: the second fake case should give a small p and full log loss < base. (The first fake case, no effect, gave p=0.58.)
- Dataset rebuilt on the desktop; match with the Mac's report not explicitly confirmed (expect 134000 mis_default zeros, corr 0.595, 317 groups, 0.82).
- Check that desktop edits to train.py, run_all.py, diag.py, analysis/per_length.py are committed and pushed.
- 410M: DEFAULT_CFG not finalized (see train.py section); memory feasibility on 12 GB unresolved.
- Exact-match errors are sparse at short lengths. Planned: add a continuous outcome (teacher-forced per-problem answer log-loss) as a secondary H1 check.
- Seed only controls data order (no dropout), so seed CIs understate variance; the 20k subset is the same for all runs.
- Gyuri's CPU-side work not started: H2(b) grouped comparison, per-digit accuracy, error categorizer, few-shot baseline script (can be debugged on existing preds.parquet files).

## NEXT STEPS (in order)
1. Let the 160m grid finish: `python src/run_all.py 160m` (re-run the same command after any interruption). Do not edit `src/` while it runs. When done, paste the `[done]` lines.
2. Run `python analysis\h1_regression.py` to confirm the `reg` fix (needs no GPU; fine to run during the grid).
3. Send `analysis/h1_regression.py` and `analysis/viability.py` to Claude to wire the regression to real labels from `runs/160m_default_s0/preds.parquet` (later pooled over seeds/formats), and add the teacher-forced log-loss outcome.
4. H2(b) grouped comparison: for default/commas/spaced fine-tuned models, accuracy grouped by mis_default on the same test problems (use rows of preds.parquet where eval_fmt equals the run's own format).
5. Per-digit accuracy, error categorizer, few-shot baseline.
6. Decide on 410M (set DEFAULT_CFG['410m'] to match 160m's max_train=20000 and epochs/patience; sort out memory) after 160M results.
7. Figures + writeup. Mention: reversed one-token-per-digit answers (why), 20k training size (why), single-seed len3 experiments, tokenization is Pythia-specific, seed CIs reflect order variance only.

## Session log
- (Dec 8, 2026) Jay (Mac): tokenization checked, dataset built, viability.py run (H1 testable), h1_regression.py debugged on fake data.
- (Dec 11, 2026) Jay (desktop): moved to desktop via GitHub, fixed CUDA torch build, rebuilt data, smoke + kill/resume verified, found/fixed HF 429 (set_mode), LR sweep done (lr 1e-4), gate failed (dev 0.13). Per-length diagnostic, len3 sanity run (inconclusive), diag.py (pipeline verified, model undertrained).
- (Dec 13, 2026) Jay (desktop): added .venv312 to .gitignore. len3long (plain) reached dev 0.540. Added `ans` modes to train.py; len3 comparison: rev 0.935, revspaced 1.000. Set revspaced as default. Full-data run test 0.996 (too few errors) -> n20k run test 0.804 chosen; renamed run folders; set DEFAULT_CFG['160m'] (20k, 40 epochs, patience 10); launched `run_all.py 160m` (default s0 done, rest in progress). H2(a) collapse measured (commas 0.103, spaced 0.000). Next: finish grid, h1_regression re-run, wire analysis to real preds.