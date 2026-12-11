# PROGRESS.md — Token Alignment & Arithmetic Errors in Small LMs (COMS 4705)

Last updated: Dec 11, 2026 (Jay, Windows desktop)

## READ FIRST (instructions for any Claude picking this up)
- Code lives in `src/` (common.py, data.py, train.py, run_all.py, check_tokenization.py, diag.py) and `analysis/` (viability.py, h1_regression.py). Read it before changing it; extend rather than rewrite.
- A run is done iff `runs/<run_id>/results.json` exists. `train.run_one` skips done runs and resumes unfinished ones from `last.pt`. To change a config, use a NEW `tag` (otherwise the old results.json makes it skip).
- NEVER call `model.train()` / `model.eval()` directly. Use `train.set_mode(model, True/False)`. The installed transformers makes a Hugging Face "kernels" API request on every call, which causes 429 rate-limit crashes (see Known issues).
- Do not over-claim. Several earlier statements in this project were wrong and had to be corrected (see "Corrections"). Verify with data before concluding.
- After any task: tick the checklist, update Findings, add a Session log line. Do not edit between the RUNS_TABLE markers.
- User constraints: wants all code shown in the chat (not separate files). Jay is near usage limits, so keep responses tight.

## Research question
Does token misalignment between operands in integer addition predict errors in a small pretrained LM (Pythia 160M/410M) beyond digit length and carry structure, and does input reformatting that improves alignment reduce errors?
- H1: misalignment score predicts exact-match failure after controlling for len_a, len_b, carry_count, longest_chain (logistic regression; LR test + held-out log loss vs. length+carry-only baseline).
- H2: reformatting reduces errors, esp. for problems misaligned under the default format. (a) default-trained model evaluated on reformatted inputs (no retraining); (b) separately fine-tuned models per format. Both grouped by DEFAULT-format misalignment, same test problems.
- Stretch: does the benefit shrink with model size (160M vs 410M)?
- Team: Jay = data, formatting, labeling, training. Gyuri = evaluation, regression, error analysis. Both write.

## Fixed design decisions
- Input formats: default `48731 + 9205 =`; commas `48,731 + 9,205 =`; spaced `4 8 7 3 1 + 9 2 0 5 =`. Output always ` 57936` + EOS (plain digits, leading space). Loss on answer tokens only.
- Data: operands 1-8 digits (independent lengths), half of problems carry-boosted; 200k train / 5k dev / 10k test / 5k lengen (9-10 digits). Disjoint by UNORDERED operand pair. Fixed seeds (pool seed 0, lengen seed 1).
- Misalignment score: for k in 1..min(len_a,len_b)-1 digits from the right, count k where exactly one operand has a token boundary after k digits (Pythia tokenizer, offset mapping). Columns: mis_default, mis_commas, mis_spaced.
- Models: EleutherAI/pythia-160m, pythia-410m (same tokenizer). Seeds 0,1,2 (seed only controls data order; Pythia has no dropout, so CIs reflect order variance only; say so in the writeup). 18 runs planned.
- Eval: greedy decoding, exact match. Default-format runs also evaluate test/lengen under the other two formats at the end (inference-time reformatting), saved in preds.parquet.
- Same hyperparameters across formats within a model size.

## Environment
- Current: Windows desktop, RTX 3060 12 GB, Python 3.12 venv (`.venv312`), CUDA build of torch, project at `C:\Users\jayhk\NLP-Final`. Earlier work (tokenization check, dataset, analysis scripts) was done on a Mac at `~/nlp_token_alignment`, then moved via GitHub.
- GCP: NOT set up (skipped; instructions were given earlier: L4 VM, g2-standard-8). Colab: not used.
- Project root = repo folder, or `$NLP_PROJECT` if set. `data/`, `runs/` are git-ignored; `data/problems.parquet` was REBUILT on the desktop (need to `mkdir data runs` first).
- Device is auto-selected (cuda/mps/cpu) by `train.get_device()`. bf16 autocast works on the 3060.
- Launch: `python src/run_all.py {smoke|sweep|160m|410m}`.
- Speed: ~3.5 min per epoch of 200k problems on the 3060 for 160M (2 epochs = 3124 steps = 7-9 min). A 15-epoch run is about 55 min.
- 410M: fp32 weights + AdamW is ~7 GB before activations; tight in 12 GB (1.1 GB used by Windows). Options: smaller batch + grad accumulation, 8-bit optimizer, or a rented GPU. Decide after 160M works.
- Hugging Face: user has an account (university email). Whether `hf auth login` was completed is unconfirmed. The set_mode patch is the real fix.

## Current state of src/train.py (all edits made on the desktop, check they are committed)
- Device patches: `get_device()`, `amp_ctx(device)`, GradScaler only on cuda without bf16, `torch.load(..., map_location='cpu')`, conditional `empty_cache`.
- `set_mode(model, training)` = `torch.nn.Module.train(model, training)`; used in `generate_answers`, once before the training loop, and after each `evaluate`.
- `max_len` config option: filters train and dev to problems with len_a, len_b <= max_len (test/lengen stay unfiltered, so their accuracy is meaningless for these runs).
- `torch_dtype=` in from_pretrained is deprecated (harmless); `dtype=` works (diag.py uses it).
- DEFAULT_CFG for 160m: lr 1e-4 (chosen, see sweep), bs 128, epochs 3, warmup 100, eval_every 500, patience 4, dev_n 1000. NOT final: epochs/patience need to change after the undertraining issue is resolved.

## Drive/disk layout
- data/problems.parquet: pid, a, b, sum, split, len_a, len_b, carry_count, longest_chain, mis_default, mis_commas, mis_spaced
- runs/<model>_<fmt>_s<seed>[_<tag>]/: last.pt (resume), best.pt, status.json, results.json (done marker), preds.parquet (pid, split, eval_fmt, pred, correct)
- Test-only runs to EXCLUDE from analysis: smoke, smoke2, len3 (and sweep runs unless used for the LR record).

## Checklist
- [x] Phase 0: environment set up (desktop)
- [x] Phase 1: tokenization verified
- [x] Phase 2: dataset built; H1 viability OK
- [x] Phase 3: smoke test + kill/resume verified; also a diagnostic (diag.py) ruled out generation/padding bugs
- [~] Phase 4: LR sweep done (lr=1e-4 chosen) BUT GATE FAILED: model is undertrained (dev ~0.13). Cannot launch the grid yet.
- [ ] Phase 4b: get the model to actually learn addition (see Next steps)
- [ ] Phase 5: 160m runs (3 formats x 3 seeds)
- [ ] Phase 6: 410m runs
- [ ] Phase 7: few-shot prompted Pythia baseline
- [ ] Phase 8: H1 analysis on real preds (script exists, validated only on fake labels; re-run after the `reg` fix)
- [ ] Phase 9: H2 analysis (not written)
- [ ] Phase 10: error categorization (not written)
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

### Training (Phases 3-4)
- Smoke tests pass; kill/resume verified (smoke2 resumed from step 80/117).
- LR sweep (160m, default fmt, seed 0, 2 epochs = 3124 steps, 1000 dev problems):

  | lr | best dev | test | time |
  |---|---|---|---|
  | 3e-5 | 0.086 | 0.070 | 9.0 min |
  | 1e-4 | 0.130 | 0.117 | 7.1 min (resumed) |
  | 3e-4 | 0.102 | 0.094 | 8.3 min |

  Differences are within noise. Chosen lr = 1e-4. All runs were still improving at the end. lengen = 0.000 everywhere (expected: unseen lengths).
- GATE FAILED: best dev 0.13, far below the ~0.5 needed before launching the 18-run grid (a format comparison on a model that hasn't learned addition mostly measures noise).
- Per-length diagnostic (lr1e-4 run, test, by max operand length; the L=1 row was cut off in the paste): L2 0.100, L3 0.178, L4 0.163, L5 0.151, L6 0.119, L7 0.090, L8 0.082. Even 2-digit sums are only ~10% correct, which is anomalous (L2 is lower than L3).
- Accuracy by mis_default (same run): 0 -> 0.188 (n=6075), 1 -> 0.013, 2 -> 0.003, >=3 -> 0.000. This is confounded with length (mis=0 is mostly short problems). It is NOT an H1 result.
- Short-problem sanity run `len3` (max_len=3, 5 epochs = only 675 steps, ~17k problems): dev 0.077 (loss 1.48). Inconclusive because it was too short.
- Diagnostic `src/diag.py` on the len3 checkpoint (200 short dev problems): checkpoint keys 0 missing / 0 unexpected; generation bs=256 = 0.090; generation bs=1 = 0.080; teacher-forced exact match = 0.105. All three agree, so left-padding/position IDs/generate are NOT broken and the checkpoint loads correctly. The model simply hasn't learned addition yet.
- Error pattern: predictions have the right magnitude and often the right leading digits but wrong lower digits/carries (117+292 -> 399 vs 409; 192+58 -> 260 vs 250; 806+6 -> 810 vs 812; 326+13 -> 340 vs 339; 0+709 -> 709 correct). Consistent with early learning of left-to-right addition.
- Hypotheses for slow learning: (1) plain left-to-right output requires predicting leading answer tokens before the carries are known (Lee et al. found reversed output far more learnable); (2) irregular answer tokenization adds a chunking burden; (3) too few steps/unique examples (200k x 2 epochs). Hypotheses 1 and 3 are untested.

## Corrections to earlier statements (for honesty and for the writeup)
- An earlier progress update said mis_default is nonzero for ~33%; that was wrong. The 134000 zeros are over all 220000 problems (~39% nonzero). The check counts ("134000 zeros", corr 0.595) refer to the full dataframe report.
- Early speed estimate (30-60 min per 160m run) was too pessimistic; measured is ~3.5 min/epoch.
- The sweep was first described as "undertrained, will be fixed by a higher LR". The sweep showed LR is not the main factor.
- The len3 run (675 steps) was initially treated as a pass/fail test for the pipeline; it was too short to be conclusive.

## Known issues / open questions
- BUG (fixed, verified): transformers' model.train()/eval() triggers an HF kernels lookup per call -> 429 rate limit after ~1000 steps. Fixed with set_mode; the sweep then completed. Fallbacks if it returns: `pip uninstall -y kernels`; `hf auth login`; HF_HUB_OFFLINE=1 (untested).
- BUG (fixed on Mac, not re-verified): analysis/h1_regression.py had a parameter named `C` shadowing patsy's C(); renamed to `reg` (signature and `LogisticRegression(C=reg, ...)`). Need to re-run the script: the second fake case should give a small p and full log loss < base. (The first fake case, no effect, gave p=0.58 as expected.)
- Dataset rebuilt on the desktop; match with the Mac's report is not explicitly confirmed (expect 134000 mis_default zeros, corr 0.595, 317 groups, 0.82).
- Check that desktop edits to train.py, run_all.py, diag.py are committed and pushed.
- Design decisions that may need mentor sign-off: reversed output digits (changes the "fixed output format" in the proposal, but is acceptable if held fixed across all three input formats); narrowing the operand range; curriculum.
- 410M memory feasibility on 12 GB unresolved.
- Gyuri's CPU-side work not started: H2 grouped comparison, per-digit accuracy, error categorizer, few-shot baseline script.

## NEXT STEPS (in order)
1. Run the long short-problem test (~13 min), using a new tag:
   `python -c "import sys; sys.path.insert(0,'src'); import train; train.run_one('160m','default',0,tag='len3long',lr=1e-4,epochs=40,max_len=3,patience=10)"`
   Consider `eval_every=250` (there are only ~135 steps/epoch, so the default 500 gives few curve points). Watch the DEV curve (test/lengen are meaningless here).
2. Decide using the dev curve:
   - Climbs well above 0.5 (toward 0.9): the pipeline and setup can learn addition. The hard part is the 1-8 digit mix. Then try, in order: (a) many more epochs on the full mix, `epochs=15, patience=8` (~55 min), (b) fresh synthetic data each epoch (more unique problems, same step count), (c) a curriculum (raise max_len 3 -> 5 -> 8, using a new tag per stage and loading the previous stage's weights), (d) reversed output, held fixed across formats (ask the mentor first).
   - Stays under ~0.3 after 40 epochs: plain-format addition is too slow in this setup. Raise reversed output with the TA immediately, and consider a higher/different LR or longer warmup only if cheap.
3. Define the launch gate for the grid with the TA (suggestion: default-format 160m dev exact-match >= ~0.5 on the full 1-8 digit mix, or at least high enough on short lengths that format differences are measurable). Only then set final `epochs`/`patience` in DEFAULT_CFG and run `python src/run_all.py 160m` (9 runs, safe to re-run).
4. Re-run `python analysis/h1_regression.py` to confirm the `reg` fix works.
5. Once a decent default-format run exists, run the H1 regression on its real preds (`load_real(run_id)`), and write H2 grouped comparison, per-digit accuracy, error categorizer, and the few-shot baseline (all can be debugged on existing preds.parquet files).
6. Decide on 410M after 160M results.


## Session log
- (Dec 8, 2026) Jay (Mac): tokenization checked, dataset built, viability.py run (H1 testable), h1_regression.py debugged on fake data.
- (Dec 11, 2026) Jay (desktop): moved to desktop via GitHub, fixed CUDA torch build, rebuilt data, smoke + kill/resume verified, found/fixed HF 429 (set_mode), LR sweep done (lr 1e-4), gate failed (dev 0.13). Per-length diagnostic, len3 sanity run (inconclusive), diag.py (pipeline verified, model undertrained). Next: len3long run and decision per NEXT STEPS.