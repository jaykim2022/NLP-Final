# PROGRESS.md — Token Alignment & Arithmetic Errors in Small LMs (COMS 4705)

## READ FIRST (instructions for any Claude picking this up)
- Project root on Drive: /content/drive/MyDrive/nlp_token_alignment
- All code is in `src/` (common.py, data.py, train.py). Do NOT rewrite it; read it, then extend it. After editing a module, `importlib.reload` it.
- Never redo finished work: a run is done iff `runs/<run_id>/results.json` exists. `train.run_all()` skips done runs and resumes unfinished ones from `last.pt`.
- Colab disconnects often. Everything is checkpointed to Drive. After any reconnect: mount Drive, add `src/` to sys.path, call `train.run_all()`.
- After finishing any task, tick the checklist below and add a line to the Session Log. The run table is auto-generated; do not edit between the markers.

## Research question
Does token misalignment between operands in integer addition predict errors in a small pretrained LM (Pythia 160M/410M) beyond digit length and carry structure, and does input reformatting that improves alignment reduce errors?
- H1: misalignment score predicts exact-match failure after controlling for len_a, len_b, carry_count, longest_chain (logistic regression; LR test + held-out log loss vs. length+carry-only baseline).
- H2: reformatting reduces errors, esp. for problems misaligned under the default format. Two comparisons: (a) default-trained model evaluated on reformatted inputs (no retraining), (b) separately fine-tuned models per format. Both grouped by DEFAULT-format misalignment, same test problems.
- Stretch: does the benefit shrink with model size (160M vs 410M)?

## Fixed design decisions
- Formats (input only): default `48731 + 9205 =`; commas `48,731 + 9,205 =`; spaced `4 8 7 3 1 + 9 2 0 5 =`. Output ALWAYS ` 57936` + EOS (leading space, plain digits).
- Loss on answer tokens only. Prompt and answer are tokenized separately and concatenated.
- Data: operands 1-8 digits (independent lengths), half of problems carry-boosted; 200k train / 5k dev / 10k test / 5k lengen (9-10 digits). Disjoint across splits by UNORDERED operand pair (stronger than ordered).
- Misalignment score: for k in 1..min(len_a,len_b)-1 (digits from the right), count k where exactly one operand has a token boundary after k digits. Computed with the Pythia tokenizer on the full prompt via offset mapping. Stored per format: mis_default, mis_commas, mis_spaced (mis_spaced should be 0).
- Models: EleutherAI/pythia-160m, pythia-410m. Seeds 0,1,2 (seed only controls data order; Pythia has no dropout). 18 runs total.
- Eval: greedy decoding, exact match; per-digit accuracy (right-aligned) computed from saved preds.parquet during analysis.
- Early stopping on dev exact-match (subset of dev_n problems, every eval_every steps). Best weights kept as best.pt (fp16 params); deleted after the run unless format == default (needed? no: cross-format eval is done at end of run; kept anyway for default runs).
- Same hyperparameters across formats within a model size (tuned on 160M default dev only).

## Drive layout
- data/problems.parquet — columns: pid, a, b, sum, split, len_a, len_b, carry_count, longest_chain, mis_default, mis_commas, mis_spaced
- runs/<model>_<fmt>_s<seed>[_<tag>]/ — last.pt (resume), best.pt, status.json, results.json (done marker), preds.parquet (pid, split, eval_fmt, pred, correct)
- analysis/ — figures and regression outputs

## Checklist
- [ ] Phase 0: Drive + deps set up
- [ ] Phase 1: tokenization verified (look at token splits for all 3 formats)
- [ ] Phase 2: dataset built; misalignment varies within (len_a, len_b, carry_count) groups (REQUIRED for H1)
- [ ] Phase 3: smoke test passes AND resume-after-kill verified
- [ ] Phase 4: LR sweep on 160m/default/seed0 (tags lr...), hyperparams chosen and recorded below
- [ ] Phase 5: 160m runs (3 formats x 3 seeds)
- [ ] Phase 6: 410m runs (3 formats x 3 seeds)
- [ ] Phase 7: few-shot prompted Pythia baseline (no fine-tuning)
- [ ] Phase 8: H1 analysis (logit regression, LR test, held-out log loss, length-and-carry-only baseline)
- [ ] Phase 9: H2 analysis (inference-time reformat + fine-tuned formats, grouped by default misalignment; 95% CIs over seeds)
- [ ] Phase 10: error categorization (token-boundary digit errors, missed carries, wrong output length), random samples per condition
- [ ] Phase 11: figures + writeup (milestone/final report)

## Runs (auto-generated)
<!-- RUNS_TABLE_START -->
(no runs yet)
<!-- RUNS_TABLE_END -->

## Chosen hyperparameters
(fill in after Phase 4)

## Findings so far
- Phase 1/2 done (CPU, Mac). Dataset built: 200k train / 5k dev / 10k test / 5k lengen.
- mis_default is nonzero for ~33% of all problems (134,000 of 200,000 train are 0; max 8). Mean mis: default 0.816, commas 0.25, spaced 0.0.
- H1 viability OK. R2 of mis_default from cell means: (len_a,len_b)=0.474; +carry_count=0.476; +longest_chain=0.477. So ~52% of misalignment variance is NOT explained by length/carry structure. 82% of (len_a,len_b,carry_count) groups (n>=30) have >1 distinct mis_default. corr(mis_default, len_a+len_b)=0.595.
- Carry variables add almost nothing to the R2, as expected (carries are independent of tokenization).
- Pythia BPE chunks irregularly (not fixed 3-digit chunks): 123456789 -> '12345','6789'. Answers also chunk irregularly (' 123456801' -> 'Ġ12','345','68','01'). The misalignment score reflects Pythia's merges, not GPT-style 3-digit chunking. State this in the writeup.
- Commas is only a PARTIAL alignment fix ('48,731' -> '48',',','7','31'). Relative to default: better for 31.9% of problems, same 61.4%, worse 6.7%. Spaced is the only fully aligned format (mis_spaced==0 everywhere).
- mis_default is mechanically 0 when min(len_a,len_b)==1 (18.8% of problems). Regression uses categorical length controls.
- Mean mis_default rises with length (about 0 for 2-digit operands, ~2.5 for 7-8 digit pairs).
- analysis/h1_regression.py: first fake-label case (no effect) gave LR p=0.58, as expected. Second case and CV log loss crashed on a bug (see below), now fixed.

## Known issues / open questions
- 410M checkpoints are ~5 GB each (weights + Adam). Watch Drive quota.
- Risk: if mis_default is nearly a function of (len_a, len_b), H1 is under-identified. Check in Phase 2 and note the outcome here.
- BUG FIXED in analysis/h1_regression.py: heldout_logloss had a parameter named `C`, which shadowed patsy's C() categorical function (TypeError: 'float' object is not callable). Fix: rename the parameter to `reg` and call LogisticRegression(C=reg, ...). Re-run the script to confirm the second fake case gives a small p and full < base log loss.
- Environment: GCP setup not done yet. Code is environment-agnostic (project root = repo folder or $NLP_PROJECT; device auto-selects cuda/mps/cpu). Smoke test (`python src/run_all.py smoke`) is pending GPU access. The train.py device patches are untested.
- Earlier note said mis_default was nonzero for "~39%"; the correct figure is ~33%.

## Session log
- (Dec 8, 2026) Jay: tokenization checked, dataset built, viability.py run (H1 testable), h1_regression.py debugged on fake data (one bug found). Next: re-run h1_regression.py after the C fix; get GPU access; smoke test; Gyuri writes H2 grouped comparison, per-digit accuracy, error categorizer on fake/smoke data.


Code is environment-agnostic. Project root is the repo folder, or $NLP_PROJECT if set. Launch with python src/run_all.py {smoke|sweep|160m|410m}."