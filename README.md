# Token Alignment and Addition Errors in Small Language Models

Final project for COMS 4705 (Natural Language Processing), by Gyuri Hwang and Jay Kim.

## What this project is about

Language models don't see numbers as digits. They see tokens, and the tokenizer cuts numbers into pieces of uneven size. For example, the Pythia tokenizer turns `48731` into `487` + `31`. When you add two numbers, the pieces from the two numbers can be cut at different places, so digits that a person would line up (units with units, tens with tens) end up in different tokens. We call this **token misalignment**.

We wanted to know two things:

1. **Does misalignment predict errors?** For small language models doing addition, do problems with more misalignment get answered wrong more often, even after accounting for how long the numbers are and how many carries there are?
2. **Does rewriting the input help?** If we write the numbers in a way that cuts them more cleanly (with commas, or with spaces between digits), do the models make fewer errors, especially on misaligned problems?

We also checked whether the benefit of rewriting the input gets smaller for a bigger model.

## What we did

**Data.** We generated addition problems with 1 to 8 digit numbers (half of them built to have lots of carries), plus a separate set of 9 to 10 digit problems to test longer numbers. Train, dev, and test sets never share a pair of numbers.

**Three input formats.** The same problems written three ways: the plain format (`48731 + 9205 =`), with commas (`48,731 + 9,205 =`), and with spaces between digits (`4 8 7 3 1 + 9 2 0 5 =`).

**A misalignment score.** For each problem we count the places where one number has a token boundary and the other doesn't, counting from the right end of the numbers. A score of 0 means the two numbers are cut at matching places.

**Models.** We fine-tuned Pythia-160M (3 random seeds per format) and Pythia-410M (1 seed per format) on 20,000 training problems each, one model per input format.

**Answer format.** Our first attempt, where the model writes the answer normally, barely learned. Writing the answer digits in reverse order, one token per digit, fixed this, so every experiment uses that format. It is the same for all three input formats, so it doesn't affect the comparison between them.

**Analysis.** We used a logistic regression to test whether misalignment predicts errors after controlling for number length and carries, compared error rates across formats, looked at what the errors look like, and ran an untuned few-shot baseline.

## What we found

| Input format | Pythia-160M test accuracy (3 seeds) | Pythia-410M (1 seed) |
|---|---|---|
| Plain | 0.79 | 0.93 |
| Commas | 0.997 | 1.000 |
| Spaced | 1.000 | 1.000 |

- **Misalignment does predict errors in the plain format.** The effect shows up in all three seeds and holds up under stricter controls (including the combination of the two number lengths and the total token count). It is modest in size and differs quite a bit between seeds.
- **Rewriting the input helps a lot.** Commas and spaces take accuracy from about 79% to nearly 100% for the small model. The gap is biggest for the most misaligned problems.
- **But it isn't only about alignment.** The plain-format models also make many mistakes on problems our score calls "aligned", so we can't say alignment alone explains the benefit. Commas and spaces also make tokens smaller, and our experiments can't separate the two effects.
- **A bigger model needs rewriting less.** The 410M model gets 93% in the plain format, so the gap shrinks, but harder (more misaligned) problems are still harder for it.
- **Errors are mostly small slips.** Almost all errors are answers with the right number of digits and one or two wrong digits, and digits that receive a carry are wrong about twice as often.
- **The untuned model can't do this.** Pythia-410M with eight examples in the prompt gets about 1% right, so the accuracies above come from fine-tuning.
- **None of the models handle numbers longer than those in training.**

A few caveats: we chose the 20,000-problem training size so the plain-format models would still make errors worth studying (with all 200,000 problems they reach 99.6%), so the results are about learning from limited data. The 410M results are from a single seed with an untuned learning rate. The random seeds only change the order of the training data.

## Repository layout

```
src/
  common.py             shared settings and helpers (formats, tokenization, misalignment score)
  data.py               builds the dataset (data/problems.parquet)
  train.py              fine-tunes a model and evaluates it
  run_all.py            runs the full set of training runs
  check_tokenization.py checks how the Pythia tokenizer cuts numbers
  diag.py               debugging checks for generation and checkpoint loading
analysis/
  viability.py          checks that the misalignment score isn't just length and carries
  h1_regression.py      regression helpers (also tested on fake data)
  h1_real.py            tests whether misalignment predicts errors (H1)
  h1_robust.py          stricter version of the H1 test
  h2b.py                compares the three input formats by misalignment (H2)
  size_compare.py       compares the 160M and 410M models
  errors.py             breaks down what the errors look like
  fewshot.py            untuned few-shot baseline
  per_length.py         accuracy by length and misalignment for one run
  grid_summary.py       summary table of all 160M runs
  figures.py            makes the figures in figures/
data/                   generated dataset (not tracked by git)
runs/                   training outputs and predictions (not tracked by git)
figures/                generated figures
```

## How to run it

We trained on a single Windows machine with an RTX 3060 (12 GB), using Python 3.12. Install a CUDA build of PyTorch first, then `transformers`, `pandas`, `pyarrow`, `statsmodels`, `scikit-learn`, and `matplotlib`.

1. **Make the folders and build the dataset** (from the project root):

   ```
   mkdir data runs
   python -c "import sys; sys.path.insert(0,'src'); import data; data.make_dataset()"
   ```

2. **Train the 160M models** (9 runs, about 20 minutes each; safe to stop and re-run, since finished runs are skipped and unfinished ones resume):

   ```
   python src/run_all.py 160m
   ```

3. **Train the 410M models** (about an hour each; we ran seed 0 for each format):

   ```
   python -c "import sys; sys.path.insert(0,'src'); import train; [train.run_one('410m', f, 0) for f in ('default','spaced','commas')]"
   ```

4. **Run the analysis** (from the project root):

   ```
   python analysis/grid_summary.py
   python analysis/h1_real.py
   python analysis/h1_robust.py
   python analysis/h2b.py
   python analysis/size_compare.py
   python analysis/errors.py
   python analysis/fewshot.py 410m
   python analysis/figures.py
   ```

Each training run is saved in `runs/<model>_<format>_s<seed>/`, and a run counts as finished once its `results.json` exists. The default format in the code is called `default` (the plain format above).

A note on the code: don't call `model.train()` or `model.eval()` directly. Use `train.set_mode(model, True/False)` instead. With the version of `transformers` we used, the built-in methods make a Hugging Face network request on every call, which got us rate-limited during long runs.
