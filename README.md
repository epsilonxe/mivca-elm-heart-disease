# MIVCA-ELM heart-disease classifier

An Extreme Learning Machine (ELM) for heart-disease classification whose output weights are trained with **MIVCA**
(multi-step inertial viscosity contraction algorithm), plus a dependency-free single-page web app that runs the trained
model entirely in the browser and explains each prediction with exact Shapley values.

**Live demo:** https://epsilonxe.github.io/mivca-elm-heart-disease/  (Thai/English, switch in the header)

> **Disclaimer.** This is a research / educational demo. It is **not** a medical device and must not be used for
> diagnosis, treatment or any clinical decision. The model is trained on a small public dataset (see caveats below).

## Repository layout

| Path | Content |
|---|---|
| `ml/` | Python (uv) training code: preprocessing, ELM, MIVCA for the LASSO problem, evaluation, export; `pytest` tests |
| `web/` | Pure-JS single-page app (`index.html`, `elm.js`, generated `model.js`) and the JS/Python parity test |
| `datasets/` | `heart.csv` (Kaggle "Heart Disease Dataset", 1025 rows, 13 features + `target`) |

## Method in short

* Preprocessing: 9 features kept (`age, sex, cp, restecg, thalach, oldpeak, slope, ca, thal`); one-hot with fixed
  category lists; z-score (population std, training statistics) for `age, thalach, oldpeak` → 23 inputs.
* ELM: 250 hidden `tanh` units, random input weights/biases ~ U(−1, 1) (seed 0), output weights β from
  min ½‖Fβ − t‖² + ξ‖β‖₁ with ξ = 1e-6.
* MIVCA (`ml/src/mivca_elm/mivca.py`): N = 4 inertial terms, 1000 iterations, λ₁ = 0.02, γ = 1.7, αₙ = 1/(n+1),
  τₙ = 1/n³, μ₁ = 0.7, μ₀ = 0.9, h(x) = 0.9x, resolvent = soft-thresholding.
* Results (Python, stratified 5-fold CV): accuracy 93.07 ± 1.35 %; 80/20 hold-out (205 patients): accuracy 90.73 %,
  precision 93.88 %, recall 87.62 %, F1 90.64 %. The shipped weights are trained on the 80 % split.
* Explanations: exact interventional Shapley values over the 9 raw features against 20 class-balanced reference rows,
  computed in the browser (~70 ms).

## Usage

```bash
# train, evaluate, and regenerate ml/export/model.json and web/model.js
cd ml && uv run python -m mivca_elm.train

# tests
cd ml && uv run pytest                 # Python unit tests
cd web && node --test test/            # JS output == Python output (1e-9), incl. Shapley values

# run the app locally: open web/index.html (works from file://; index.html#demo submits an example)
```

`web/model.js` is generated (`const MODEL = …`); do not edit it by hand. Any change to the preprocessing must be
mirrored in `ml/src/mivca_elm/preprocess.py` and `web/elm.js`.

## Deployment

GitHub Pages serves the `web/` folder through `.github/workflows/pages.yml` (the parity test must pass first).
In the repository settings, *Pages → Source* must be set to **GitHub Actions**.

## Caveats

* The dataset contains many duplicate rows, so cross-validation and hold-out scores are optimistic compared with
  performance on genuinely new patients.
* Code meanings of some categorical columns (e.g. `thal`, `cp`) differ between Kaggle's documentation and the original
  UCI coding; the labels shown in the app follow the Kaggle description and may not be clinically exact.

## Licence and data

Code: MIT (see `LICENSE`). The dataset is **not** covered by this licence: it is the Kaggle
"Heart Disease Dataset" by johnsmith88 (https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset, derived from
the UCI Heart Disease databases; Kaggle lists its licence as "Unknown"). Check the original sources' terms before
reuse; if in doubt, download the file yourself and place it at `datasets/heart.csv`.
