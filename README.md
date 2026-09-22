# solubility-baseline

[![tests](https://github.com/matthewdoll/solubility-baseline/actions/workflows/tests.yml/badge.svg)](https://github.com/matthewdoll/solubility-baseline/actions/workflows/tests.yml)

Predicts aqueous solubility from molecular structure on the ESOL dataset, and
measures how much of that performance survives a scaffold split.

The question the repository answers is not "how low can the error go" but
"does the model work on ring systems it has never seen". Every score is
reported against two baselines that must be beaten: predicting the training
mean, and a straight line in calculated logP.

## Install and usage

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run python scripts/run_results.py
```

The script downloads the data on first run, verifies it, prints every table
below and regenerates the two figures in `results/`. A second run reproduces the
numbers exactly: all randomness is controlled by one seed, `SEED = 0` in
`src/solubility_baseline/models.py`.

Tests:

```
uv run pytest
```

## Data

Measured aqueous solubility for 1,144 compounds, taken from the supporting
information of the original paper rather than from a downstream benchmark
copy.

> Delaney, J. S. ESOL: Estimating Aqueous Solubility Directly from Molecular
> Structure. *J. Chem. Inf. Comput. Sci.* **2004**, *44* (3), 1000–1005.
> https://doi.org/10.1021/ci034243x

Source: https://ndownloader.figshare.com/files/14790314 (deposit DOI
10.1021/ci034243x.s001, CC BY-NC 4.0), accessed 18 September 2026. The file is
downloaded to `data/raw/`, which is not committed, and verified by SHA-256 and
row count on every load.

The dataset is usually quoted as 1,128 compounds. That figure refers to the
MoleculeNet derivative. The primary file holds 1,144. Twenty-one SMILES
strings occur twice, some as one compound under two names, others as
stereoisomers that a SMILES without stereochemistry cannot distinguish. They are kept as they stand, and the
scaffold splitter places them in the same fold by construction.

Solubility is reported as log10 of the solubility in mol/L, ranging from
−11.60 to +1.58.

## Method

**Features.** Twenty-nine RDKit 2D descriptors, chosen before looking at the
target and following the General Solubility Equation,
log S = 0.5 − 0.01(MP − 25) − log P. Dissolution costs the lattice energy and
gains the solvation energy, so the set covers lipophilicity and size
(`MolLogP`, `MolWt`, `LabuteASA`), polarity and hydrogen bonding (`TPSA`,
donor and acceptor counts, Gasteiger partial charges), proxies for crystal
packing in place of the melting point, which cannot be computed from a graph
(aromatic proportion, rotatable bonds, fraction sp3), and seventeen functional
group counts, each present in at least twenty compounds. Candidates were
pruned only for zero variance across the dataset and for pairwise correlation
above 0.85 with a descriptor already kept.

**Models.** Ridge regression on standardised descriptors (α = 1.0) and a
random forest of 500 trees. Hyperparameters are fixed at these values rather
than tuned.

**Baselines.** The training-fold mean, and ordinary least squares on
`MolLogP` alone. Both are scikit-learn estimators, so cross-validation scores
them on identical folds through identical code.

**Splits.** Five-fold cross-validation, run twice: once with folds assigned at
random, once with folds assigned by Bemis–Murcko scaffold, so that no ring
system appears in both training and test. Acyclic compounds share the empty
scaffold and are kept together as one group.

Delaney's own predictions ship with the dataset and are scored on the same
folds for reference. That figure is in-sample: his model was fitted on these
compounds, so it is not comparable to the cross-validation scores beside it.

## Results

RMSE in log units; mean over the five folds, with the standard deviation over
folds as the error bar. These are cross-validation scores, not test-set
scores: no compounds are held out from the procedure as a whole.

Random split:

```
                            rmse  rmse_sd     r2  r2_sd
mean                       2.095    0.075 -0.001  0.001
logP                       1.176    0.032  0.683  0.029
ridge                      0.810    0.011  0.850  0.009
random forest              0.652    0.033  0.902  0.014
ESOL (Delaney, in-sample)  0.906    0.023  0.812  0.013
```

Scaffold split:

```
                            rmse  rmse_sd     r2  r2_sd
mean                       2.178    0.567 -0.297  0.352
logP                       1.288    0.223  0.536  0.106
ridge                      0.923    0.170  0.756  0.086
random forest              0.805    0.059  0.812  0.056
ESOL (Delaney, in-sample)  0.922    0.118  0.760  0.052
```

The logP baseline fitted on all 1,144 compounds is
log S = −0.930 logP − 0.780, against the General Solubility Equation's slope
of −1.

### Random against scaffold

```
                           rmse_scaffold  rmse_random  delta
mean                               2.178        2.095  0.083
logP                               1.288        1.176  0.111
ridge                              0.923        0.810  0.113
random forest                      0.805        0.652  0.153
ESOL (Delaney, in-sample)          0.922        0.906  0.016
```

The result survives. The random forest loses 0.15 log units, a 23% increase
in RMSE, and still beats the logP baseline by 0.48 log units and the mean
baseline by 1.37. Aqueous solubility is governed by bulk properties —
lipophilicity, polar surface area, size — that transfer across scaffolds,
which is why the penalty is modest. A property more dependent on specific
molecular recognition would not be expected to behave this way.

The mean over folds is the wrong place to look for the cost of the scaffold
split. It shows up in the error bars: ridge's fold-to-fold standard deviation
rises from 0.011 to 0.170, a factor of fifteen, and the mean baseline's from
0.075 to 0.567. Average performance holds; reliability on any particular
scaffold does not.

### Error by chemical class

Random forest, scaffold split, one out-of-fold prediction per compound. Bias
is the mean signed error, positive where the model predicts a compound more
soluble than it is.

```
                         n  mean_logS   rmse   bias
halogenated aromatic   249     -4.445  0.873  0.097
halogenated aliphatic   93     -2.856  0.840 -0.185
heteroaromatic         134     -2.245  1.042 -0.033
carbocyclic aromatic   292     -3.489  0.724  0.017
aliphatic ring         127     -2.719  0.592 -0.066
acyclic polar          189     -1.335  0.773 -0.123
acyclic hydrocarbon     60     -3.477  0.489  0.343
```

Heteroaromatics are the worst-predicted class at 1.04 log units. Hydrogen
bonding to ring heteroatoms depends on their environment in a way that counts
of donors and acceptors do not capture. Acyclic hydrocarbons have the lowest
RMSE but the largest bias, +0.34: the model places them too soluble, at the
non-polar extreme where these descriptors have least resolution.

![Predicted against measured log solubility, random and scaffold splits](results/predicted_vs_measured.png)

Random forest out-of-fold predictions against measured values, on equal axes.
The scaffold split spreads the points further from the diagonal, most visibly
below log S = −6, where the polychlorinated biphenyls and organochlorine
pesticides sit. The band of points near predicted log S = −7.5 is the forest
saturating: a tree cannot predict outside the range of its training fold, so
the least soluble held-out scaffolds are all assigned much the same value.

### Learning curve

![Random forest learning curve for both splits](results/learning_curve.png)

Random forest, mean RMSE over folds; error bars are the standard deviation
over folds. On the scaffold split, whole scaffold
groups are added rather than individual compounds, so the smallest training
sets are larger than the nominal fraction.

```
random split                    scaffold split
n_train   rmse                  n_train   rmse
   92.0  0.910                    223.2  0.998
  229.0  0.786                    277.8  0.927
  458.0  0.681                    617.0  0.848
  686.2  0.668                    741.8  0.841
  915.2  0.652                    915.2  0.805
```

Both curves are still falling at the full dataset, so more measured
solubilities would help more than a better model would. The gap between the
curves is roughly constant, which suggests the scaffold penalty is not
something more data of the same kind would close.

## Limitations

- Hyperparameters are fixed, not tuned. Tuning would require nested
  cross-validation to avoid selection bias, which is not implemented here.
  The scores are therefore untuned defaults, not best achievable.
- Scaffold folds are uneven by construction: 318, 259, 189, 189 and 189
  compounds. Two folds consist of a single scaffold group each (all acyclic
  compounds, and all benzene-scaffold compounds), and their mean solubilities
  differ by 2.7 log units. A mean over five such folds is a weak summary, and
  the standard deviations quoted above should be read with that in mind.
- No held-out test set. Every number is a cross-validation score. Model and
  descriptor choices were made with knowledge of the dataset, though not of
  any fold's contents.
- A random forest cannot extrapolate. Predictions are bounded by the range of
  the training fold, which is visible in the parity plot as a floor near
  log S = −7.5 under the scaffold split. Ridge has no such bound, and this is
  the one respect in which it is the safer model here.
- Descriptors are 2D. Conformation, crystal packing and melting point enter
  only through graph-based proxies, which is the largest source of
  irreducible error in the lattice term of the General Solubility Equation.
- The measured values are collated from several sources at unstated
  temperatures and pH, and carry experimental error of their own. Reported
  reproducibility for aqueous solubility varies with method and source, so no
  single figure is quoted here. One floor is visible within the dataset: the
  twenty-one pairs sharing a SMILES string differ by 0.28 log units on average
  and by as much as 1.91, and no descriptor computed from the graph can tell
  them apart.
- No carboxylic acids appear in the dataset, and ionisable compounds are
  represented in neutral form, so predictions for acids and bases at
  physiological pH are outside what was tested.
