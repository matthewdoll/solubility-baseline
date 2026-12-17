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
below and regenerates the six figures in `results/`. A second run reproduces
the numbers exactly: all randomness is controlled by one seed, `SEED = 0` in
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

ESOL is usually quoted as 1,128 compounds; that figure is the MoleculeNet
derivative. Twenty-seven structures occur twice in the primary file:
twenty-one as identical SMILES strings and six written two different ways,
which only canonicalising the SMILES reveals. Some are one compound under two
names, others are stereoisomers that a SMILES without stereochemistry cannot
distinguish. They are kept as they stand. The scaffold splitter places each
pair in the same fold by construction. The random split does not: it
separates twenty-one of the pairs, and the random forest's RMSE is 0.49 on
those 42 compounds against 0.66 on the rest. That is a small leak, worth less
than 0.01 on the random-split RMSE.

Solubility is reported as log10 of the solubility in mol/L, ranging from
−11.60 to +1.58.

## Method

**Features.** Twenty-nine 2D descriptors: twenty-eight from RDKit, plus
aromatic proportion, which RDKit does not provide. They were chosen before
looking at the target, following the General Solubility Equation
log S = 0.5 − 0.01(MP − 25) − log P, in which dissolution costs the lattice
energy and gains the solvation energy. The set covers four things:

- lipophilicity and size: `MolLogP`, `MolWt`, `LabuteASA`
- polarity and hydrogen bonding: `TPSA`, donor and acceptor counts,
  heteroatom count, Gasteiger partial charges
- crystal packing, standing in for the melting point, which cannot be
  computed from a graph: aromatic proportion, rotatable bonds, fraction sp3
- seventeen functional group counts, each present in at least twenty
  compounds

None of the twenty-nine is constant across the dataset. They are not
independent: three pairs are correlated beyond |r| = 0.85, and both members
of each are kept. These are `MolWt` and `LabuteASA` (0.97), `TPSA` and
acceptor count (0.90), and fraction sp3 and aromatic proportion (−0.86).
Ridge's penalty and the forest both tolerate collinear inputs, but the weight
either model puts on one member of such a pair means little on its own.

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

![RMSE on each fold and the mean, by model and split](results/model_comparison.png)

The result survives. The random forest loses 0.15 log units, a 23% increase
in RMSE, and still beats the logP baseline by 0.48 log units and the mean
baseline by 1.37. Aqueous solubility is governed by bulk properties such as
lipophilicity, polar surface area and size, which transfer across scaffolds,
and that is why the penalty is modest. A property more dependent on specific
molecular recognition would not be expected to behave this way.

The mean over folds is the wrong place to look for the cost of the scaffold
split. It shows up in the error bars: ridge's fold-to-fold standard deviation
rises from 0.011 to 0.170, a factor of fifteen, and the mean baseline's from
0.075 to 0.567. Average performance holds; reliability on any particular
scaffold does not.

### Scaffold fold composition

```
        n  scaffolds  mean_logS
fold
0     318          1      -1.91
1     259          1      -2.85
2     189         88      -4.57
3     189         89      -3.27
4     189         90      -3.55
```

Folds 0 and 1 are single scaffold groups, the acyclic compounds and the
benzene-scaffold compounds, and their mean solubilities differ by nearly one
log unit. Fold 2 lies a further 1.7 log units below fold 1, so each fold asks
a different question of the model, and the spread over folds is wide for that
reason.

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

![RMSE and bias by chemical class](results/error_by_class.png)

Heteroaromatics are the worst-predicted class at 1.04 log units. Hydrogen
bonding to ring heteroatoms depends on their environment in a way that counts
of donors and acceptors do not capture. Acyclic hydrocarbons have the lowest
RMSE but the largest bias, +0.34: the model places them too soluble, at the
non-polar extreme where these descriptors have least resolution.

![Predicted against measured log solubility](results/predicted_vs_measured.png)

Random forest out-of-fold predictions against measured values, on equal axes.
The scaffold split spreads the points further from the diagonal, most visibly
below log S = −6, where the polychlorinated biphenyls and organochlorine
pesticides sit. Both panels lie above the diagonal at the insoluble end: a
forest prediction is an average of training values, so it cannot reach the
extremes of the range. Predictions span −9.40 to 0.70 against measured values
from −11.60 to 1.58.

### Error across the solubility range

![Mean signed error by measured solubility](results/bias_by_solubility.png)

Random forest, mean signed error of the out-of-fold predictions, binned by
measured log S.

```
                 n  random  scaffold
(-12, -8]       27    0.76      1.24
(-8, -7]        31    0.04      0.38
(-7, -6]        52    0.20      0.21
(-6, -5]        76    0.30      0.31
(-5, -4]       164    0.11      0.16
(-4, -3]       206    0.04      0.07
(-3, -2]       218    0.02     -0.03
(-2, -1]       185   -0.13     -0.14
(-1, 0]        118   -0.17     -0.16
(0, 2]          67   -0.69     -1.08
```

The compression runs in both directions. Under the scaffold split the 27
least soluble compounds are predicted 1.24 log units too soluble on average
and the 67 most soluble 1.08 too insoluble. Between log S = −7 and 0, where
89% of the compounds sit, the mean error stays within 0.31. The random split
shows the same shape at both ends, +0.76 and −0.69, so part of this is what
any regression does to the ends of its range; holding out scaffolds makes it
worse.

### Descriptor importance

![Permutation importance of the leading descriptors](results/descriptor_importance.png)

Permutation importance of the random forest on the scaffold split: the rise
in a held-out fold's RMSE when one descriptor is shuffled, as the mean and
standard deviation over the five folds.

```
                   mean     sd
MolLogP           1.433  0.403
LabuteASA         0.081  0.058
MaxPartialCharge  0.074  0.055
MolWt             0.043  0.058
TPSA              0.023  0.025
MinPartialCharge  0.016  0.022
FractionCSP3      0.006  0.006
fr_Al_OH          0.004  0.005
```

Calculated logP carries the model: shuffling it costs 1.43 log units, and no
other descriptor costs more than 0.08. This is the logP term of the General
Solubility Equation, with size and partial charge as corrections. Two
cautions apply. `MolWt` and `LabuteASA` are correlated at 0.97, so shuffling
one leaves most of its information in the other, and both figures understate
size. And no functional group count matters much on its own: the largest,
`fr_Al_OH`, costs 0.004.

### Learning curve

![Random forest learning curve for both splits](results/learning_curve.png)

Random forest, mean RMSE over folds; error bars are the standard deviation
over folds. On the scaffold split, whole scaffold groups are added rather
than individual compounds, so the smallest training sets are larger than the
nominal fraction.

```
random split                    scaffold split
n_train   rmse                  n_train   rmse
   92.0  0.910                    223.2  0.998
  229.0  0.786                    277.8  0.927
  458.0  0.681                    617.0  0.848
  686.2  0.668                    741.8  0.841
  915.2  0.652                    915.2  0.805
```

Both curves flatten after about half the data. Doubling the random-split
training set from 458 to 915 compounds lowers RMSE by 0.03, which is the size
of the fold-to-fold standard deviation at the full dataset (0.033), so more
compounds of the same kind would help only slowly. The scaffold curve stays
above the random one throughout, by 0.15 at the full dataset, so the scaffold
penalty is not something the data available here closes.

## Limitations

- Hyperparameters are fixed, not tuned. Tuning would require nested
  cross-validation to avoid selection bias, which is not implemented here.
  The scores are therefore untuned defaults, not best achievable.
- Scaffold folds are uneven by construction: 318, 259, 189, 189 and 189
  compounds. The first two are a single scaffold group each, the acyclic
  compounds and the benzene-scaffold compounds, with fold mean solubilities
  ranging from −1.91 to −4.57. A mean over five such folds is a weak summary,
  and the standard deviations quoted above should be read with that in mind.
- No held-out test set. Every number is a cross-validation score. Model and
  descriptor choices were made with knowledge of the dataset, though not of
  any fold's contents.
- A random forest cannot extrapolate, and averaging over trees pulls its
  predictions further towards the centre: on the scaffold split they span
  −9.40 to 0.70 against measured values from −11.60 to 1.58. The least
  soluble compounds are therefore predicted too soluble as a matter of
  method, not of chemistry. Ridge has no such bound, which is the one respect
  in which it is the safer model here.
- Descriptors are 2D. Conformation, crystal packing and melting point enter
  only through graph-based proxies, which is the largest source of
  irreducible error in the lattice term of the General Solubility Equation.
- The measured values are collated from several sources at unstated
  temperatures and pH, and carry experimental error of their own. Reported
  reproducibility for aqueous solubility varies with method and source, so no
  single figure is quoted here. One floor is visible within the dataset: the
  twenty-seven pairs sharing a structure differ by 0.23 log units on average
  and by as much as 1.91, and no descriptor computed from the graph can tell
  them apart.
- No carboxylic acids appear in the dataset, and ionisable compounds are
  represented in neutral form, so predictions for acids and bases at
  physiological pH are outside what was tested.

## Licence

The code is released under the MIT licence; see [LICENSE](LICENSE). The ESOL
data are not redistributed here. They are downloaded from the publisher's
deposit, which is licensed CC BY-NC 4.0.
