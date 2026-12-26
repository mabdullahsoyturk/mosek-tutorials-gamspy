# MOSEK Tutorials in GAMSPy

GAMSPy versions of the optimization models in the
[MOSEK Tutorials](https://github.com/MOSEK/Tutorials) by MOSEK ApS: regression,
geometric programming, engineering design, clustering, facility location, risk
and option pricing, mostly written with MOSEK Fusion.

Adapted from commit `3546744c54495bf44da0bc863e935540992d10ed`. This is an
independent adaptation, not affiliated with MOSEK ApS.

## Usage

```sh
uv sync
uv run gamspy install solver ipopt --use-uv
uv run python models/kmeans.py   # run one model
uv run pytest -n 4               # compare every model with its reference value
```

CPLEX and CONOPT come with GAMSPy; the second command adds IPOPT. Several
have more than 2,000 variables or equations (for example `exact_cover`,
`convex_function_fit` and `unit_commitment`) and need a full or academic GAMSPy
license. The slowest models take one to two minutes.

## How the cones are translated

- Quadratic cones are quadratic constraints `sum(v^2) <= t^2`, mostly solved with
  CPLEX.
- Exponential and power cones are smooth constraints or objectives with `exp`,
  `log` and powers, solved with CONOPT or IPOPT. In `fsparc` and `cvar_portfolio`
  they are described by tangents that are added to a MIP or LP until they are
  exact.
- Semidefinite matrices are not available in GAMS. `fusion_intro_semidefinite` and
  `binary_quadratic_branch_and_bound` use the nonconvex factorization `X = V V'`,
  which is solved locally; the bounds in the branch and bound are computed from
  the multipliers and stay valid. `filter_design` replaces the matrices by linear
  constraints that are generated for the violated frequencies.
- Disjunctions are big-M constraints or SOS1 sets.

## How the translations are checked

Each model defines `solve()`, which returns its results. The test suite compares
them with `oracle/expected.json`. The kind of reference is given in the table:

- published: value printed in the HTML export of a notebook
- derived: value computed without GAMSPy in `oracle/run_reference.py` (CVXPY with
  CLARABEL, HiGHS, Gurobi, NumPy, enumeration or a closed form)

**The upstream code itself was not run**: MOSEK needs a license, which was not
available. Only the published values come from the original programs. "Derived"
means that an independent formulation in another solver gives the same result; it
does not show that MOSEK does.

Many notebooks draw random data without a seed or show only plots. Their data
were drawn once and stored in `data/`, and the reference is derived.

```sh
git clone https://github.com/MOSEK/Tutorials
uv run --group oracle python oracle/run_reference.py Tutorials   # about 20 minutes
```

`oracle/make_data.py` creates the files in `data/`. The unit commitment, F-SPARC and
BiqMac instances and the surfaces come from the upstream repository. The stock prices
of `cvar_portfolio` are not included, because their origin is not stated upstream; the
model downloads them (23 MB) from the upstream repository to `data/cache` on first use. The diabetes data and the 8 x 8 digits come from scikit-learn and
replace files that the notebooks download.

## Remarks on the upstream material

- `unit_commitment`: the parser returns the minimum up times before the minimum
  down times, the notebook unpacks them in the opposite order, and its loops end
  one period early. The published runs are repeated with these limits; a smaller
  instance uses the limits as they are meant. The published runs stop at a gap
  below 1%, so the test only checks that the cost lies between the published bound
  and the published solution.
- `rank_one_regression`: the condition that links coefficients and binary
  variables is one disjunction over whole vectors. The published objective
  2621009.1244 is the value without any predictor. Here each coefficient has its
  own condition.
- `convex_density`: the function that merges samples loses the last cluster.
- `geometric_programs`: the last example is presented as a program with an
  optimum, but its infimum 1 is not attained.
- `uncertain_inequalities`: in the second approximation one term has the wrong
  sign. The optimal value is the same for this data.
- `distributionally_robust_portfolio`: `SimSet1.py` uses the variance
  `0.02 + 0.025 i`, the data are drawn with `0.02^2 + (0.025 i)^2`.
- `convex_function_fit`: the export prints 0.212510886; three solvers give
  0.212507319 for the data drawn with the seed of the notebook. The reason for the
  difference is not known.
- `option_pricing`: the published prices differ from the computed ones by up to
  7.4e-5.
- `bls.py` and `disks.py` are not valid Python 3.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [binary_least_squares](models/binary_least_squares.py) | Binary least squares as a mixed-integer cone problem (binary-quadratic/bls.py), 30 rows and 20 columns. | `binary-quadratic/bls.py` | derived |
| [binary_quadratic](models/binary_quadratic.py) | Unconstrained binary quadratic problems solved as mixed-integer programs (binary-quadratic/example.py and qp.py). | `binary-quadratic/qp.py, example.py` | derived |
| [binary_quadratic_branch_and_bound](models/binary_quadratic_branch_and_bound.py) | Branch and bound for binary quadratic problems with semidefinite relaxations (binary-quadratic/branchbound.py). | `binary-quadratic/binquad.py, branchbound.py` | derived |
| [convex_density](models/convex_density.py) | Maximum likelihood estimator of a convex density function (mle-convex-density-function/MLEConvexDensityFunction.py). | `mle-convex-density-function/MLEConvexDensityFunction.py` | derived |
| [convex_function_fit](models/convex_function_fit.py) | Least-squares fit of a convex piecewise-linear function to 200 points (pwl-convex-approximation). | `pwl-convex-approximation/pwl-convex-approximation.py` | derived |
| [cvar_portfolio](models/cvar_portfolio.py) | Portfolios with minimal CVaR, log-exponential and higher-moment risk (stochastic-risk/stochastic-risk-measures.py). | `stochastic-risk/stochastic-risk-measures.py` | derived |
| [distributionally_robust_portfolio](models/distributionally_robust_portfolio.py) | Distributionally robust portfolio for a range of radii of the Wasserstein ball (dist-robust-portfolio, SimSet1.py). | `dist-robust-portfolio/SimSet1.py` | derived |
| [distributionally_robust_portfolio_radius](models/distributionally_robust_portfolio_radius.py) | Choice of the Wasserstein radius by holdout, k-fold and bootstrap (dist-robust-portfolio, SimSet2.py and SimSet3.py). | `dist-robust-portfolio/SimSet2.py, SimSet3.py` | derived |
| [exact_cover](models/exact_cover.py) | Exact cover of a rectangle with bricks, or a certificate (exact-planar-cover/exactcover.py, rect.py). | `exact-planar-cover/exactcover.py` | derived |
| [filter_design](models/filter_design.py) | Low-pass filter as a nonnegative trigonometric polynomial (filterdesign/filterdesign.py). | `filterdesign/filterdesign.py` | published |
| [fsparc](models/fsparc.py) | Energy-efficient assignment of radio channels to users, F-SPARC (f-sparc/fsparc.py). | `f-sparc/fsparc.py` | published |
| [fusion_intro_regression](models/fusion_intro_regression.py) | Three small conic models that introduce the Fusion API (fusion-intro/fusion.py). | `fusion-intro/fusion.py` | derived |
| [fusion_intro_semidefinite](models/fusion_intro_semidefinite.py) | Largest sum of the elements of a semidefinite matrix with a fixed diagonal (fusion-intro/fusion.py). | `fusion-intro/fusion.py` | published |
| [geometric_programs](models/geometric_programs.py) | Five small geometric programs, two of them unbounded in log-space (gp-toolbox/gptoolbox.py). | `gp-toolbox/gptoolbox.py` | derived |
| [hierarchical_assignment](models/hierarchical_assignment.py) | Assignment of workers to patients: least cost, then affinity within a budget (hierarchical-model/hierarchical.py). | `hierarchical-model/hierarchical.py` | published |
| [huber_regression](models/huber_regression.py) | Robust regression with the Huber loss compared to least squares (leastsquares/regression-leastsquares.py). | `leastsquares/regression-leastsquares.py` | derived |
| [iis_deletion_filter](models/iis_deletion_filter.py) | Deletion filter that finds an irreducible infeasible set of an LP (iis-deletion-filter/DeletionFilter.py). | `iis-deletion-filter/DeletionFilter.py` | derived |
| [kmeans](models/kmeans.py) | Optimal clustering of 21 points with squared and with plain distances (kmeans-clustering/kmeans.py). | `kmeans-clustering/kmeans.py` | published |
| [lasso](models/lasso.py) | Polynomial least squares with lasso and ridge regularization (leastsquares/regression-leastsquares.py). | `leastsquares/regression-leastsquares.py` | derived |
| [least_squares](models/least_squares.py) | Least-squares fit of a cubic polynomial (leastsquares/regression-leastsquares.py). | `leastsquares/regression-leastsquares.py` | derived |
| [linear_regression](models/linear_regression.py) | Linear regression with six penalty functions of the residuals (regression/regression.py). | `regression/regression.py` | derived |
| [max_volume_cuboid](models/max_volume_cuboid.py) | Largest axis-parallel cuboid inscribed in a regular icosahedron (max-volume-cuboid/maxVolumeCuboid.py). | `max-volume-cuboid/maxVolumeCuboid.py` | published |
| [minimum_sphere](models/minimum_sphere.py) | Smallest sphere that encloses a set of points, primal and dual (minimum-ellipsoid/minimum-ellipsoid.py). | `minimum-ellipsoid/minimum-ellipsoid.py` | derived |
| [option_pricing](models/option_pricing.py) | Reservation price of a call option with transaction costs (option-pricing/utility-option-pricing.py). | `option-pricing/utility-option-pricing.py` | derived |
| [rank_one_regression](models/rank_one_regression.py) | Sparse regression with ridge and lasso terms and at most 51 of 64 predictors (rank-one-regression). | `rank-one-regression/RankOneConvexification.py` | derived |
| [sinr_optimization](models/sinr_optimization.py) | Power control for the signal-to-interference-plus-noise ratio s_i of five transmitters (sinr-optimization). | `sinr-optimization/sinr-optimization.py` | derived |
| [small_disks_1_enclosing](models/small_disks_1_enclosing.py) | Problem 1: smallest disk that contains 1000 points (facility-location/small_disks.py). | `facility-location/small_disks.py` | derived |
| [small_disks_2_coverage](models/small_disks_2_coverage.py) | Problem 2: position of a disk of radius 0.25 that covers as many of 100 points as possible (facility-location). | `facility-location/small_disks.py` | derived |
| [small_disks_3_radii](models/small_disks_3_radii.py) | Problem 3: three disks that cover 20 points with the smallest sum of radii (facility-location/small_disks.py). | `facility-location/small_disks.py` | derived |
| [small_disks_4_area](models/small_disks_4_area.py) | Problem 4: disks of the smallest total area cover all points (facility-location/small_disks.py and disks.py). | `facility-location/small_disks.py` | derived |
| [small_disks_5_k_coverage](models/small_disks_5_k_coverage.py) | Problem 5: three disks of radius 0.1 that cover as many points as possible (facility-location, two scripts). | `facility-location/disks.py` | derived |
| [spring_equilibrium](models/spring_equilibrium.py) | Equilibrium of weights connected by springs that can be stretched (equilibrium/equilibrium.py and eq.py). | `equilibrium/equilibrium.py` | derived |
| [string_equilibrium](models/string_equilibrium.py) | Equilibrium of weights connected by strings of fixed length (equilibrium/equilibrium.py and eq.py). | `equilibrium/equilibrium.py` | derived |
| [string_forces](models/string_forces.py) | Dual of the string equilibrium: tensions that balance the weights (equilibrium/equilibrium.py and eq.py). | `equilibrium/equilibrium.py` | derived |
| [surface_cycles](models/surface_cycles.py) | Shortest cycles equivalent to given cycles on a surface (surfacecycles/surfaceCycles.py, shc2.py). | `surfacecycles/surfaceCycles.py` | derived |
| [transformer_design](models/transformer_design.py) | Transformer with minimal power loss as a geometric program (transformer-design/transformerdesign.py). | `transformer-design/transformerdesign.py` | published |
| [truss_topology](models/truss_topology.py) | Stiffest truss of a given volume under three load scenarios (truss-design/TrussTopology.py). | `truss-design/TrussTopology.py` | derived |
| [uncertain_inequalities](models/uncertain_inequalities.py) | Uncertain convex inequalities: exact form and two approximations (approx-uncertain-ineq/hard_uncertain.py). | `approx-uncertain-ineq/hard_uncertain.py` | derived |
| [unit_commitment](models/unit_commitment.py) | Unit commitment with quadratic costs, ramps and minimum up and down times (unitcommitment/ucpMarimo.py, ucp.py). | `unitcommitment/ucpMarimo.py` | derived |
| [wasserstein_barycenter](models/wasserstein_barycenter.py) | Barycenter of five images of the digit 1 in the Wasserstein distance (wasserstein, wasserstein-julia). | `wasserstein/wasserstein-bary.py` | derived |
| [wasserstein_barycenter_regularized](models/wasserstein_barycenter_regularized.py) | Wasserstein barycenter of two digits with an entropy term (wasserstein-bary-reg.py, wasserstein-julia). | `wasserstein/wasserstein-bary-reg.py` | derived |

## Not translated

- F-SPARC with 72 channels: the published run stops at its time limit with a gap
  of 32%, so there is no optimal value to compare with. Two smaller instances from
  the same folder are used; only the one with 15 channels has a reference value.
- The 32 x 32 example in `exact-planar-cover/rect.py`, which is run with a time limit.
- The Wasserstein barycenters of 28 x 28 MNIST images, which are not in the
  repository. The same models are solved for 8 x 8 images. The Pyomo, CVXPY and
  Julia versions are duplicates.
- Option prices for two stocks with nine periods and the tables for other wealth,
  risk aversion and cost levels: the same model with other parameters. The trees
  here have five periods.
- The simulations of the robust portfolio with 200 data sets per sample size. One
  data set is used for each method.
- Uncertain inequalities with more than four uncertain parameters: only the
  approximations are solved upstream, to compare run times.
- The benchmarks in `binary-quadratic/stats` and the timing comparisons and plots
  of all notebooks.
- The list of Fusion expressions in `fusion-intro`: syntax without a model.

## License

The MOSEK Tutorials by MOSEK ApS are licensed under the
[Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).
Changes were made: the models were rewritten in GAMSPy, and some data were
replaced as described above. This adaptation is distributed under the same
license, see [LICENSE](LICENSE). MOSEK is a trademark of MOSEK ApS.
