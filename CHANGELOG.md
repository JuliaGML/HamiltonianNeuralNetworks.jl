# Release Notes

All notable changes to HamiltonianNeuralNetworks.jl.

This package is pre-1.0, so every minor release is potentially breaking in the sense of
[SemVer](https://semver.org) for `0.x` versions.


## [Unreleased]

### Internal

* **ExplicitImports runs in its own quality test file.** The ExplicitImports checks move out of
  `test/quality/aqua.jl` into `test/quality/explicit_imports.jl`, running every check through a
  single `test_explicit_imports` call with the non-public dependency ignore lists passed directly
  to it.


## [0.3.0] — 2026-12-20

### Breaking Changes

* **Julia 1.13 is required.** `[compat]` takes `julia = "1.13"`, from `"1.12"`. Julia 1.12
  compiles the generated Float32 gradient of `SymbolicPullback(arch, ParametricLoss())` for a
  `ForcedGeneralizedHamiltonianArchitecture` wrongly on x86-64 CPUs with AVX-512: some entries are
  off by percents or more, with no error. The same code is right on Julia 1.12 for AVX2 targets, at
  `-O1` and with `--check-bounds=yes`, and on Julia 1.13 on every target that CI runs, so the fault
  is in the compiler, not in this package or in the code that Symbolics generates. The test
  environment takes Zygote 0.7.7 (`[compat]` `"0.7.7"`, from `"0.7.5"`): 0.7.5 and 0.7.6 import
  `typesof` from `InteractiveUtils`, which Julia 1.13 no longer provides, and fail to precompile.

* **AbstractNeuralNetworks 0.11.1 and SymbolicNeuralNetworks 0.11 are required.** `[compat]`
  takes `AbstractNeuralNetworks = "0.11.1"` and `SymbolicNeuralNetworks = "0.11"`, from `"0.10"`
  for both, and accepts no 0.10 release of either; the two bounds move together, because
  SymbolicNeuralNetworks 0.11 requires AbstractNeuralNetworks 0.11. In 0.11 the methods
  `input_dimension(::Chain)` and `output_dimension(::Chain)` belong to AbstractNeuralNetworks and
  no longer to SymbolicNeuralNetworks; this package already imports both functions from
  AbstractNeuralNetworks, and they return the same values, so no source line changes. The floor
  0.11.1 is the release that exports `TanhActivation`, so the Aqua test no longer lists it among the
  non-public names this package reaches. An environment that holds a 0.10 release of either package
  cannot install this version. `GeometricMachineLearning` rises from `"0.10"` to `"0.10.2"`, in the
  package and in the scripts environment: 0.10.2 is the first release that admits
  AbstractNeuralNetworks 0.11, so 0.10.0 and 0.10.1 cannot be installed beside this version.

### Documentation

* **A page and a tutorial on generalized forced Hamiltonian neural networks.** The page
  *Forced Hamiltonian Neural Network* shows that `ForcedGeneralizedHamiltonianArchitecture` with
  `forcing_type = :QP` is a composition of Lagrange-d'Alembert-Euler maps, the GFHNN of Brantner
  and Tyranowski, arXiv:2608.19688, and states the universal approximation theorems of that paper
  for it and for its parametric form, with the time-dependent and stochastic systems that the
  parametric form covers. The tutorial trains the architecture and its unforced counterpart on the
  linearly damped harmonic oscillator. The home page, the README, the generalized network page and
  the docstring of `ForcedGeneralizedHamiltonianArchitecture` cite the paper, and the bibliography
  adds it with the approximation results of Hornik (1991), Turaev (2003) and Jin et al. (2020) that
  its proof uses.
  `scripts/verification/forced_ghnn_lagrange_dalembert_euler.jl` checks the forward pass against
  the composition of the maps, with the gradients of the energy networks taken by finite
  differences.


## [0.2.0] — 2026-11-24

### Breaking Changes

* **AbstractNeuralNetworks 0.10, SymbolicNeuralNetworks 0.10 and GeometricMachineLearning 0.10
  are required.** `[compat]` takes `AbstractNeuralNetworks = "0.10"`,
  `SymbolicNeuralNetworks = "0.10"` and `GeometricMachineLearning = "0.10"`, and accepts no 0.9
  release of any of them; the scripts environment takes GeometricMachineLearning 0.10 too. These
  releases move to KernelAbstractions 0.10, so an environment that holds KernelAbstractions 0.9, or
  a 0.9 release of one of the three packages, cannot install this version. The `Symbolics` floor
  rises from `"7"` to `"7.0.2"`, the floor that SymbolicNeuralNetworks 0.10 sets, so no environment
  that installs this version changes. A compat-only change:
  no source, test, docs or script line changes. The package never names `GPU`, which
  AbstractNeuralNetworks 0.10 and GeometricMachineLearning 0.10 no longer export, nor
  `CPU(; static = true)` or the renamed `WeightTiedSymplecticAutoencoder`, and it builds its
  networks on `CPU()`, which still defaults to `Float64`.

### Documentation

* **The loss for phase space data has the signs of `SymplecticEulerLoss`.** The formula on the
  architecture page has a minus before the finite difference of `q`, as the convention
  `X_H = (∂H/∂p, -∂H/∂q)` gives, and the warning that recorded the wrong plus is gone. Both squared
  norms lie under the two sums. The page states that the loss is relative to the norm of the
  finite difference, and names the two finite differences in the sentence that ended in a colon.
  `scripts/verification/symplectic_euler_loss_formula.jl` checks the signs against the loss.
* **The letters of `SymplecticEulerLoss` are named by their source (K23).** Its variants and the
  architecture page already follow Leimkuhler and Reich, *Simulating Hamiltonian Dynamics* (2004),
  Eqs. (4.6)-(4.9), so nothing changes for a caller. GeometricIntegrators and
  GeometricIntegratorsBase carry the swapped letters; JuliaGNI/GeometricIntegrators.jl#279 and
  JuliaGNI/GeometricIntegratorsBase.jl#63 swap them. The page cites the book in place of a link into
  GeometricIntegrators.
  `scripts/verification/symplectic_euler_loss_letters.jl` measures each variant on a non-separable
  Hamiltonian.


## [0.1.0] — 2026-11-03

### New Features

* **The package, moved out of GeometricMachineLearning.** The Hamiltonian neural network of
  GeometricMachineLearning.jl moves here with its history, from GML commit `e759f206` on its
  `main` branch: `HamiltonianArchitecture`, `StandardHamiltonianArchitecture`,
  `GeneralizedHamiltonianArchitecture`, the losses `HNNLoss` and `SymplecticEulerLoss`, and the
  `SymbolicPullback(::HamiltonianArchitecture)` method, with `SymbolicPullback` re-exported from
  SymbolicNeuralNetworks. `git log --follow` of each moved file reaches its GML history.
* **Training goes through GeometricMachineLearning by name.** The tests, the manual and the
  scripts load `DataLoader`, `Batch`, `train!` and the optimisers with
  `using GeometricMachineLearning: …`, never with a bare `using`, because GML exports the same
  names for its own copy of the architecture until it removes it. The package, its test, docs and
  scripts environments take the registered GML 0.9.
* **Tests in both precisions.** The tests of the architecture and of `SymplecticEulerLoss` run in
  `Float32` and `Float64` and assert the element type of the loss, the gradient and the training
  history. The tests of the mixed GML files keep their Hamiltonian lines: the
  `SymplecticEulerLoss` lines of `test/loss/training_method_losses.jl`, the Hamiltonian entries
  of `test/loss/losses.jl`, the `SymbolicPullback` training test and the Hamiltonian line of the
  default-loss test of GML's `test/data_loader/train.jl`, which moves to
  `test/integration/train_with_symbolic_pullback.jl`, and the Hamiltonian entry of
  `test/integration/train_manual_architectures.jl`.
* **The manual and the scripts.** The architecture page and the tutorial move with their
  bibliography entries, and link into GML's manual through DocumenterInterLinks. The pendulum
  reproduction scripts and the `SymplecticEulerLoss` verification script move with their
  utilities; `smoke_size` reads `HNN_SMOKE`, and `scripts/runscripts.jl` runs them.

* **The generalized and forced Hamiltonian networks, with the parameters of the system.**
  `GeneralizedHamiltonianArchitecture` is a chain of `n_integrators` pairs of symplectic-Euler steps,
  each pair differentiating a learned kinetic and a learned potential energy, and its forward pass
  takes the parameters of the *system* beside the state — `nn(x, μ)`, or `apply_parametric` — so one
  network covers a range of problems rather than one instance.
  `ForcedGeneralizedHamiltonianArchitecture` puts a `ForcingLayer` between the two steps of each
  integrator and is exported beside the other two architectures.
  `SymbolicEnergy` with its kinetic and potential constructors, `SymplecticEuler` with its `A` and
  `B` steps and `build_gradient` stay internal. Ported from GeometricMachineLearning.jl#207.
* **`SymbolicPullback(arch, ParametricLoss())`.** The gradient of the parametric loss for a
  generalized or forced network, in both precisions. Its value and gradient are those of
  `ParametricLoss` on the batch, which a `ParametricDataLoader` draws as a `2d × 1 × k` tensor or as
  a `(q, p)` pair of `d × 1 × k` ones; the loss weighs the two halves of a pair by their own norms,
  and the pullback does the same. A batch of any other form is refused with an `ArgumentError`: a
  matrix, or a 3-dimensional array whose middle size is not 1, in either array or either half of a
  pair. The message names the two forms and gives the size of each array it got, the size of `q` and
  of `p` for a pair. For a forced network the gradient is generated in closed form: the per-sample
  gradients of the surrogate `½‖rᵢ‖²`, summed over the batch and scaled by the residual and target
  norms that loss gives that batch form. For a generalized network it is composed layer by layer, as
  the bullet below describes. For a forced network, a chain of more than one integrator is refused
  with an `ArgumentError`, because each step of the chain inlines the generated gradient of its
  energy network and one expression for the whole chain grows with every integrator; `train!` takes
  the `ZygotePullback` of the same loss.
  `SymbolicPullback(arch::HamiltonianArchitecture)` is the pullback of `HNNLoss` and refuses a
  generalized architecture, which is a map rather than a scalar Hamiltonian.
* **The forced generalized Hamiltonian network's reproduction script.** It trains the three forcing
  types of the sinusoidally forced harmonic oscillator — where the time is the parameter of the
  system — and integrates a trajectory with the learned network; `HNN_SMOKE` runs it at a size that
  exercises the same code path in seconds.

* **The layerwise `SymbolicPullback` of a generalized Hamiltonian network carries the parameters of
  the system across the seam between layers.** For a `GeneralizedHamiltonianArchitecture`,
  `SymbolicPullback(arch, ParametricLoss())` is composed layer by layer by the layerwise sweep of
  `SymbolicNeuralNetworks`, for any number of integrators; one, two and three were checked. Each
  `SymplecticEuler` step declares what it carries at the seam between two layers, through the seam
  interface of `SymbolicNeuralNetworks` (`carried_variables`, `seam_value`, `state_expressions` and
  `seam_arguments`): the parameters of the system travel beside the state, flat, one column per
  sample, and the layer puts them back into the shape it was built with. At a call, the sweep is
  seeded with the cotangent of `ParametricLoss` at the network output, each half's residual scaled
  by the norms the loss divides by, so the gradient of a batch with a distinct `μ` per sample comes
  out of one backward pass. Its value and gradient agree with `ZygotePullback(ParametricLoss())` on
  both batch forms to below `1e-14` absolute in `Float64` for two integrators; the largest
  difference measured is `6.7e-16`. The gradient keeps the element type of the parameters.
  `train!` takes it as its `loss`: under one seed, `train!` with this pullback on a
  `ParametricDataLoader` gives the same history and parameters as `train!` with
  `ZygotePullback(ParametricLoss())`, to rounding. A `SymplecticEuler` step takes a vector of `μ`,
  one under each column of a `2d × k` matrix of samples, beside a single `μ`.
  `ForcedGeneralizedHamiltonianArchitecture` keeps the pullback built from one expression for
  the whole chain and its refusal of `n_integrators > 1`: `ForcingLayer` of GeometricMachineLearning
  declares no seam, so the sweep cannot compose that chain. `ZygotePullback(ParametricLoss())`, the
  default of `train!`, trains it. No method of a function the package does not own is defined on a
  type it does not own, and the Aqua check runs without an exemption. It relates to
  JuliaGNI/GeometricMachineLearning.jl#245 and JuliaGNI/GeometricMachineLearning.jl#251.

### Dependencies

* **GeometricMachineLearning is a dependency.** The forced architecture is built from GML's
  `ForcingLayer`, and the parametric network trains through GML's `ParametricLoss` and its `train!`
  on a `ParametricDataLoader`, which ReducedComplexityModeling defines, so the package depends on
  GML rather than asking a caller to supply it.
  It loads Zygote with it. `[compat]` requires GML 0.9, which is the release that has the parametric
  API: the registered 0.8.0 has none of the names the package imports (K17). No `[sources]` entry
  remains, so the advisory Downgrade job no longer meets a URL source (K19).
* **GeometricBase supplies the parameters of the system.** `NullParameters` and
  `OptionalParameters` are what an architecture's `parameters` field and every parametric call take;
  GeometricBase owns both names, and reaching them from the package that defines them keeps
  ExplicitImports' owner check green.

* **Julia 1.12 is required.** `[compat]` declares `julia = "1.12"`, so a caller on Julia 1.11
  cannot install this version. The package is carved out of GeometricMachineLearning at that
  floor: the commit that creates it declares the 1.12 bound from the start, so 1.12 is where the
  package begins rather than a floor raised later.
* **The test floors are Zygote 0.7.5 and Aqua 0.8.14.** CI resolves `Project.toml` and
  `test/Project.toml` together at their lower bounds on Julia 1.12. Zygote 0.7.0–0.7.4 require
  ForwardDiff 0.10, and GeometricMachineLearning 0.9 requires ForwardDiff 1. Aqua before 0.8.14
  fails on the method tables of Julia 1.12.

### Documentation

* **The manual builds against the registered GeometricMachineLearning 0.9.** The tutorial writes
  the canonical Poisson tensor of ℝ² as the dense matrix `[0.0 1.0; -1.0 0.0]`, and its exact flow
  is `exp(Δt * 𝕁)`. The InterLinks entries target the `stable/` manuals of GeometricMachineLearning
  and of ReducedComplexityModeling, which owns `ParametricDataLoader`.
* **The README example runs as pasted.** It builds its data as the harmonic oscillator's vector
  field at 100 random states. The README says to add GeometricMachineLearning beside the package,
  because the example imports from it.
* **The tutorial explains each step and plots the learned Hamiltonian.** For both kinds of data it
  overlays the contours of the learned Hamiltonian on the filled contours of the true one, and
  prints the largest difference on the grid. It explains why the data fix the learned Hamiltonian
  only up to a constant, and why the network trained on phase space data learns a Hamiltonian that
  differs from the true one at order `Δt`.
