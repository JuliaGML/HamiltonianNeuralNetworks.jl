# [Forced Hamiltonian Neural Network](@id gfhnn_architecture)

[`ForcedGeneralizedHamiltonianArchitecture`](@ref) implements the *Generalized Forced Hamiltonian
Neural Networks* (GFHNNs) of [brantner2026learning](@cite), and, when it is built with
`parameters`, their parametric extension. From the abstract of [brantner2026learning](@cite):

> We develop a geometric framework for learning deterministic and stochastic forced Hamiltonian
> systems with neural networks. Motivated by the Lagrange-d'Alembert principle and the theory of
> variational integrators, we introduce the notion of a Lagrange-d'Alembert map and establish a
> ``C^r`` convergence theorem for first-order one-step methods. Building on these results, we
> propose Generalized Forced Hamiltonian Neural Networks (GFHNNs), a class of structure-preserving
> neural networks obtained by concatenating Lagrange-d'Alembert-Euler maps, and prove a universal
> approximation theorem for this architecture. We further extend the framework to
> parameter-dependent systems, leading to Parametric Generalized Forced Hamiltonian Neural Networks
> (PGFHNNs). By interpreting the multiple Stratonovich integrals appearing in the
> Stratonovich-Taylor expansion as parameters, the same framework can be applied to stochastic
> forced Hamiltonian systems whenever information about the underlying Wiener process is available.
> […]

## Forced Hamiltonian Systems

The following is taken from [brantner2026learning; Section 2.1](@cite). The configuration space
``Q \simeq \mathbb{R}^n`` of the systems under consideration is a vector space. The evolution of a
time-dependent (non-autonomous) forced Hamiltonian system takes place on the cotangent bundle
``T^*Q \simeq \mathbb{R}^n \times \mathbb{R}^n`` and is governed by the differential equations

```math
\dot q = \frac{\partial H}{\partial p}(q,p,t), \qquad\qquad \dot p = -\frac{\partial H}{\partial q}(q,p,t)+f(q,p,t),
```

where ``H: T^*Q \times \mathbb{R} \longrightarrow \mathbb{R}`` is the Hamiltonian function and
``f_H: T^*Q \times \mathbb{R} \longrightarrow T^*Q`` is a fiber-preserving mapping representing
external non-conservative forcing, given in coordinates by ``f_H(q,p,t) = (q, f(q,p,t))``. The
corresponding flow ``F_{t,t_0}: T^*Q \longrightarrow T^*Q`` depends on both the final time ``t`` and
the initial time ``t_0``. The flows of forced Hamiltonian systems are called
*Lagrange-d'Alembert flows*.

!!! info "Standing assumptions on the forced Hamiltonian system"
    [brantner2026learning; Assumption 2.1](@cite) Let ``T>0`` and let ``r\ge 0`` be an integer.
    A forced Hamiltonian system with the Hamiltonian
    ``H: T^*Q \times [0,T] \longrightarrow \mathbb{R}`` and the forcing term
    ``f: T^*Q \times [0,T] \longrightarrow \mathbb{R}^n`` satisfies the standing assumptions if the
    following conditions hold:
    1. ``H \in C^{r+2}(T^*Q\times [0,T])`` and ``f \in C^{r+1}(T^*Q\times [0,T], \mathbb{R}^n)``;
    2. ``H`` is hyperregular, that is, for all ``t \in [0,T]``, the fiber derivative
       ``\mathbb{F}H(\cdot,\cdot,t): T^*Q \ni (q,p) \longmapsto \big(q,\frac{\partial H}{\partial p}(q,p,t) \big) \in TQ``
       is a diffeomorphism;
    3. For every ``(q_0,p_0)\in T^*Q`` and every ``t_0\in[0,T]``, the solution of the forced
       Hamiltonian system with the initial condition ``(q(t_0),p(t_0))=(q_0,p_0)`` exists on the
       entire interval ``[0,T]``. Equivalently, the associated flow map
       ``F_{t,t_0}:T^*Q\longrightarrow T^*Q`` is well defined for all ``t,t_0\in[0,T]``.

Unlike for canonical Hamiltonian systems, the flow ``F_{t,t_0}`` is in general not symplectic
[brantner2026learning; Section 2.2](@cite), so a
[generalized Hamiltonian network](@ref ghnn_architecture), whose map is symplectic, cannot represent
it. Forced Hamiltonian systems have an underlying variational principle instead, the
*Lagrange-d'Alembert principle*, and the time-``T`` maps of their flows are the following.

!!! info "Lagrange-d'Alembert map"
    [brantner2026learning; Definition 2.2](@cite) Let ``r\ge 0`` be an integer. A diffeomorphism
    ``\varphi:T^*Q \longrightarrow T^*Q`` is called a Lagrange-d'Alembert map of class ``C^{r+1}``
    if there exists a time-dependent forced Hamiltonian system satisfying the standing assumptions
    for some ``T>0``, with the associated Lagrange-d'Alembert flow ``F_{t,t_0}``, such that
    ``\varphi = F_{T,0}``. The set of all Lagrange-d'Alembert maps of class ``C^{r+1}`` on
    ``T^*Q`` is denoted by ``LdA^{r+1}(T^*Q)``.

## Lagrange-d'Alembert-Euler Maps

For separable and time-independent Hamiltonians ``H(q,p)=T(p)+U(q)``, a symplectic Euler step
with the forcing evaluated at ``(q_{k+1}, p_k)`` is explicit. With ``\Delta t=1`` it gives the
mappings [brantner2026learning; Eq. (3.2)](@cite)

```math
\begin{aligned}
q_{k+1} &= q_k + \frac{\partial T}{\partial p}(p_k), \\
p_{k+1} &= p_k-\frac{\partial U}{\partial q}(q_{k+1})+ f(q_{k+1},p_k),
\end{aligned}
```

called *Lagrange-d'Alembert-Euler maps* and denoted by the shorthand ``LDE_{T,U,f}(q_k,p_k)``.
Further,

```math
LDE^r(T^*Q) = \Big\{ LDE_{T,U,f} \,\Big |\, T, U\in C^{r+1}(\mathbb{R}^n), f \in C^r(\mathbb{R}^{2n},\mathbb{R}^n) \Big\}
```

is the set of all such mappings of class ``C^r``.

A GFHNN is a concatenation of Lagrange-d'Alembert-Euler maps. Each map includes a separable
Hamiltonian and a forcing term, where the kinetic and potential energies, as well as the forcing
term, are parametrized by multilayer perceptrons [brantner2026learning; Eq. (3.5)](@cite):

```math
GFHNN(q,p;\theta) = LDE_{\tilde T_m(\cdot;\vartheta_m), \tilde U_m(\cdot;\psi_m), \tilde f_m(\cdot,\cdot;\chi_m)}\circ \ldots \circ LDE_{\tilde T_1(\cdot;\vartheta_1), \tilde U_1(\cdot;\psi_1), \tilde f_1(\cdot,\cdot;\chi_1)} (q,p),
```

where ``\theta=(\vartheta_1,\psi_1,\chi_1,\vartheta_2,\psi_2,\chi_2,\ldots)`` collects all the
trainable parameters ``\vartheta_i``, ``\psi_i``, ``\chi_i`` of the neural networks ``\tilde T_i``,
``\tilde U_i``, ``\tilde f_i``, respectively, for ``i=1,\ldots,m``.

## The Implementation

[`ForcedGeneralizedHamiltonianArchitecture`](@ref) with `forcing_type = :QP` and
`n_integrators = m` is this concatenation. Each integrator is a
[`SymplecticEulerA`](@ref HamiltonianNeuralNetworks.SymplecticEulerA) step, which changes ``q`` by
the gradient of ``\tilde T_i``, a [`ForcingLayer`](@extref GeometricMachineLearning.ForcingLayer),
which adds ``\tilde f_i`` to ``p``, and a
[`SymplecticEulerB`](@ref HamiltonianNeuralNetworks.SymplecticEulerB) step, which subtracts the
gradient of ``\tilde U_i`` from ``p``. The forcing layer comes after the step that changes ``q``
and before the step that changes ``p``, so it reads ``(q_{k+1}, p_k)``, as the map above requires.
Every integrator has energy and forcing networks of its own.
`scripts/verification/forced_ghnn_lagrange_dalembert_euler.jl` checks the forward pass of the
network against the concatenation. The forcing types `:Q` and `:P` restrict ``\tilde f_i`` to a
function of ``q_{k+1}`` or of ``p_k`` alone.

## Universal Approximation

The networks of the theorem are taken from the following classes
[brantner2026learning; Section 3.3](@cite). ``\mathcal{N}^r_\sigma(\mathbb{R}^n,\mathbb{R}^m)`` is the
set of all multilayer perceptrons of class ``C^r``,

```math
\mathcal{N}^r_\sigma(\mathbb{R}^n,\mathbb{R}^m):=\Big\{ \tilde f : \mathbb{R}^n \longrightarrow \mathbb{R}^m \;\Big|\; \tilde f \text{ is a multilayer perceptron with activation } \sigma \in \mathcal{A}^r \Big\},
```

where ``\mathcal{A}^r`` denotes the set of all activation functions
``\sigma : \mathbb{R} \longrightarrow \mathbb{R}`` of class ``C^r``, which are bounded and
non-constant. Multilayer perceptrons are universal approximators of ``C^r`` functions
[hornik1991approximation](@cite). In fact, the subset of
``\mathcal{N}^r_\sigma(\mathbb{R}^n,\mathbb{R}^m)`` consisting of neural networks with a single
hidden layer is already uniformly ``r``-dense on compacta in ``C^r(\mathbb{R}^n,\mathbb{R}^m)``. The
maps of the theorem are in the set

```math
LDE^r_{\mathcal{N}_\sigma}(T^*Q)= \Big\{ LDE_{\tilde T, \tilde U, \tilde f} \; \Big| \; \tilde T, \tilde U \in \mathcal{N}^{r+1}_\sigma(\mathbb{R}^n,\mathbb{R}) \text{ and } \tilde f \in \mathcal{N}^{r}_\sigma(\mathbb{R}^{2n},\mathbb{R}^n) \Big\},
```

where the same activation function ``\sigma \in \mathcal{A}^{r+1}`` is used for all three neural
networks ``\tilde T``, ``\tilde U``, and ``\tilde f``.

!!! info "Universal approximation theorem for GFHNNs"
    [brantner2026learning; Theorem 3.4](@cite) Let ``r\ge 0`` be an integer and let
    ``\varphi \in LdA^{r+1}(T^*Q)``. Then, for every compact set ``K \subset T^*Q`` and every
    ``\epsilon > 0``, there exists a finite sequence of maps
    ``LDE_{\tilde T_i, \tilde U_i, \tilde f_i} \in LDE^{r+1}_{\mathcal{N}_\sigma}(T^*Q)``,
    ``i = 1,\ldots,m``, such that
    ```math
    \left\| \varphi - LDE_{\tilde T_m, \tilde U_m, \tilde f_m}\circ \ldots \circ LDE_{\tilde T_1, \tilde U_1, \tilde f_1} \right\|_{C^r(K)} < \epsilon.
    ```

The theorem follows from Propositions 3.2 and 3.3 of [brantner2026learning](@cite). By
Proposition 3.2, compositions of Lagrange-d'Alembert-Euler maps approximate ``\varphi``: the
Lie-Trotter splitting of the forced system into its Hamiltonian part and its force is a first-order
one-step method, and it converges to ``\varphi`` in the ``C^r`` norm on compact sets
[brantner2026learning; Theorem 2.3](@cite). The step of the force alone is the map
``LDE_{0,0,\Delta t f(\cdot,\cdot,t_k)}``, and the symplectic Euler step of the Hamiltonian part is
approximated by Hénon-like maps [turaev2003polynomial; Theorem 2](@cite), each of which is a
composition of Lagrange-d'Alembert-Euler maps [jin2020sympnets](@cite). By Proposition 3.3,
multilayer perceptrons approximate ``T``, ``U`` and ``f`` with their derivatives on compact sets
[hornik1991approximation; Theorem 3](@cite).

`tanh`, the default activation, is in ``\mathcal{A}^r`` for every ``r``. With `nhidden = 0` and
`n_forcing_layers = 0`, every energy network and every forcing network of a
[`ForcedGeneralizedHamiltonianArchitecture`](@ref) has a single hidden layer of `width` neurons. The
theorem then says that the architecture with `forcing_type = :QP` approximates every
Lagrange-d'Alembert map of class ``C^{r+1}`` to any accuracy on a compact set, for `width` and
`n_integrators` large enough. It says nothing about how large they must be, or about whether
training finds the weights.

## Parametric Systems

For a parameter ``\mu`` in an open set ``I``, the augmented Lagrange-d'Alembert-Euler map
[brantner2026learning; Eq. (4.1)](@cite)

```math
LDE^\mathrm{aug}_{T,U,f}(q,p,\mu) = \Big(LDE_{T(\cdot,\mu),U(\cdot,\mu),f(\cdot,\cdot,\mu)}(q,p),\mu\Big)
```

applies the Lagrange-d'Alembert-Euler map corresponding to the parameter value ``\mu`` to the
``(q,p)`` variables and leaves the parameter ``\mu`` unchanged. A PGFHNN is a concatenation of
augmented Lagrange-d'Alembert-Euler maps in which the kinetic and potential energies, together with
the forcing term, are represented by multilayer perceptrons that also read the parameter ``\mu``:
``\tilde T`` reads ``p`` and ``\mu``, ``\tilde U`` reads ``q`` and ``\mu``, and ``\tilde f`` reads
``q``, ``p`` and ``\mu`` [brantner2026learning; Section 4.2](@cite). This is
[`ForcedGeneralizedHamiltonianArchitecture`](@ref) built with `parameters`, and called as
`nn(x, μ)`; see [Parameter dependence](@ref "Parameter dependence"). The network returns the state
alone, which is the projection ``\pi`` below.

With ``LdA^{r+1}(T^*Q,I)`` the parametric Lagrange-d'Alembert maps
[brantner2026learning; Definition 2.5](@cite) and ``LDE^{r+1}_{\mathcal{N}_\sigma}(T^*Q,I)`` the
augmented maps whose ``\tilde T``, ``\tilde U`` and ``\tilde f`` are multilayer perceptrons that also
read ``\mu`` [brantner2026learning; Eq. (4.5)](@cite):

!!! info "Universal approximation theorem for PGFHNNs"
    [brantner2026learning; Theorem 4.1](@cite) Let ``r\ge 0`` be an integer and let
    ``\varphi \in LdA^{r+1}(T^*Q,I)``. Then, for every compact set ``K \subset T^*Q\times I`` and
    every ``\epsilon > 0``, there exists a finite sequence of maps
    ``LDE^\mathrm{aug}_{\tilde T_i, \tilde U_i, \tilde f_i} \in LDE^{r+1}_{\mathcal{N}_\sigma}(T^*Q,I)``,
    ``i = 1,\ldots,m``, such that
    ```math
    \left\| \varphi - \pi\circ LDE^\mathrm{aug}_{\tilde T_m, \tilde U_m, \tilde f_m}\circ \ldots \circ LDE^\mathrm{aug}_{\tilde T_1, \tilde U_1, \tilde f_1} \right\|_{C^r(K)} < \epsilon,
    ```
    where ``\pi : T^*Q \times I \longrightarrow T^*Q`` denotes the projection onto ``T^*Q``.

## Time-Dependent and Stochastic Systems

For a time-dependent forced Hamiltonian system, fix a time step ``\Delta t >0``. Then the flow
``F_{t+\Delta t,t}`` can be viewed as a parametric Lagrange-d'Alembert map, with time ``t`` playing
the role of a parameter [brantner2026learning; Section 5.1](@cite). The network then takes the time
of the state as its parameter, `nn(x, (t = t,))`, and
`scripts/reproduction/forced_generalized_hamiltonian_neural_network.jl` trains such a network on a
harmonic oscillator with a sinusoidal driving force.

A stochastic forced Hamiltonian system [brantner2026learning; Eq. (5.2)](@cite) takes the form

```math
\begin{aligned}
d_t q &= \frac{\partial H_0}{\partial p}dt + \sum_{i=1}^m\frac{\partial H_i}{\partial p}\circ dW^i(t), \\
d_t p &= \bigg[-\frac{\partial H_0}{\partial q} + f_0(q,p) \bigg] dt + \sum_{i=1}^m \bigg[-\frac{\partial H_i}{\partial q}+f_i(q,p)\bigg]\circ dW^i(t),
\end{aligned}
```

where ``H_i=H_i(q,p)`` for ``i=0,\ldots,m`` are the Hamiltonian functions, ``f_i=f_i(q,p)`` are the
forcing terms, ``W(t)=(W^1(t),\ldots,W^m(t))`` is the standard ``m``-dimensional Wiener process, and
``\circ`` denotes Stratonovich integration. Stochasticity and time-dependence enter a stochastic
Lagrange-d'Alembert integrator, such as the stochastic implicit midpoint method, via the Wiener
process increments ``\Delta W^i``. With the increments replaced by a deterministic parameter
``\mu``, the step, for a sufficiently small time step, is a parameter-dependent Lagrange-d'Alembert
map ``\varphi_\mu``, which can be learnt from data with a PGFHNN if information about the discrete
Wiener process paths ``W(t_0), W(t_1), \ldots`` is also available
[brantner2026learning; Section 5.2](@cite). The stochastic implicit midpoint method is strongly
convergent of order ``1/2`` in general and of order ``1`` for commutative noise
[brantner2026learning; Section 5.2](@cite). In order to achieve a higher order of convergence, a
numerical scheme must involve higher-order multiple Stratonovich integrals, which then enter
``\varphi_\mu`` as additional parameters: a scheme of order ``3/2`` must involve, besides the
increments ``\Delta W^i``, the integrals
``J_{i,0} = \int_{t_k}^{t_{k+1}} \big(W^i(s) - W^i(t_k)\big)\, ds``, so that
``\mu = (\Delta W^i, J_{j,0})`` [brantner2026learning; Section 5.2](@cite).[^commutative]

[^commutative]: For commutative noise the integrals ``J_{i,j}`` enter only through
    ``J_{i,j} + J_{j,i} = \Delta W^i \Delta W^j``, so order ``1`` needs only the increments. Order
    ``3/2`` still needs ``J_{i,0}``, which the increments do not determine.

The [forced network tutorial](@ref gfhnn_tutorial) trains a GFHNN on a damped harmonic oscillator.
