# [Hamiltonian Neural Network](@id hnn_architecture)

The Hamiltonian Neural Network (HNN) [greydanus2019hamiltonian](@cite) aims at building a [Hamiltonian vector field](@extref GeometricMachineLearning Symplectic-Systems)  with a neural network. We recall that a *canonical Hamiltonian vector field* on ``\mathbb{R}^{2d}`` is one that can be written as:

```math
    X_H(z) = \mathbb{J}_{2d}\nabla_zH,
```
where ``\mathbb{J}_{2d} = \begin{pmatrix} \mathbb{O}_d & \mathbb{I}_d \\ -\mathbb{I}_d & \mathbb{O}_d \end{pmatrix}`` is the canonical Poisson tensor. The idea behind a Hamiltonian neural network is to learn a vector field of this form, i.e. to learn:

```math
    X_{\mathcal{NN}}(z) = \mathbb{J}_{2d}\nabla_z\mathcal{NN},
```
where ``\mathcal{NN}:\mathbb{R}^{2d}\to\mathbb{R}`` is a neural network that approximates the Hamiltonian. There are then two different options to define a *HNN loss*, depending on the format in which the data are given.

## HNN Loss for Vector Field Data

For the first loss, we assume that the given data describe the vector field of the HNN.
[`HamiltonianNeuralNetworks.HNNLoss`](@ref) divides the norm of the vector-field residual by the
norm of the target vector field ``(\dot{q}, \dot{p})``:

```math
\mathcal{L}_\mathrm{HNN} = \frac{\sqrt{\sum_{i=1}^d\left(\Big|\Big|\frac{\partial\mathcal{NN}}{\partial{}q_i} + \dot{p}_i \Big|\Big|_2^2 + \Big|\Big| \frac{\partial\mathcal{NN}}{\partial{}p_i} - \dot{q}_i\Big|\Big|_2^2\right)}}{\|(\dot{q}, \dot{p})\|_2}
```

## HNN Loss for Phase Space Data

For the second loss, we assume that the given data describe points in phase space associated to a Hamiltonian system. For this approach we also need to specify a *symplectic integrator* [hairer2006geometric](@cite) in order to train the neural network. In the following we use the symplectic Euler-B method of Leimkuhler and Reich, *Simulating Hamiltonian Dynamics* (2004), Eqs. (4.6)-(4.7), to define this loss. Hairer, Lubich and Wanner give the same method without a letter, as the left formula of their Eq. (VI.3.1). This integrator does the following:

```math
\mathrm{SymplecticEulerB}: (q^{(t)}, p^{(t)}) \mapsto (q^{(t+1)}, p^{(t+1)})
```

Note that this integrator is implicit in general.

```math
\mathcal{L}_\mathrm{HNN} = \sqrt{\sum_t\sum_{i=1}^d\left(\Big|\Big| \frac{\partial\mathcal{NN}}{\partial{}q_i}(q^{(t)}, p^{(t+1)}) + \frac{p_i^{(t+1)} - p_i^{(t)}}{\Delta{}t} \Big|\Big|_2^2 + \Big|\Big| \frac{\partial\mathcal{NN}}{\partial{}p_i}(q^{(t)}, p^{(t+1)}) - \frac{q_i^{(t+1)} - q_i^{(t)}}{\Delta{}t} \Big|\Big|_2^2\right)}
```

Here the derivatives (i.e. vector field data) ``\dot{q}_i^{(t)}`` and ``\dot{p}_i^{(t)}`` are approximated with the finite differences ``(q_i^{(t+1)} - q_i^{(t)})/\Delta{}t`` and ``(p_i^{(t+1)} - p_i^{(t)})/\Delta{}t``.

A loss of this kind is [`HamiltonianNeuralNetworks.SymplecticEulerLoss`](@ref). Its `:B` variant evaluates the Hamiltonian vector field at ``(q^{(t)}, p^{(t+1)})``, as above, and its `:A` variant at ``(q^{(t+1)}, p^{(t)})``; it compares that field against the finite difference, with the sign convention ``X_H = (\partial{}H/\partial{}p, -\partial{}H/\partial{}q)``, and divides the norm of the difference by the norm of the finite difference.

!!! info
    Usually we use [`Zygote`](https://github.com/FluxML/Zygote.jl) for computing derivatives in `GeometricMachineLearning`, but as the [`Zygote` documentation](https://fluxml.ai/Zygote.jl/dev/limitations/#Second-derivatives-1) itself points out: "Often using a different AD system over Zygote is a better solution [for computing second-order derivatives]." For this reason we compute the loss of the HNN with [`SymbolicNeuralNetworks`](https://github.com/JuliaGNI/SymbolicNeuralNetworks.jl) and optionally also its gradient.

## Library Functions

```@docs
HamiltonianNeuralNetworks.hamiltonian_vector_field(::HamiltonianArchitecture)
HamiltonianNeuralNetworks.HamiltonianArchitecture
HamiltonianNeuralNetworks.StandardHamiltonianArchitecture
HamiltonianNeuralNetworks.HNNLoss
HamiltonianNeuralNetworks.SymplecticEulerLoss
HamiltonianNeuralNetworks._symplectic_euler_evaluation_point
HamiltonianNeuralNetworks.symbolic_hamiltonian_vector_field(::HamiltonianNeuralNetworks.SymbolicNeuralNetwork)
HamiltonianNeuralNetworks.SymbolicPullback(::HamiltonianArchitecture)
```

The [generalized Hamiltonian network](@ref ghnn_architecture) is a different map and has a page of
its own.
