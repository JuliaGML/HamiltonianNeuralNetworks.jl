@doc raw"""
    HNNLoss <: NetworkLoss

The loss for a Hamiltonian neural network.

Given phase-space `input` and target vector field `output` ``(\dot{q}, \dot{p})``, it evaluates
the relative residual norm

```math
\mathcal{L}_\mathrm{HNN} = \frac{\|X_H(\mathrm{input}; \theta) - \mathrm{output}\|_2}{\|\mathrm{output}\|_2},
```

i.e., `norm(loss.hvf(input, ps) - output) / norm(output)`.

# Constructor

```julia
HNNLoss(arch::HamiltonianArchitecture)
AbstractNeuralNetworks.NetworkLoss(arch::HamiltonianArchitecture) # equivalent to the above
```

Constructs the Hamiltonian loss for a [`HamiltonianArchitecture`](@ref) `arch`.

# Functor

```julia
loss(c, ps, input, output)
loss(ps, input, output) # equivalent to the above
```
"""
struct HNNLoss{FT} <: NetworkLoss
    hvf::FT
end

function HNNLoss(arch::HamiltonianArchitecture)
    HNNLoss(hamiltonian_vector_field(arch))
end

AbstractNeuralNetworks.NetworkLoss(arch::HamiltonianArchitecture) = HNNLoss(arch)

function (loss::HNNLoss)(::Union{Chain, AbstractExplicitLayer},
        ps::NetworkParameters,
        input::ArrayOrNamedTuple,
        output::ArrayOrNamedTuple)
    loss(ps, input, output)
end

function (loss::HNNLoss)(ps::NetworkParameters,
        input::ArrayOrNamedTuple,
        output::ArrayOrNamedTuple)
    norm(loss.hvf(input, ps) - output) / norm(output)
end
