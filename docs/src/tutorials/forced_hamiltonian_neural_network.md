# [Forced Hamiltonian Neural Network](@id gfhnn_tutorial)

In this tutorial we train a [generalized forced Hamiltonian neural network](@ref gfhnn_architecture)
(GFHNN) [brantner2026learning](@cite) on the linearly damped harmonic oscillator, and compare it
with a [generalized Hamiltonian network](@ref ghnn_architecture) with the same width and number of
integrators, which has no forcing.

## The System

The damped harmonic oscillator has the Hamiltonian ``H(q, p) = (q^2 + p^2)/2`` and the friction
force ``f(q, p) = -\nu p``:

```math
\dot{q} = p, \qquad \dot{p} = -q - \nu p.
```

Its energy ``H`` decays along every trajectory. For ``\nu < 2`` the exact flow over a time ``t`` is
known in closed form, with the frequency ``\omega = \sqrt{1 - \nu^2/4}``:

```@example gfhnn
using HamiltonianNeuralNetworks
using GeometricMachineLearning: Adam, Batch, DataLoader, FeedForwardLoss, NeuralNetwork,
                                TrainingOptimizer, train!
using CairoMakie
import Random # hide
Random.seed!(1234) # hide

const ν = 0.1
const ω = sqrt(1 - ν^2 / 4)

function exact_flow(z, t)
    q₀, p₀ = z
    decay = exp(-ν * t / 2)
    [decay * (q₀ * cos(ω * t) + (p₀ + ν / 2 * q₀) / ω * sin(ω * t)),
        decay * (p₀ * cos(ω * t) - (q₀ + ν / 2 * p₀) / ω * sin(ω * t))]
end

H(z) = (z[1]^2 + z[2]^2) / 2
nothing # hide
```

## The Data

The data are pairs of states one time step ``\Delta t = 0.1`` apart, with the first state of each
pair on a ``21 \times 21`` grid of the square ``[-1, 1]^2``:

```@example gfhnn
const Δt = 0.1
domain = [[q, p] for q in -1:0.1:1 for p in -1:0.1:1]
dl = DataLoader(hcat(domain...), hcat(exact_flow.(domain, Δt)...))
nothing # hide
```

## The Networks

[`ForcedGeneralizedHamiltonianArchitecture`](@ref) with `forcing_type = :QP` composes
`n_integrators` Lagrange-d'Alembert-Euler maps, each with a kinetic energy, a potential energy and a
forcing network of one hidden layer. [`GeneralizedHamiltonianArchitecture`](@ref) has the same
energy networks and no forcing, so its map is symplectic:

```@example gfhnn
forced_arch = ForcedGeneralizedHamiltonianArchitecture(2; width = 5, nhidden = 0,
    n_forcing_layers = 0, n_integrators = 2, forcing_type = :QP)
unforced_arch = GeneralizedHamiltonianArchitecture(2; width = 5, nhidden = 0, n_integrators = 2)
nothing # hide
```

## Training

Both networks map a state to the state one time step later, so they train with the
`FeedForwardLoss` of GeometricMachineLearning, the relative error of that prediction:

```@example gfhnn
function train_network(arch)
    nn = NeuralNetwork(arch)
    loss_array = train!(nn, TrainingOptimizer(nn.params; algorithm = Adam()), dl, Batch(64),
        1000; loss = FeedForwardLoss(), show_progress = false)
    nn, loss_array
end

forced_nn, forced_loss = train_network(forced_arch)
unforced_nn, unforced_loss = train_network(unforced_arch)

fig_loss = Figure()
ax_loss = Axis(fig_loss[1, 1]; xlabel = "epoch", ylabel = "loss", yscale = log10)
lines!(ax_loss, forced_loss; label = "forced")
lines!(ax_loss, unforced_loss; label = "unforced")
axislegend(ax_loss)
fig_loss
```

## Long-Time Integration

We apply each network 600 times, up to ``t = 60``, starting from ``(q, p) = (0.8, 0)``, and compare
with the exact solution:

```@example gfhnn
n_steps = 600
z₀ = [0.8, 0.0]
integrate(nn) = accumulate((z, _) -> nn(z), 1:n_steps; init = z₀)

t = Δt * (0:n_steps)
exact = [exact_flow(z₀, tₖ) for tₖ in t]
forced = [[z₀]; integrate(forced_nn)]
unforced = [[z₀]; integrate(unforced_nn)]

fig = Figure()
ax_q = Axis(fig[1, 1]; xlabel = L"t", ylabel = L"q")
ax_H = Axis(fig[2, 1]; xlabel = L"t", ylabel = L"H")
for (solution, label) in ((exact, "exact"), (forced, "forced"), (unforced, "unforced"))
    lines!(ax_q, t, first.(solution); label)
    lines!(ax_H, t, H.(solution); label)
end
axislegend(ax_q; position = :rt)
fig
```

The energy of the forced network decays along the trajectory, as that of the damped oscillator does,
although not at every step and not at the exact rate. The map of the
unforced network is symplectic, so it preserves area in the phase plane, whatever its weights. The
exact flow over one step shrinks area by the factor ``e^{-\nu\Delta t}``, which no symplectic map
does. A symplectic map can still lower the energy along a single trajectory, but the trained
unforced network does not: its energy oscillates about its initial value, as the plot shows and the
energies at ``t = 60`` confirm.

```@example gfhnn
(exact = H(last(exact)), forced = H(last(forced)), unforced = H(last(unforced)))
```

## Summary

- A GFHNN composes Lagrange-d'Alembert-Euler maps, so it can learn the flow of a system with
  friction, which no symplectic map represents.
- [`ForcedGeneralizedHamiltonianArchitecture`](@ref) with `forcing_type = :QP` is this composition,
  and the [universal approximation theorem](@ref "Universal Approximation") of
  [brantner2026learning](@cite) applies to it.
