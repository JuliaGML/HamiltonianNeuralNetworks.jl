# A `ForcedGeneralizedHamiltonianArchitecture` with `forcing_type = :QP` is a composition of
# Lagrange-d'Alembert-Euler maps, Eq. (3.2) of Brantner and Tyranowski, arXiv:2608.19688:
#
#     q_{k+1} = q_k + ∂T/∂p(p_k, μ),
#     p_{k+1} = p_k - ∂U/∂q(q_{k+1}, μ) + f(q_{k+1}, p_k, μ).
#
# This is the claim that lets the documentation apply the universal approximation theorems of that
# paper (Theorems 3.4 and 4.1) to the architecture. The script evaluates the map from the energy
# networks and the forcing networks of each integrator, with the gradients taken by central finite
# differences of the energy networks rather than by the generated gradients the layers call, and
# compares it with the forward pass of the network.
#
# The forcing reads `q` *after* the update of `q` and `p` *before* the update of `p`. The second
# check evaluates the forcing at `(q_k, p_k)` instead, and must disagree: otherwise the first check
# could not tell the two orders apart.

using HamiltonianNeuralNetworks
using GeometricMachineLearning: NeuralNetwork, params
import Random

Random.seed!(1234)

const dim = 4
const n = dim ÷ 2
const μ = (m = 0.7,)
const μ_flat = [μ.m]
const n_integrators = 3

arch = ForcedGeneralizedHamiltonianArchitecture(dim; width = 6, nhidden = 1,
    n_forcing_layers = 1, n_integrators, parameters = μ, forcing_type = :QP)
nn = NeuralNetwork(arch)
layers = nn.model.layers
ps = params(nn)
layer_parameters(i) = getproperty(ps, Symbol("L", i))

# the energy of one step as a scalar function of the half of the state it differentiates
energy(i, x) = only(layers[i].energy_model(vcat(x, μ_flat), layer_parameters(i)))

# central finite differences, one entry at a time
function finite_difference_gradient(E, x; h = 1e-5)
    map(1:length(x)) do j
        e = zeros(length(x))
        e[j] = h
        (E(x + e) - E(x - e)) / (2h)
    end
end

forcing(i, q, p) = layers[i].model(vcat(q, p, μ_flat), layer_parameters(i))

# One Lagrange-d'Alembert-Euler map per integrator: layers 3k-2, 3k-1 and 3k are the kinetic step,
# the forcing and the potential step of integrator k.
function lde_composition(q, p; forcing_reads_updated_q = true)
    for k in 1:n_integrators
        a, f, b = 3k - 2, 3k - 1, 3k
        q_new = q + finite_difference_gradient(x -> energy(a, x), p)
        forcing_q = forcing_reads_updated_q ? q_new : q
        p_new = p - finite_difference_gradient(x -> energy(b, x), q_new) +
                forcing(f, forcing_q, p)
        q, p = q_new, p_new
    end
    vcat(q, p)
end

max_error = 0.0
max_wrong_order_difference = Inf
for _ in 1:20
    x = randn(dim)
    network = nn(x, μ)
    global max_error = max(max_error,
        maximum(abs, network - lde_composition(x[1:n], x[(n + 1):end])))
    global max_wrong_order_difference = min(max_wrong_order_difference,
        maximum(abs,
            network -
            lde_composition(x[1:n], x[(n + 1):end]; forcing_reads_updated_q = false)))
end

println("largest difference from the composition of LDE maps:     ", max_error)
println("smallest difference with the forcing read at (q_k, p_k): ", max_wrong_order_difference)

# The finite differences are accurate to about h² ≈ 1e-10 times the third derivative of the energy.
@assert max_error < 1e-7
@assert max_wrong_order_difference > 1e-4
