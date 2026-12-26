# Forward-pass agreement between `GeneralizedHamiltonianArchitecture` and the PyTorch
# implementations of Horn (2026), *Structure-Preserving Neural Networks for Hamiltonian Systems*
# (`AELITTEN/GHNN` and `AELITTEN/PGHNN`) on the published pendulum GHNN (`nn_1` from
# `AELITTEN/NeuralNets_GHNN`) and two seeded PGHNN architectures (`5x2x25` and `10x1x50`).

using HamiltonianNeuralNetworks
using GeometricBase: NullParameters
using GeometricMachineLearning: Chain, NeuralNetwork
using AbstractNeuralNetworks: parameterlength, params
using Test
import TOML

include("../helpers/eltypes.jl")

# Antiderivative of `sigmoid` matching PyTorch `ant_sigmoid(x) = torch.log1p(torch.exp(x))`.
softplus(x) = log1p(exp(x))

const FIXTURE_PATH = joinpath(@__DIR__, "..", "fixtures", "thesis_pytorch_forward_pass.toml")
const FIXTURE = TOML.parsefile(FIXTURE_PATH)

# Convert a TOML nested array of row vectors (PyTorch shape `(dim_in, dim_out)`) into `Matrix{T}`.
function to_matrix(::Type{T}, rows) where {T}
    nrows = length(rows)
    ncols = length(first(rows))
    mat = Matrix{T}(undef, nrows, ncols)
    for i in 1:nrows, j in 1:ncols

        mat[i, j] = T(rows[i][j])
    end
    return mat
end

# Load one energy network's PyTorch weights into a `SymplecticEuler` step's parameters:
# `W_J = K_PT'`, `b_J = b_PT`, and biasless output weights `W_out_J = -a_PT'`.
function load_energy_weights!(step_ps, ::Type{T}, ks, bs, a) where {T}
    count = 0
    for (j, (k_rows, b_vals)) in enumerate(zip(ks, bs))
        layer_ps = getproperty(step_ps, Symbol(:L, j))
        w_mapped = transpose(to_matrix(T, k_rows))
        b_mapped = T.(b_vals)
        @test size(layer_ps.W) == size(w_mapped)
        @test size(layer_ps.b) == size(b_mapped)
        copyto!(layer_ps.W, w_mapped)
        copyto!(layer_ps.b, b_mapped)
        count += length(w_mapped) + length(b_mapped)
    end
    out_ps = getproperty(step_ps, Symbol(:L, length(ks) + 1))
    w_out = -transpose(T.(a))
    @test size(out_ps.W) == size(w_out)
    copyto!(out_ps.W, w_out)
    count += length(w_out)
    return count
end

# Map all integrators of a PyTorch fixture model into `params(nn)`.
# Each integrator `i` maps `U_i` (`*_p`) to `L_{2i-1}` (`SymplecticEulerA`) and `T_i` (`*_q`) to
# `L_{2i}` (`SymplecticEulerB`).
function load_fixture_weights!(nn, model_data, ::Type{T}) where {T}
    ps = params(nn)
    total = 0
    for (idx, integ) in enumerate(model_data["integrators"])
        step_a = getproperty(ps, Symbol(:L, 2 * idx - 1))
        step_b = getproperty(ps, Symbol(:L, 2 * idx))
        total += load_energy_weights!(step_a, T, integ["K_p"], integ["b_p"], integ["a_p"])
        total += load_energy_weights!(step_b, T, integ["K_q"], integ["b_q"], integ["a_q"])
    end
    @test total == parameterlength(nn)
    return nothing
end

# Assert that every array leaf in `params(nn)` has element type `T` and that every bias vector is
# non-zero.
function check_parameter_leaves(nn, ::Type{T}) where {T}
    ps = params(nn)
    has_bias = false
    for step_key in keys(ps)
        step_ps = getproperty(ps, step_key)
        for layer_key in keys(step_ps)
            layer_ps = getproperty(step_ps, layer_key)
            @test eltype(layer_ps.W) === T
            if hasproperty(layer_ps, :b)
                has_bias = true
                @test eltype(layer_ps.b) === T
                @test any(!iszero, layer_ps.b)
            end
        end
    end
    @test has_bias
    return nothing
end

function build_model_from_fixture(model_data)
    n_params = model_data["n_parameters"]
    system_params = n_params == 0 ? NullParameters() : (l = 1.0,)
    arch = GeneralizedHamiltonianArchitecture(
        model_data["dim"];
        width = model_data["width"],
        nhidden = model_data["nhidden"],
        n_integrators = model_data["n_integrators"],
        activation = softplus,
        parameters = system_params)
    return arch, Chain(arch)
end

@testset "PyTorch fixture metadata" begin
    meta = FIXTURE["metadata"]
    @test startswith(meta["ghnn_commit"], "ce087dfa25")
    @test startswith(meta["pghnn_commit"], "729c5bff69")
    @test startswith(meta["neuralnets_commit"], "7669c77f6f")
    @test meta["dtype"] == "float64"
    @test !isempty(meta["pytorch_version"])
end

@testset "GHNN forward pass matches PyTorch (ghnn_pendulum_nn1)" begin
    model_data = FIXTURE["ghnn_pendulum_nn1"]
    arch, model = build_model_from_fixture(model_data)
    inputs = model_data["inputs"]
    refs = model_data["outputs"]
    dim = model_data["dim"]
    half = dim ÷ 2

    @testset "precision $T" for T in REAL_ELTYPES
        nn = NeuralNetwork(arch, model, T)
        load_fixture_weights!(nn, model_data, T)
        check_parameter_leaves(nn, T)

        for (inp, ref) in zip(inputs, refs)
            x = T.(inp)
            y_ref = T.(ref)

            # Vector input.
            y_vec = nn(x)
            @test eltype(y_vec) === T
            @test size(y_vec) == (dim,)
            @test isapprox(y_vec, y_ref; rtol = 100 * eps(T))

            # `(q, p)` named-tuple input.
            qp = (q = x[1:half], p = x[(half + 1):dim])
            y_qp = nn(qp)
            @test y_qp isa NamedTuple{(:q, :p)}
            @test eltype(y_qp.q) === T
            @test eltype(y_qp.p) === T
            @test isapprox(y_qp.q, y_ref[1:half]; rtol = 100 * eps(T))
            @test isapprox(y_qp.p, y_ref[(half + 1):dim]; rtol = 100 * eps(T))
        end

        # Batched `2d × k` matrix input.
        X = reduce(hcat, [T.(inp) for inp in inputs])
        Y_ref = reduce(hcat, [T.(ref) for ref in refs])
        Y = nn(X)
        @test eltype(Y) === T
        @test size(Y) == (dim, length(inputs))
        for i in eachindex(inputs)
            @test isapprox(Y[:, i], Y_ref[:, i]; rtol = 100 * eps(T))
        end
    end
end

@testset "PGHNN forward pass matches PyTorch ($model_name)" for model_name in (
    "pghnn_pendulum_5x2x25", "pghnn_pendulum_10x1x50")
    model_data = FIXTURE[model_name]
    arch, model = build_model_from_fixture(model_data)
    inputs = model_data["inputs"]
    param_rows = model_data["parameters"]
    refs = model_data["outputs"]
    dim = model_data["dim"]
    half = dim ÷ 2

    @testset "precision $T" for T in REAL_ELTYPES
        nn = NeuralNetwork(arch, model, T)
        load_fixture_weights!(nn, model_data, T)
        check_parameter_leaves(nn, T)

        μs = [(l = T(row[1]),) for row in param_rows]

        for (inp, μ, ref) in zip(inputs, μs, refs)
            x = T.(inp)
            y_ref = T.(ref)

            # Vector input with system parameter `μ`.
            y_vec = nn(x, μ)
            @test eltype(y_vec) === T
            @test size(y_vec) == (dim,)
            @test isapprox(y_vec, y_ref; rtol = 100 * eps(T))

            # `(q, p)` named-tuple input with system parameter `μ`.
            qp = (q = x[1:half], p = x[(half + 1):dim])
            y_qp = nn(qp, μ)
            @test y_qp isa NamedTuple{(:q, :p)}
            @test eltype(y_qp.q) === T
            @test eltype(y_qp.p) === T
            @test isapprox(y_qp.q, y_ref[1:half]; rtol = 100 * eps(T))
            @test isapprox(y_qp.p, y_ref[(half + 1):dim]; rtol = 100 * eps(T))
        end

        # Batched `2d × 1 × k` 3-tensor input with a `Vector` of per-sample `μ`s.
        X = reshape(reduce(hcat, [T.(inp) for inp in inputs]), dim, 1, length(inputs))
        Y = nn(X, μs)
        @test eltype(Y) === T
        @test size(Y) == (dim, 1, length(inputs))
        for i in eachindex(inputs)
            @test isapprox(Y[:, 1, i], T.(refs[i]); rtol = 100 * eps(T))
        end

        # Distinct `μ` values at the same phase-space state produce distinct outputs.
        @test inputs[1] == inputs[end]
        @test μs[1] != μs[end]
        @test !isapprox(nn(T.(inputs[1]), μs[1]), nn(T.(inputs[1]), μs[end]);
            rtol = 100 * eps(T))
        @test !isapprox(Y[:, 1, 1], Y[:, 1, end]; rtol = 100 * eps(T))
    end
end
