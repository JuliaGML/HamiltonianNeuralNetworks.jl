# Reproduce the mathematical pendulum GHNN experiment of Philipp Horn,
# "Structure-Preserving Neural Networks for Hamiltonian Systems", PhD dissertation
# (Proefschrift), Technische Universiteit Eindhoven, 2026, §4.5.1 (Fig. 4.7;
# `AELITTEN/NeuralNets_GHNN` `7669c77f6f`).
#
# System: H(q, p) = p^2 / 2 - cos(q), 500 trajectories with q0 ~ Uniform(-0.95*pi, 0.95*pi)
# and p0 = 0 integrated over one period T with symplectic Euler (p then q, dt = 0.01 refined
# to tol = 1e-4) and sampled at h = 0.1. Training pairs are cut at the first q = 0 crossing
# (0.25 T), split 80/10/10 by trajectory into train/validation/test sets, and scaled by the
# order of magnitude of their training means (pos_scaling = 1.0, mom_scaling = 0.1).
#
# Architecture: GeneralizedHamiltonianArchitecture(2; width = 25, nhidden = 1,
# n_integrators = 5, activation = softplus) (7250 parameters) in Float32, matching the
# 2-hidden-layer energy networks and float32 precision of the reference implementation.
# Training uses MSE loss, N(0, 0.01^2) weight initialization with zero biases, and Adam
# (beta1 = 0.9, beta2 = 0.999, eps = 1e-8) over 10 deterministic seeds. Because the symbolic
# runtime-generated gradient expressions of width-25 layers are expensive to differentiate
# through Zygote or symbolic pullbacks, the training loop uses an equivalent analytical
# matrix pullback over the exact `NeuralNetwork` parameters (verified against `nn(x)` at
# startup) and evaluates test rollouts through `nn(x)` directly. Horn (2026) trains 25,000
# epochs on GPU at constant lr = 1e-3; for CPU tractability this script trains 4,000 epochs
# with cosine annealing from 1e-3 to 1e-4 and keeps the best validation checkpoint.
#
# Usage:
#   julia --startup-file=no --project=scripts -t auto \
#       scripts/reproduction/ghnn_pendulum.jl [--results-dir DIR] [--runs-dir DIR]
#
# Under HNN_SMOKE=1, tiny sizes exercise the full data-generation, training, rollout, MAE
# evaluation, and plotting pipeline in seconds.

using HamiltonianNeuralNetworks: GeneralizedHamiltonianArchitecture
using GeometricMachineLearning: CPU, NeuralNetwork, parameterlength
using CairoMakie: Axis, Figure, Legend, band!, lines!, rangebars!, save, scatter!, xlims!
using LaTeXStrings: @L_str
using LinearAlgebra: BLAS, mul!
using Printf: @printf
using Random: AbstractRNG, MersenneTwister, randperm, shuffle!

# `smoke_size(full, smoke)` returns the second when HNN_SMOKE is set. See scripts/README.md.
include("../utilities/smoke.jl")

# Reference 50-run GHNN MAE quantiles at t = T from `AELITTEN/NeuralNets_GHNN`
# (`7669c77f6f`).
const THESIS_MAE_Q10 = 0.000860622
const THESIS_MAE_MEDIAN = 0.00183846
const THESIS_MAE_MEAN = 0.00257612
const THESIS_MAE_Q90 = 0.00542050

# Experiment size constants (reduced under HNN_SMOKE=1).
const N_TRAJECTORIES = smoke_size(500, 10)
const N_SEEDS = smoke_size(10, 2)
const N_EPOCHS = smoke_size(4000, 2)
const BATCH_SIZE = smoke_size(200, 16)
const CHECKPOINT_EVERY = smoke_size(25, 1)

# Pendulum integration and sampling constants from Horn (2026) §4.5.1.
const DATA_SEED = 0
const NU_Q = 0.95
const DT_INTEGRATION = 0.01
const INTEGRATION_TOL = 1e-4
const MAX_SUBSTEPS = 100
const MAX_PERIOD_TIME = 100.0
const STEP_SIZE = 0.1
const VAL_SHARE = 0.1
const TEST_SHARE = 0.1

# GHNN architecture and Adam hyperparameters.
const GHNN_WIDTH = 25
const GHNN_NHIDDEN = 1
const GHNN_N_INTEGRATORS = 5
const EXPECTED_PARAM_COUNT = 7250
const LR_MAX = 1.0f-3
const LR_MIN = 1.0f-4
const ADAM_BETA1 = 0.9f0
const ADAM_BETA2 = 0.999f0
const ADAM_EPS = 1.0f-8

softplus(x) = log1p(exp(x))

"""
    parse_cli_dirs(args)

Parse `--results-dir` and `--runs-dir` from `args`, falling back to `HNN_RESULTS_DIR`,
`HNN_RUNS_DIR`, or a fresh temporary directory so the script never writes into the
repository checkout.
"""
function parse_cli_dirs(args::AbstractVector{<:AbstractString})
    results_dir = get(ENV, "HNN_RESULTS_DIR", "")
    runs_dir = get(ENV, "HNN_RUNS_DIR", "")
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--results-dir"
            i < length(args) || throw(ArgumentError("--results-dir requires a path"))
            results_dir = args[i + 1]
            i += 2
        elseif startswith(arg, "--results-dir=")
            results_dir = arg[(length("--results-dir=") + 1):end]
            i += 1
        elseif arg == "--runs-dir"
            i < length(args) || throw(ArgumentError("--runs-dir requires a path"))
            runs_dir = args[i + 1]
            i += 2
        elseif startswith(arg, "--runs-dir=")
            runs_dir = arg[(length("--runs-dir=") + 1):end]
            i += 1
        else
            throw(ArgumentError("unknown command-line argument: $(arg)"))
        end
    end
    default_tmp = (isempty(results_dir) || isempty(runs_dir)) ? mktempdir() : ""
    isempty(results_dir) && (results_dir = default_tmp)
    isempty(runs_dir) && (runs_dir = default_tmp)
    mkpath(results_dir)
    mkpath(runs_dir)
    return (results_dir = results_dir, runs_dir = runs_dir)
end

# Symplectic Euler step (p then q) for H(q, p) = p^2 / 2 - cos(q), matching
# `symp_euler_sep`.
function symp_euler_b_step(q::Float64, p::Float64, h::Float64)
    p_new = p - h * sin(q)
    q_new = q + h * p_new
    return q_new, p_new
end

# Integrate one pendulum trajectory over one period T, refining each dt step by dyadic
# sub-stepping until successive refinements agree within `tol`.
function integrate_pendulum_period(q0::Float64, p0::Float64;
        dt::Float64 = DT_INTEGRATION, tol::Float64 = INTEGRATION_TOL,
        max_substeps::Int = MAX_SUBSTEPS, max_time::Float64 = MAX_PERIOD_TIME)
    qs = Float64[q0]
    ps = Float64[p0]
    ts = Float64[0.0]
    q, p = q0, p0
    period = max_time
    found_crossing = false
    t = 0.0
    while t < period && t < max_time
        q_old, p_old = q, p
        q, p = symp_euler_b_step(q_old, p_old, dt)
        diff_norm = 2.0 * tol
        j = 1
        while tol < diff_norm && (1 << j) <= max_substeps
            q_prev, p_prev = q, p
            q, p = q_old, p_old
            n_sub = 1 << j
            h_sub = dt / n_sub
            for _ in 1:n_sub
                q, p = symp_euler_b_step(q, p, h_sub)
            end
            diff_norm = hypot(p - p_prev, q - q_prev)
            j += 1
        end
        if !found_crossing && sign(q) != sign(q_old)
            period = 4.0 * (t + abs(q_old) / (abs(q) + abs(q_old)) * dt)
            found_crossing = true
        end
        t += dt
        push!(qs, q)
        push!(ps, p)
        push!(ts, t)
    end
    return (t = ts, q = qs, p = ps, T = period)
end

wrap_angle(q::Real) = mod(q + π, 2π) - π

function wrapped_angle_absdiff(q_ref::Real, q_pred::Real)
    d = abs(wrap_angle(q_ref) - wrap_angle(q_pred))
    return π - abs(d - π)
end

# Generate `n_runs` trajectories, split 80/10/10, and cut training/validation pairs at
# the first q = 0 crossing (0.25 T).
function generate_pendulum_dataset(n_runs::Int;
        seed::Int = DATA_SEED, dt::Float64 = DT_INTEGRATION, h::Float64 = STEP_SIZE)
    rng = MersenneTwister(seed)
    TrajT = NamedTuple{
        (:t, :q, :p, :T),
        Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}, Float64}}
    trajs = Vector{TrajT}(undef, n_runs)
    for i in 1:n_runs
        q0 = NU_Q * (2.0 * rand(rng) - 1.0) * π
        while abs(q0) < 1e-6
            q0 = NU_Q * (2.0 * rand(rng) - 1.0) * π
        end
        trajs[i] = integrate_pendulum_period(q0, 0.0; dt = dt)
    end

    stride = round(Int, h / dt)
    perm = randperm(rng, n_runs)
    n_val = max(1, floor(Int, VAL_SHARE * n_runs))
    n_test = max(1, floor(Int, TEST_SHARE * n_runs))
    val_ids = perm[1:n_val]
    test_ids = perm[(n_val + 1):(n_val + n_test)]
    train_ids = perm[(n_val + n_test + 1):end]

    function extract_pairs(ids)
        xs = Vector{Float64}[]
        ys = Vector{Float64}[]
        for id in ids
            tr = trajs[id]
            idxs = 1:stride:length(tr.t)
            qs_h = @view tr.q[idxs]
            ps_h = @view tr.p[idxs]
            n_pairs = length(qs_h) - 1
            until = n_pairs
            for k in 1:(n_pairs - 1)
                if sign(qs_h[k + 1]) != sign(qs_h[k])
                    until = k
                    break
                end
            end
            for k in 1:until
                q_k = qs_h[k]
                q_next = qs_h[k + 1]
                shift = q_k - wrap_angle(q_k)
                push!(xs, [q_k - shift, ps_h[k]])
                push!(ys, [q_next - shift, ps_h[k + 1]])
            end
        end
        return reduce(hcat, xs), reduce(hcat, ys)
    end

    X_tr, Y_tr = extract_pairs(train_ids)
    X_val, Y_val = extract_pairs(val_ids)
    return (trajs = trajs, train_ids = train_ids, val_ids = val_ids, test_ids = test_ids,
        X_tr = X_tr, Y_tr = Y_tr, X_val = X_val, Y_val = Y_val)
end

# Compute `pos_scaling` and `mom_scaling` as powers of 10 from the training means, matching
# `ghnn/data/adaptor.py`.
function compute_scalings(X_tr::Matrix{Float64}, Y_tr::Matrix{Float64})
    n = size(X_tr, 2)
    mean_q = (sum(abs, @view X_tr[1, :]) + sum(abs, @view Y_tr[1, :])) / (2 * n)
    mean_p = (sum(abs, @view X_tr[2, :]) + sum(abs, @view Y_tr[2, :])) / (2 * n)
    pos_scaling = 10.0^floor(log10(mean_q))
    mom_scaling = 10.0^floor(log10(mean_p))
    return (pos_scaling = pos_scaling, mom_scaling = mom_scaling)
end

function scale_states(
        ::Type{T}, X::Matrix{Float64}, pos_scaling::Float64,
        mom_scaling::Float64) where {T}
    out = Matrix{T}(undef, 2, size(X, 2))
    @inbounds for j in axes(X, 2)
        out[1, j] = T(X[1, j] / pos_scaling)
        out[2, j] = T(X[2, j] / mom_scaling)
    end
    return out
end

# Concrete views onto the parameters of one `SymplecticEuler` layer (`SymbolicEnergy` with
# `nhidden = 1`: `Dense(1, w) -> Dense(w, w) -> Linear(w, 1)`).
struct LayerView{T}
    W1::Matrix{T}
    b1::Vector{T}
    W2::Matrix{T}
    b2::Vector{T}
    W3::Matrix{T}
end

struct LayerGradCache{T}
    z1::Matrix{T}
    s1::Matrix{T}
    h1::Matrix{T}
    z2::Matrix{T}
    s2::Matrix{T}
    g2::Matrix{T}
    m::Matrix{T}
    g1::Matrix{T}
    dg1::Matrix{T}
    dm::Matrix{T}
    dg2::Matrix{T}
    dz2::Matrix{T}
    dh1::Matrix{T}
    dz1::Matrix{T}
    du::Matrix{T}
    u_saved::Matrix{T}
end

function make_layer_views(ps)
    return [LayerView(lps.L1.W, lps.L1.b, lps.L2.W, lps.L2.b, lps.L3.W)
            for lps in values(ps)]
end

function make_caches(::Type{T}, nlayers::Int, w::Int, B::Int) where {T}
    return [LayerGradCache(
                Matrix{T}(undef, w, B), Matrix{T}(undef, w, B), Matrix{T}(undef, w, B),
                Matrix{T}(undef, w, B), Matrix{T}(undef, w, B), Matrix{T}(undef, w, B),
                Matrix{T}(undef, w, B), Matrix{T}(undef, w, B), Matrix{T}(undef, w, B),
                Matrix{T}(undef, w, B), Matrix{T}(undef, w, B), Matrix{T}(undef, w, B),
                Matrix{T}(undef, w, B), Matrix{T}(undef, w, B), Matrix{T}(undef, 1, B),
                Matrix{T}(undef, 1, B)) for _ in 1:nlayers]
end

function copy_params!(dst::Vector{LayerView{T}}, src::Vector{LayerView{T}}) where {T}
    for k in eachindex(dst)
        copyto!(dst[k].W1, src[k].W1)
        copyto!(dst[k].b1, src[k].b1)
        copyto!(dst[k].W2, src[k].W2)
        copyto!(dst[k].b2, src[k].b2)
        copyto!(dst[k].W3, src[k].W3)
    end
    return nothing
end

# Match the PyTorch GHNN initialization: N(0, 0.01^2) weights and zero biases, drawn untyped
# in Float64 and rounded to T so Float32 and Float64 share the same RNG stream.
function init_small_normal!(ps, rng::AbstractRNG, ::Type{T}) where {T}
    for lps in values(ps)
        for arr in (lps.L1.W, lps.L2.W, lps.L3.W)
            for i in eachindex(arr)
                arr[i] = T(0.01 * randn(rng))
            end
        end
        fill!(lps.L1.b, zero(T))
        fill!(lps.L2.b, zero(T))
    end
    return nothing
end

# Forward pass of the GHNN written in matrix form (exact counterpart of `nn(x)`).
function forward_matrix(pviews::Vector{LayerView{T}}, X::AbstractMatrix{T}) where {T}
    B = size(X, 2)
    w = size(pviews[1].W1, 1)
    q = X[1:1, :]
    p = X[2:2, :]
    z1 = Matrix{T}(undef, w, B)
    s1 = Matrix{T}(undef, w, B)
    h1 = Matrix{T}(undef, w, B)
    z2 = Matrix{T}(undef, w, B)
    g2 = Matrix{T}(undef, w, B)
    m = Matrix{T}(undef, w, B)
    g1 = Matrix{T}(undef, w, B)
    du = Matrix{T}(undef, 1, B)
    @inbounds for k in eachindex(pviews)
        is_A = isodd(k)
        lv = pviews[k]
        u = is_A ? p : q
        mul!(z1, lv.W1, u)
        for b in 1:B
            @simd for i in 1:w
                z = z1[i, b] + lv.b1[i]
                az = abs(z)
                em = exp(-az)
                inv_1p = inv(one(T) + em)
                s1[i, b] = ifelse(z >= zero(T), inv_1p, em * inv_1p)
                h1[i, b] = max(z, zero(T)) + log1p(em)
            end
        end
        mul!(z2, lv.W2, h1)
        for b in 1:B
            @simd for i in 1:w
                z = z2[i, b] + lv.b2[i]
                g2[i, b] = inv(one(T) + exp(-z)) * lv.W3[1, i]
            end
        end
        mul!(m, lv.W2', g2)
        for b in 1:B
            @simd for i in 1:w
                g1[i, b] = s1[i, b] * m[i, b]
            end
        end
        mul!(du, lv.W1', g1)
        if is_A
            q .+= du
        else
            p .-= du
        end
    end
    return vcat(q, p)
end

function eval_mse(
        pviews::Vector{LayerView{T}}, X::Matrix{T}, Y::Matrix{T}) where {T}
    pred = forward_matrix(pviews, X)
    pred .-= Y
    return sum(abs2, pred) / T(length(Y))
end

# Zero-allocation forward and analytical reverse pass for MSE loss.
function mse_loss_and_grad!(
        gviews::Vector{LayerView{T}}, pviews::Vector{LayerView{T}},
        caches::Vector{LayerGradCache{T}},
        q::Matrix{T}, p::Matrix{T}, dq::Matrix{T}, dp::Matrix{T},
        x::AbstractMatrix{T}, y_target::AbstractMatrix{T}) where {T}
    nlayers = length(pviews)
    B = size(x, 2)
    w = size(pviews[1].W1, 1)
    @inbounds for b in 1:B
        q[1, b] = x[1, b]
        p[1, b] = x[2, b]
    end

    @inbounds for k in 1:nlayers
        is_A = isodd(k)
        lv = pviews[k]
        c = caches[k]
        u = is_A ? p : q
        copyto!(c.u_saved, u)
        mul!(c.z1, lv.W1, u)
        for b in 1:B
            @simd for i in 1:w
                z = c.z1[i, b] + lv.b1[i]
                c.z1[i, b] = z
                az = abs(z)
                em = exp(-az)
                inv_1p = inv(one(T) + em)
                c.s1[i, b] = ifelse(z >= zero(T), inv_1p, em * inv_1p)
                c.h1[i, b] = max(z, zero(T)) + log1p(em)
            end
        end
        mul!(c.z2, lv.W2, c.h1)
        for b in 1:B
            @simd for i in 1:w
                z = c.z2[i, b] + lv.b2[i]
                c.z2[i, b] = z
                s = inv(one(T) + exp(-z))
                c.s2[i, b] = s
                c.g2[i, b] = s * lv.W3[1, i]
            end
        end
        mul!(c.m, lv.W2', c.g2)
        for b in 1:B
            @simd for i in 1:w
                c.g1[i, b] = c.s1[i, b] * c.m[i, b]
            end
        end
        mul!(c.du, lv.W1', c.g1)
        if is_A
            @simd for b in 1:B
                q[1, b] += c.du[1, b]
            end
        else
            @simd for b in 1:B
                p[1, b] -= c.du[1, b]
            end
        end
    end

    inv_N = inv(T(2 * B))
    scale = T(2) * inv_N
    loss = zero(T)
    @inbounds @simd for b in 1:B
        rq = q[1, b] - y_target[1, b]
        rp = p[1, b] - y_target[2, b]
        loss += rq * rq + rp * rp
        dq[1, b] = rq * scale
        dp[1, b] = rp * scale
    end
    loss *= inv_N

    @inbounds for k in nlayers:-1:1
        is_A = isodd(k)
        lv = pviews[k]
        gv = gviews[k]
        c = caches[k]
        if is_A
            copyto!(c.du, dq)
        else
            @simd for b in 1:B
                c.du[1, b] = -dp[1, b]
            end
        end
        mul!(c.dg1, lv.W1, c.du)
        for b in 1:B
            @simd for i in 1:w
                c.dm[i, b] = c.dg1[i, b] * c.s1[i, b]
            end
        end
        mul!(c.dg2, lv.W2, c.dm)
        for b in 1:B
            @simd for i in 1:w
                s2 = c.s2[i, b]
                c.dz2[i, b] = c.dg2[i, b] * lv.W3[1, i] * s2 * (one(T) - s2)
            end
        end
        mul!(c.dh1, lv.W2', c.dz2)
        for b in 1:B
            @simd for i in 1:w
                s1 = c.s1[i, b]
                ds1 = c.dg1[i, b] * c.m[i, b]
                c.dz1[i, b] = ds1 * s1 * (one(T) - s1) + c.dh1[i, b] * s1
            end
        end
        mul!(gv.W1, c.g1, c.du')
        mul!(gv.W1, c.dz1, c.u_saved', one(T), one(T))
        mul!(gv.W2, c.g2, c.dm')
        mul!(gv.W2, c.dz2, c.h1', one(T), one(T))
        for i in 1:w
            ab1 = zero(T)
            ab2 = zero(T)
            aw3 = zero(T)
            @simd for b in 1:B
                ab1 += c.dz1[i, b]
                ab2 += c.dz2[i, b]
                aw3 += c.dg2[i, b] * c.s2[i, b]
            end
            gv.b1[i] = ab1
            gv.b2[i] = ab2
            gv.W3[1, i] = aw3
        end
        mul!(c.du, lv.W1', c.dz1)
        if is_A
            @simd for b in 1:B
                dp[1, b] += c.du[1, b]
            end
        else
            @simd for b in 1:B
                dq[1, b] += c.du[1, b]
            end
        end
    end
    return loss
end

@inline function adam_update_array!(
        P::AbstractArray{T}, G::AbstractArray{T},
        M::AbstractArray{T}, V::AbstractArray{T},
        step_size::T, inv_sqrt_bc2::T, β1::T, β2::T, ϵ::T) where {T}
    @inbounds @simd for i in eachindex(P)
        g = G[i]
        m = β1 * M[i] + (one(T) - β1) * g
        v = β2 * V[i] + (one(T) - β2) * g * g
        M[i] = m
        V[i] = v
        P[i] -= step_size * m / (sqrt(v) * inv_sqrt_bc2 + ϵ)
    end
    return nothing
end

function adam_step!(pviews::Vector{LayerView{T}}, gviews::Vector{LayerView{T}},
        mviews::Vector{LayerView{T}}, vviews::Vector{LayerView{T}},
        step::Int, lr::T, β1::T, β2::T, ϵ::T) where {T}
    bc1 = one(T) - β1^step
    bc2 = one(T) - β2^step
    step_size = lr / bc1
    inv_sqrt_bc2 = inv(sqrt(bc2))
    @inbounds for k in eachindex(pviews)
        pv, gv, mv, vv = pviews[k], gviews[k], mviews[k], vviews[k]
        adam_update_array!(pv.W1, gv.W1, mv.W1, vv.W1, step_size, inv_sqrt_bc2, β1, β2, ϵ)
        adam_update_array!(pv.b1, gv.b1, mv.b1, vv.b1, step_size, inv_sqrt_bc2, β1, β2, ϵ)
        adam_update_array!(pv.W2, gv.W2, mv.W2, vv.W2, step_size, inv_sqrt_bc2, β1, β2, ϵ)
        adam_update_array!(pv.b2, gv.b2, mv.b2, vv.b2, step_size, inv_sqrt_bc2, β1, β2, ϵ)
        adam_update_array!(pv.W3, gv.W3, mv.W3, vv.W3, step_size, inv_sqrt_bc2, β1, β2, ϵ)
    end
    return nothing
end

function cosine_lr(epoch::Int, n_epochs::Int, lr_max::T, lr_min::T) where {T}
    n_epochs <= 1 && return lr_max
    frac = T(epoch - 1) / T(n_epochs - 1)
    return lr_min + T(0.5) * (lr_max - lr_min) * (one(T) + cos(T(π) * frac))
end

function train_one_seed!(nn, X_tr::Matrix{T}, Y_tr::Matrix{T},
        X_val::Matrix{T}, Y_val::Matrix{T};
        seed::Int, n_epochs::Int, batch_size::Int,
        lr_max::T = T(LR_MAX), lr_min::T = T(LR_MIN),
        β1::T = T(ADAM_BETA1), β2::T = T(ADAM_BETA2), ϵ::T = T(ADAM_EPS),
        checkpoint_every::Int = CHECKPOINT_EVERY) where {T}
    rng = MersenneTwister(seed)
    init_small_normal!(nn.params, rng, T)
    pviews = make_layer_views(nn.params)
    best_ps = deepcopy(nn.params)
    bviews = make_layer_views(best_ps)
    grads = deepcopy(nn.params)
    gviews = make_layer_views(grads)
    m_state = deepcopy(nn.params)
    mviews = make_layer_views(m_state)
    v_state = deepcopy(nn.params)
    vviews = make_layer_views(v_state)
    for k in eachindex(mviews), lv in (mviews[k], vviews[k])

        fill!(lv.W1, zero(T))
        fill!(lv.b1, zero(T))
        fill!(lv.W2, zero(T))
        fill!(lv.b2, zero(T))
        fill!(lv.W3, zero(T))
    end

    nlayers = length(pviews)
    w = size(pviews[1].W1, 1)
    n_tr = size(X_tr, 2)
    B = min(batch_size, n_tr)
    n_batches = n_tr ÷ B
    caches = make_caches(T, nlayers, w, B)
    qbuf = Matrix{T}(undef, 1, B)
    pbuf = Matrix{T}(undef, 1, B)
    dqbuf = Matrix{T}(undef, 1, B)
    dpbuf = Matrix{T}(undef, 1, B)
    xb = Matrix{T}(undef, 2, B)
    yb = Matrix{T}(undef, 2, B)
    perm = collect(1:n_tr)

    best_val = eval_mse(pviews, X_val, Y_val)
    best_epoch = 0
    copy_params!(bviews, pviews)
    step = 0

    for epoch in 1:n_epochs
        shuffle!(rng, perm)
        lr = cosine_lr(epoch, n_epochs, lr_max, lr_min)
        last_loss = zero(T)
        for bi in 0:(n_batches - 1)
            off = bi * B
            @inbounds for j in 1:B
                idx = perm[off + j]
                xb[1, j] = X_tr[1, idx]
                xb[2, j] = X_tr[2, idx]
                yb[1, j] = Y_tr[1, idx]
                yb[2, j] = Y_tr[2, idx]
            end
            step += 1
            last_loss = mse_loss_and_grad!(
                gviews, pviews, caches, qbuf, pbuf, dqbuf, dpbuf, xb, yb)
            isfinite(last_loss) || break
            adam_step!(pviews, gviews, mviews, vviews, step, lr, β1, β2, ϵ)
        end
        isfinite(last_loss) || break
        if epoch % checkpoint_every == 0 || epoch == n_epochs
            vl = eval_mse(pviews, X_val, Y_val)
            if isfinite(vl) && vl < best_val
                best_val = vl
                best_epoch = epoch
                copy_params!(bviews, pviews)
            end
        end
    end
    copy_params!(pviews, bviews)
    return (best_val = best_val, best_epoch = best_epoch)
end

function interp_linear(ts::Vector{Float64}, ys::Vector{Float64}, tq::Float64)
    if tq <= ts[1]
        return ys[1] + (tq - ts[1]) / (ts[2] - ts[1]) * (ys[2] - ys[1])
    elseif tq >= ts[end]
        return ys[end] + (tq - ts[end]) / (ts[end] - ts[end - 1]) * (ys[end] - ys[end - 1])
    end
    idx = searchsortedlast(ts, tq)
    idx == length(ts) && return ys[end]
    α = (tq - ts[idx]) / (ts[idx + 1] - ts[idx])
    return (1.0 - α) * ys[idx] + α * ys[idx + 1]
end

# Roll out each test trajectory through `nn(state)` for one full period T and compute the
# mean absolute error (|Delta q| + |Delta p|) / 2 on a 101-point grid over t/T in [0, 1],
# wrapping q modulo 2*pi onto [-pi, pi] (matching `ghnn/analyze/metrics.py`).
function evaluate_test_mae(
        nn, ds, pos_scaling::Float64, mom_scaling::Float64; h::Float64 = STEP_SIZE)
    T_el = eltype(first(nn.params).L1.W)
    n_grid = 101
    grid = collect(range(0.0, 1.0; length = n_grid))
    mae_accum = zeros(Float64, n_grid)
    test_ids = ds.test_ids
    state = Matrix{T_el}(undef, 2, 1)
    for id in test_ids
        tr = ds.trajs[id]
        n_steps = floor(Int, tr.t[end] / h)
        pred_q = Vector{Float64}(undef, n_steps + 1)
        pred_p = Vector{Float64}(undef, n_steps + 1)
        pred_t = Vector{Float64}(undef, n_steps + 1)
        pred_q[1] = tr.q[1]
        pred_p[1] = tr.p[1]
        pred_t[1] = 0.0
        for s in 1:n_steps
            state[1, 1] = T_el(pred_q[s] / pos_scaling)
            state[2, 1] = T_el(pred_p[s] / mom_scaling)
            out = nn(state)
            pred_q[s + 1] = wrap_angle(Float64(out[1, 1]) * pos_scaling)
            pred_p[s + 1] = Float64(out[2, 1]) * mom_scaling
            pred_t[s + 1] = s * h
        end
        err_q = Vector{Float64}(undef, n_steps + 1)
        err_p = Vector{Float64}(undef, n_steps + 1)
        for s in 1:(n_steps + 1)
            ref_q = wrap_angle(interp_linear(tr.t, tr.q, pred_t[s]))
            ref_p = interp_linear(tr.t, tr.p, pred_t[s])
            err_q[s] = wrapped_angle_absdiff(ref_q, pred_q[s])
            err_p[s] = abs(ref_p - pred_p[s])
        end
        ts_norm = collect(range(0.0, 1.0; length = n_steps + 1))
        for j in 1:n_grid
            eq = interp_linear(ts_norm, err_q, grid[j])
            ep = interp_linear(ts_norm, err_p, grid[j])
            mae_accum[j] += 0.5 * (abs(eq) + abs(ep))
        end
    end
    mae_accum ./= length(test_ids)
    return grid, mae_accum
end

function quantile_linear(vals::AbstractVector{<:Real}, q::Float64)
    s = sort(collect(Float64, vals))
    length(s) == 1 && return s[1]
    pos = 1.0 + q * (length(s) - 1)
    lo = floor(Int, pos)
    hi = ceil(Int, pos)
    w = pos - lo
    return (1.0 - w) * s[lo] + w * s[hi]
end

function write_summary(runs_dir::AbstractString, results, stats)
    summary_path = joinpath(runs_dir, "ghnn_pendulum_summary.txt")
    open(summary_path, "w") do io
        println(io,
            "# GHNN mathematical pendulum reproduction (Horn 2026 §4.5.1, Fig. 4.7)")
        println(io, "n_trajectories = ", N_TRAJECTORIES)
        println(io, "n_seeds = ", N_SEEDS)
        println(io, "n_epochs = ", N_EPOCHS)
        println(io, "batch_size = ", BATCH_SIZE)
        println(io, "mean_mae_T = ", stats.mean_T)
        println(io, "q10_mae_T = ", stats.q10_T)
        println(io, "median_mae_T = ", stats.median_T)
        println(io, "q90_mae_T = ", stats.q90_T)
        println(io, "mean_peak_mae = ", stats.mean_peak)
        println(io, "q10_peak_mae = ", stats.q10_peak)
        println(io, "median_peak_mae = ", stats.median_peak)
        println(io, "q90_peak_mae = ", stats.q90_peak)
        println(io, "thesis_q10_T = ", THESIS_MAE_Q10)
        println(io, "thesis_median_T = ", THESIS_MAE_MEDIAN)
        println(io, "thesis_mean_T = ", THESIS_MAE_MEAN)
        println(io, "thesis_q90_T = ", THESIS_MAE_Q90)
        println(io, "seed\tbest_epoch\tbest_val_mse\tmae_T\tpeak_mae")
        for r in results
            @printf(io, "%d\t%d\t%.6e\t%.6e\t%.6e\n",
                r.seed, r.best_epoch, Float64(r.best_val), r.mae_T, r.peak_mae)
        end
    end
    return summary_path
end

function plot_mae_curves(results_dir::AbstractString, grid::Vector{Float64},
        mae_matrix::Matrix{Float64})
    # Skip t/T = 0 where the initial-condition error is identically zero before log scaling.
    ts = grid[2:end]
    n_pts = length(ts)
    mean_curve = Vector{Float64}(undef, n_pts)
    q10_curve = Vector{Float64}(undef, n_pts)
    q90_curve = Vector{Float64}(undef, n_pts)
    for j in 1:n_pts
        col = @view mae_matrix[j + 1, :]
        mean_curve[j] = max(sum(col) / length(col), 1e-12)
        q10_curve[j] = max(quantile_linear(col, 0.1), 1e-12)
        q90_curve[j] = max(quantile_linear(col, 0.9), 1e-12)
    end

    fig = Figure(; size = (800, 500))
    ax = Axis(fig[1, 1];
        xlabel = L"t / T",
        ylabel = L"\mathrm{MAE}",
        yscale = log10,
        title = "GHNN pendulum test MAE ($(N_SEEDS) seeds)")
    band!(ax, ts, q10_curve, q90_curve; color = (:steelblue, 0.25),
        label = "Julia GHNN 10–90 %")
    lines!(ax, ts, mean_curve; color = :steelblue, linewidth = 2,
        label = "Julia GHNN mean")
    rangebars!(ax, [1.0], [THESIS_MAE_Q10], [THESIS_MAE_Q90];
        color = :darkorange, linewidth = 3, whiskerwidth = 12,
        label = "Thesis 10–90 % at t = T")
    scatter!(ax, [1.0], [THESIS_MAE_MEAN]; color = :darkorange, markersize = 10,
        label = "Thesis mean at t = T")
    xlims!(ax, 0.0, 1.05)
    Legend(fig[1, 2], ax)

    figure_path = joinpath(results_dir, "ghnn_pendulum_mae.png")
    save(figure_path, fig)
    return figure_path
end

function main(args::AbstractVector{<:AbstractString})
    dirs = parse_cli_dirs(args)
    ds = generate_pendulum_dataset(N_TRAJECTORIES)
    scalings = compute_scalings(ds.X_tr, ds.Y_tr)
    T = Float32
    X_tr = scale_states(T, ds.X_tr, scalings.pos_scaling, scalings.mom_scaling)
    Y_tr = scale_states(T, ds.Y_tr, scalings.pos_scaling, scalings.mom_scaling)
    X_val = scale_states(T, ds.X_val, scalings.pos_scaling, scalings.mom_scaling)
    Y_val = scale_states(T, ds.Y_val, scalings.pos_scaling, scalings.mom_scaling)

    arch = GeneralizedHamiltonianArchitecture(
        2; width = GHNN_WIDTH, nhidden = GHNN_NHIDDEN,
        n_integrators = GHNN_N_INTEGRATORS, activation = softplus)
    # Construct all networks sequentially: Symbolics code generation is not thread-safe.
    nns = [NeuralNetwork(arch, CPU(), T) for _ in 1:N_SEEDS]
    pcount = parameterlength(nns[1].model)
    pcount == EXPECTED_PARAM_COUNT ||
        error("expected $(EXPECTED_PARAM_COUNT) parameters, got $(pcount)")

    # Verify that the matrix forward pass used during training matches `nn(x)`.
    probe_x = X_tr[:, 1:min(16, size(X_tr, 2))]
    probe_nn = nns[1](probe_x)
    probe_mat = forward_matrix(make_layer_views(nns[1].params), probe_x)
    isapprox(probe_nn, probe_mat; rtol = T(1e-5), atol = T(1e-5)) ||
        error("matrix forward pass diverges from NeuralNetwork by " *
              "$(maximum(abs, probe_nn .- probe_mat))")

    train_infos = Vector{NamedTuple{(:best_val, :best_epoch), Tuple{T, Int}}}(
        undef, N_SEEDS)
    old_blas = BLAS.get_num_threads()
    if Threads.nthreads() > 1
        BLAS.set_num_threads(1)
    end
    try
        Threads.@threads for s in 1:N_SEEDS
            train_infos[s] = train_one_seed!(nns[s], X_tr, Y_tr, X_val, Y_val;
                seed = s, n_epochs = N_EPOCHS, batch_size = BATCH_SIZE,
                checkpoint_every = CHECKPOINT_EVERY)
        end
    finally
        BLAS.set_num_threads(old_blas)
    end

    # Evaluate test rollouts sequentially through `nn(x)` to avoid concurrent JIT compiles.
    grid = Vector{Float64}()
    mae_matrix = Matrix{Float64}(undef, 101, N_SEEDS)
    results = Vector{NamedTuple{
        (:seed, :best_epoch, :best_val, :mae_T, :peak_mae),
        Tuple{Int, Int, T, Float64, Float64}}}(undef, N_SEEDS)
    for s in 1:N_SEEDS
        grid, mae_curve = evaluate_test_mae(
            nns[s], ds, scalings.pos_scaling, scalings.mom_scaling)
        mae_matrix[:, s] = mae_curve
        results[s] = (seed = s, best_epoch = train_infos[s].best_epoch,
            best_val = train_infos[s].best_val, mae_T = mae_curve[end],
            peak_mae = maximum(mae_curve))
    end

    maes_T = [r.mae_T for r in results]
    peaks = [r.peak_mae for r in results]
    stats = (mean_T = sum(maes_T) / length(maes_T),
        q10_T = quantile_linear(maes_T, 0.1),
        median_T = quantile_linear(maes_T, 0.5),
        q90_T = quantile_linear(maes_T, 0.9),
        mean_peak = sum(peaks) / length(peaks),
        q10_peak = quantile_linear(peaks, 0.1),
        median_peak = quantile_linear(peaks, 0.5),
        q90_peak = quantile_linear(peaks, 0.9))

    @printf("GHNN pendulum (%d trajectories, %d seeds, %d epochs; ",
        N_TRAJECTORIES, N_SEEDS, N_EPOCHS)
    @printf("pos_scaling=%.3g, mom_scaling=%.3g)\n",
        scalings.pos_scaling, scalings.mom_scaling)
    for r in results
        @printf("  seed %2d: best_epoch=%4d  best_val_mse=%.3e  MAE(t=T)=%.6f  peak_MAE=%.6f\n",
            r.seed, r.best_epoch, Float64(r.best_val), r.mae_T, r.peak_mae)
    end
    @printf("Summary at t=T: mean=%.6f  q10=%.6f  median=%.6f  q90=%.6f",
        stats.mean_T, stats.q10_T, stats.median_T, stats.q90_T)
    @printf("  (thesis 10-90%%: [%.6f, %.6f])\n",
        THESIS_MAE_Q10, THESIS_MAE_Q90)
    @printf("Summary peak MAE: mean=%.6f  q10=%.6f  median=%.6f  q90=%.6f\n",
        stats.mean_peak, stats.q10_peak, stats.median_peak, stats.q90_peak)

    summary_path = write_summary(dirs.runs_dir, results, stats)
    figure_path = plot_mae_curves(dirs.results_dir, grid, mae_matrix)
    println("wrote ", summary_path)
    println("wrote ", figure_path)
    return stats
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
