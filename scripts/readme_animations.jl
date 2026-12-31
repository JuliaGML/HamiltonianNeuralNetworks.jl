#!/usr/bin/env julia
# Generate dark- and light-mode README animations for HamiltonianNeuralNetworks.jl:
# StandardHamiltonianArchitecture trained with HNNLoss on the nonlinear pendulum
# compared against an unconstrained MLP baseline on the same phase-space rollout.
#
# Usage:
#   julia --project=scripts scripts/readme_animations.jl --results-dir results
#   julia --project=scripts scripts/readme_animations.jl --results-dir results --keyframes-only

using CairoMakie
using GeometricIntegrators
using GeometricMachineLearning: Adam, Batch, CPU, DataLoader, Dense, NeuralNetwork,
                                TrainingOptimizer, train!
using HamiltonianNeuralNetworks
using LinearAlgebra
using Random

const IMG2WEBP = something(Sys.which("img2webp"), "/opt/homebrew/bin/img2webp")

struct ThemeSpec
    name::String
    bg::String
    panel::String
    border::String
    grid::String
    text::String
    subtext::String
    geo::String
    std::String
    ref::String
end

const DARK_THEME = ThemeSpec(
    "dark",
    "#0D1117",
    "#131922",
    "#2A3546",
    "#1E293B",
    "#E6EDF3",
    "#94A2B6",
    "#38BDF8",
    "#FB923C",
    "#E6EDF3"
)

const LIGHT_THEME = ThemeSpec(
    "light",
    "#FFFFFF",
    "#F8FAFC",
    "#D8E0E9",
    "#E5EBF2",
    "#0F172A",
    "#54647B",
    "#0284C7",
    "#EA580C",
    "#334155"
)

function parse_args(args)
    results_dir = nothing
    keyframes_only = false
    i = 1
    while i <= length(args)
        if args[i] == "--results-dir" && i < length(args)
            results_dir = args[i + 1]
            i += 2
        elseif startswith(args[i], "--results-dir=")
            results_dir = split(args[i], "="; limit = 2)[2]
            i += 1
        elseif args[i] == "--keyframes-only"
            keyframes_only = true
            i += 1
        else
            error("Unknown argument: $(args[i])")
        end
    end
    results_dir === nothing &&
        error("Pass --results-dir <dir> to specify the output directory.")
    return (; results_dir, keyframes_only)
end

function style_axis!(ax, th::ThemeSpec)
    ax.backgroundcolor = th.panel
    ax.xgridcolor = th.grid
    ax.ygridcolor = th.grid
    ax.xgridwidth = 0.8
    ax.ygridwidth = 0.8
    ax.topspinecolor = th.border
    ax.bottomspinecolor = th.border
    ax.leftspinecolor = th.border
    ax.rightspinecolor = th.border
    ax.topspinevisible = true
    ax.rightspinevisible = true
    ax.xtickcolor = th.border
    ax.ytickcolor = th.border
    ax.xticklabelcolor = th.subtext
    ax.yticklabelcolor = th.subtext
    ax.xlabelcolor = th.text
    ax.ylabelcolor = th.text
    ax.titlecolor = th.text
    ax.titlesize = 13.5
    ax.xlabelsize = 12
    ax.ylabelsize = 12
    ax.xticklabelsize = 10.5
    ax.yticklabelsize = 10.5
    return ax
end

function build_header!(
        fig, th::ThemeSpec, title_str, subtitle_str, leg_entries, labels, counter_obs)
    header = fig[1, 1:2] = GridLayout()

    left = header[1, 1] = GridLayout()
    Label(
        left[1, 1], title_str;
        color = th.text, fontsize = 18.5, font = :bold, halign = :left, tellwidth = false
    )
    Label(
        left[2, 1], subtitle_str;
        color = th.subtext, fontsize = 11.5, halign = :left, tellwidth = false
    )
    rowgap!(left, 2)

    right = header[1, 2] = GridLayout()
    Legend(
        right[1, 1], leg_entries, labels;
        orientation = :horizontal, framevisible = false,
        labelcolor = th.text, labelsize = 11.5,
        patchsize = (20, 10), colgap = 12, halign = :right, tellwidth = false
    )
    Label(
        right[2, 1], counter_obs;
        color = th.subtext, fontsize = 11.5, halign = :right, tellwidth = false
    )
    rowgap!(right, 2)
    colsize!(header, 1, Relative(0.56))
    colsize!(header, 2, Relative(0.44))
    return header
end

function encode_webp(frames::Vector{String}, outpath::String, fps::Int)
    ms = round(Int, 1000 / fps)
    cmd_args = String["-loop", "0"]
    for (idx, f) in enumerate(frames)
        d = idx == length(frames) ? 1200 : ms
        push!(cmd_args, "-d", string(d), "-mixed", "-q", "82", "-m", "4", f)
    end
    push!(cmd_args, "-o", outpath)
    run(`$IMG2WEBP $cmd_args`)
    return outpath
end

# Exact nonlinear pendulum Hamiltonian and vector field
H_true(q, p) = 0.5 * p^2 + (1.0 - cos(q))
vf_true(z) = [z[2], -sin(z[1])]

# Simple 2-hidden-layer unconstrained MLP for vector-field regression (baseline)
function init_mlp(rng, h = 16)
    s1 = sqrt(2.0 / 2)
    s2 = sqrt(2.0 / h)
    return (
        W1 = s1 * randn(rng, h, 2), b1 = zeros(h),
        W2 = s2 * randn(rng, h, h), b2 = zeros(h),
        W3 = s2 * randn(rng, 2, h), b3 = zeros(2)
    )
end

function mlp_forward(p, X)
    A1 = tanh.(p.W1 * X .+ p.b1)
    A2 = tanh.(p.W2 * A1 .+ p.b2)
    return p.W3 * A2 .+ p.b3
end

function train_mlp_vf(X, Y; epochs = 800, lr = 8e-3, seed = 7)
    rng = Xoshiro(seed)
    p = init_mlp(rng, 16)
    # Adam moments
    m = map(zero, p)
    v = map(zero, p)
    β1, β2, ϵ = 0.9, 0.999, 1e-8
    N = size(X, 2)
    losses = Float64[]

    for ep in 1:epochs
        Z1 = p.W1 * X .+ p.b1
        A1 = tanh.(Z1)
        Z2 = p.W2 * A1 .+ p.b2
        A2 = tanh.(Z2)
        Yhat = p.W3 * A2 .+ p.b3

        E = Yhat .- Y
        push!(losses, sum(abs2, E) / N)

        dY = (2.0 / N) .* E
        gW3 = dY * A2'
        gb3 = vec(sum(dY; dims = 2))
        dA2 = p.W3' * dY
        dZ2 = dA2 .* (1.0 .- A2 .^ 2)
        gW2 = dZ2 * A1'
        gb2 = vec(sum(dZ2; dims = 2))
        dA1 = p.W2' * dZ2
        dZ1 = dA1 .* (1.0 .- A1 .^ 2)
        gW1 = dZ1 * X'
        gb1 = vec(sum(dZ1; dims = 2))

        gs = (W1 = gW1, b1 = gb1, W2 = gW2, b2 = gb2, W3 = gW3, b3 = gb3)
        for k in keys(p)
            mk = m[k]
            vk = v[k]
            pk = p[k]
            gk = gs[k]
            @. mk = β1 * mk + (1 - β1) * gk
            @. vk = β2 * vk + (1 - β2) * gk^2
            m̂ = mk ./ (1 - β1^ep)
            v̂ = vk ./ (1 - β2^ep)
            @. pk -= lr * m̂ / (sqrt(v̂) + ϵ)
        end
    end
    return p, losses
end

function rk4_rollout(f, z0::Vector{Float64}, Δt::Float64, nsteps::Int)
    Z = zeros(2, nsteps + 1)
    Z[:, 1] .= z0
    for k in 1:nsteps
        z = Z[:, k]
        k1 = f(z)
        k2 = f(z .+ 0.5 * Δt .* k1)
        k3 = f(z .+ 0.5 * Δt .* k2)
        k4 = f(z .+ Δt .* k3)
        Z[:, k + 1] .= z .+ (Δt / 6.0) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    return Z
end

function compute_hnn_data()
    Random.seed!(2026)

    # Noisy phase-space vector field training set (realistic data where MLP breaks symmetry)
    rng = Xoshiro(2026)
    grid = range(-1.6, 1.6; length = 11)
    pts = [[q, p] for q in grid for p in grid]
    X = reduce(hcat, pts)
    Y_clean = reduce(hcat, vf_true.(pts))
    Y = Y_clean .+ 0.08 .* randn(rng, size(Y_clean))

    # 1. Train StandardHamiltonianArchitecture with HNNLoss
    arch = StandardHamiltonianArchitecture(2, 6, 2)
    nn = NeuralNetwork(arch, CPU(), Float64)
    dl = DataLoader(X, Y; suppress_info = true)
    opt = TrainingOptimizer(nn.params; algorithm = Adam(), linesearch = 5e-3)
    nepochs = 600
    hnn_loss = train!(
        nn, opt, dl, Batch(16), nepochs; loss = HNNLoss(arch), show_progress = false)

    # 2. Train unconstrained MLP on the exact same noisy dataset
    mlp_p, mlp_loss = train_mlp_vf(X, Y; epochs = nepochs, lr = 8e-3, seed = 2026)

    # Rollout from initial condition z₀ = [1.25, 0.0] over long horizon
    z₀ = [1.25, 0.0]
    Δt = 0.05
    nsteps = 600
    ts = collect(0:nsteps) .* Δt

    # Exact pendulum trajectory
    Z_true = rk4_rollout(vf_true, z₀, Δt, nsteps)

    # Learned HNN vector field: J ∇H_θ(q, p) = (∂H_θ/∂p, -∂H_θ/∂q)
    ε = 1e-6
    function vf_hnn(z)
        q, p = z[1], z[2]
        dHdq = (only(nn([q + ε, p])) - only(nn([q - ε, p]))) / (2ε)
        dHdp = (only(nn([q, p + ε])) - only(nn([q, p - ε]))) / (2ε)
        return [dHdp, -dHdq]
    end

    # Symplectic midpoint rollout of learned HNN via fixed-point iteration
    function midpoint_rollout(f, z0, Δt, nsteps)
        Z = zeros(2, nsteps + 1)
        Z[:, 1] .= z0
        for k in 1:nsteps
            z = Z[:, k]
            zn = z .+ Δt .* f(z)
            for _ in 1:8
                zn = z .+ Δt .* f(0.5 .* (z .+ zn))
            end
            Z[:, k + 1] .= zn
        end
        return Z
    end

    Z_hnn = midpoint_rollout(vf_hnn, z₀, Δt, nsteps)
    Z_mlp = rk4_rollout(z -> vec(mlp_forward(mlp_p, reshape(z, 2, 1))), z₀, Δt, nsteps)

    H0 = H_true(z₀[1], z₀[2])
    err_hnn = [max(abs(H_true(Z_hnn[1, k], Z_hnn[2, k]) - H0), 1e-6)
               for k in 1:(nsteps + 1)]
    err_mlp = [max(abs(H_true(Z_mlp[1, k], Z_mlp[2, k]) - H0), 1e-6)
               for k in 1:(nsteps + 1)]

    # Learned Hamiltonian contour grid (shifted so H_θ(0, 0) = 0)
    qg = collect(range(-1.85, 1.85; length = 60))
    pg = collect(range(-1.85, 1.85; length = 60))
    H0_nn = only(nn([0.0, 0.0]))
    H_grid = [only(nn([q, p])) - H0_nn for q in qg, p in pg]

    return (;
        ts, Z_true, Z_hnn, Z_mlp, err_hnn, err_mlp,
        hnn_loss = collect(Float64, hnn_loss),
        mlp_loss, qg, pg, H_grid, nepochs
    )
end

function render_hnn(data, th::ThemeSpec, outdir::String; keyframes_only::Bool)
    n_total = length(data.ts)
    frame_indices = unique(round.(Int, range(1, n_total; length = 180)))
    n_frames = length(frame_indices)

    k_obs = Observable(1)
    counter_obs = @lift("t = $(round(data.ts[frame_indices[$k_obs]]; digits = 1)) / $(Int(data.ts[end]))")

    fig = Figure(size = (960, 490), backgroundcolor = th.bg, figure_padding = (
        18, 22, 16, 16))
    leg_entries = [
        [LineElement(color = (th.ref, 0.72), linewidth = 1.8, linestyle = :dash)],
        [LineElement(color = th.geo, linewidth = 3.0)],
        [LineElement(color = th.std, linewidth = 2.6)]
    ]
    build_header!(
        fig, th,
        "Hamiltonian Neural Network on Noisy Pendulum",
        "StandardHamiltonianArchitecture (HNNLoss) vs. unconstrained MLP • noisy 11×11 grid (σ = 0.08)",
        leg_entries,
        ["Exact orbit", "HNN", "MLP baseline"],
        counter_obs
    )

    body = fig[2, 1:2] = GridLayout()
    colgap!(body, 22)
    rowgap!(fig.layout, 10)

    # Left panel: Learned Hamiltonian contours + phase-space rollouts
    ax_phase = Axis(
        body[1, 1];
        title = "Learned Hθ(q, p) Level Sets & Phase Rollout",
        xlabel = "Angle q",
        ylabel = "Momentum p",
        aspect = DataAspect()
    )
    style_axis!(ax_phase, th)
    xlims!(ax_phase, -1.85, 1.85)
    ylims!(ax_phase, -1.85, 1.85)

    contour!(
        ax_phase, data.qg, data.pg, data.H_grid;
        levels = 12,
        color = (th.geo, th.name == "dark" ? 0.25 : 0.22),
        linewidth = 1.0
    )

    lines!(
        ax_phase, data.Z_true[1, :], data.Z_true[2, :];
        color = (th.ref, 0.65), linestyle = :dash, linewidth = 1.7
    )
    lines!(
        ax_phase,
        @lift(data.Z_mlp[1, 1:frame_indices[$k_obs]]),
        @lift(data.Z_mlp[2, 1:frame_indices[$k_obs]]);
        color = (th.std, 0.88), linewidth = 2.1
    )
    lines!(
        ax_phase,
        @lift(data.Z_hnn[1, 1:frame_indices[$k_obs]]),
        @lift(data.Z_hnn[2, 1:frame_indices[$k_obs]]);
        color = th.geo, linewidth = 2.5
    )

    scatter!(
        ax_phase,
        @lift([data.Z_mlp[1, frame_indices[$k_obs]]]),
        @lift([data.Z_mlp[2, frame_indices[$k_obs]]]);
        color = th.std, markersize = 10, strokecolor = th.bg, strokewidth = 1.2
    )
    scatter!(
        ax_phase,
        @lift([data.Z_hnn[1, frame_indices[$k_obs]]]),
        @lift([data.Z_hnn[2, frame_indices[$k_obs]]]);
        color = th.geo, markersize = 10, strokecolor = th.bg, strokewidth = 1.2
    )

    # Right column: True energy drift (top) + Training loss (bottom)
    right_col = body[1, 2] = GridLayout()
    rowgap!(right_col, 16)

    ax_err = Axis(
        right_col[1, 1];
        title = "True Energy Drift Along Rollout  |H(q, p) − H₀|",
        xlabel = "Time t",
        ylabel = "|ΔH(t)|",
        yscale = log10
    )
    style_axis!(ax_err, th)
    xlims!(ax_err, 0.0, data.ts[end])
    emax = max(maximum(data.err_mlp), maximum(data.err_hnn), 0.2)
    ylims!(ax_err, 5e-4, 10.0^ceil(log10(emax) + 0.35))

    lines!(
        ax_err,
        @lift(data.ts[1:frame_indices[$k_obs]]),
        @lift(data.err_mlp[1:frame_indices[$k_obs]]);
        color = th.std, linewidth = 2.2
    )
    lines!(
        ax_err,
        @lift(data.ts[1:frame_indices[$k_obs]]),
        @lift(data.err_hnn[1:frame_indices[$k_obs]]);
        color = th.geo, linewidth = 2.4
    )
    scatter!(
        ax_err,
        @lift([data.ts[frame_indices[$k_obs]]]),
        @lift([data.err_mlp[frame_indices[$k_obs]]]);
        color = th.std, markersize = 7.5, strokecolor = th.bg, strokewidth = 1.1
    )
    scatter!(
        ax_err,
        @lift([data.ts[frame_indices[$k_obs]]]),
        @lift([data.err_hnn[frame_indices[$k_obs]]]);
        color = th.geo, markersize = 7.5, strokecolor = th.bg, strokewidth = 1.1
    )

    ax_loss = Axis(
        right_col[2, 1];
        title = "Training Loss (Vector-Field MSE)",
        xlabel = "Epoch",
        ylabel = "Loss",
        yscale = log10
    )
    style_axis!(ax_loss, th)
    eps_x = collect(1:data.nepochs)
    lines!(
        ax_loss, eps_x, max.(data.mlp_loss, 1e-6); color = (th.std, 0.85), linewidth = 1.8)
    lines!(ax_loss, eps_x, max.(data.hnn_loss, 1e-6); color = th.geo, linewidth = 2.0)
    xlims!(ax_loss, 1, data.nepochs)

    colsize!(body, 1, Relative(0.49))
    colsize!(body, 2, Relative(0.51))
    rowsize!(right_col, 1, Relative(0.60))
    rowsize!(right_col, 2, Relative(0.40))

    mkpath(outdir)
    if keyframes_only
        k_obs[] = n_frames
        out = joinpath(outdir, "hnn_pendulum_$(th.name)_keyframe.png")
        save(out, fig; px_per_unit = 1.5)
        return out
    end

    frame_dir = mktempdir()
    frame_paths = String[]
    for k in 1:n_frames
        k_obs[] = k
        fp = joinpath(frame_dir, "frame_$(lpad(k, 4, '0')).png")
        save(fp, fig; px_per_unit = 1.25)
        push!(frame_paths, fp)
    end
    out = joinpath(outdir, "hnn_pendulum_$(th.name).webp")
    encode_webp(frame_paths, out, 22)
    rm(frame_dir; recursive = true, force = true)
    return out
end

function main(args = ARGS)
    opts = parse_args(args)
    data = compute_hnn_data()
    for th in (DARK_THEME, LIGHT_THEME)
        out = render_hnn(data, th, opts.results_dir; keyframes_only = opts.keyframes_only)
        println("Wrote ", out, " (", round(filesize(out) / 1024; digits = 1), " KiB)")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
