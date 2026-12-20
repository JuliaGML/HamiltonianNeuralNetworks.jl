# [DEBUG-f32] Diagnostic probe of the Float32 forced pullback on CI. Not for merging.

const DIAG = "[DEBUG-f32]"

# Every `InPlaceBatchedFunction`-like object (one with a `kernel!` field) reachable from `x`.
function diag_batched_functions(x, found = Any[], depth = 0)
    depth > 8 && return found
    if hasproperty(x, :kernel!) && hasproperty(x, :equation_size)
        push!(found, x)
        return found
    end
    x isa Union{AbstractArray, Number, Symbol, String, Type, Module} && return found
    if x isa Union{Tuple, NamedTuple}
        foreach(v -> diag_batched_functions(v, found, depth + 1), x)
        return found
    end
    isstructtype(typeof(x)) || return found
    for name in fieldnames(typeof(x))
        isdefined(x, name) || continue
        diag_batched_functions(getfield(x, name), found, depth + 1)
    end
    found
end

function diag_maxrel(a, b)
    worst = 0.0
    foreach_parameter(a, b) do x, y
        iszero(norm(y)) && iszero(norm(x)) && return
        worst = max(worst, Float64(norm(Float64.(x) - Float64.(y)) / norm(Float64.(y))))
    end
    worst
end

function diag_forced(T, architecture, nn, pullback, input, output, μs)
    opts = Base.JLOptions()
    println(
        DIAG, " T=", T, " VERSION=", VERSION, " CPU=", Sys.CPU_NAME, " ARCH=", Sys.ARCH,
        " threads=", Threads.nthreads(), " check_bounds=", opts.check_bounds,
        " fast_math=", opts.fast_math, " opt_level=", opts.opt_level,
        " can_inline=", opts.can_inline)
    HNN = HamiltonianNeuralNetworks
    gf = pullback.fun.gradient_function
    xin = HNN._sample_input(input, μs)
    yout = HNN._sample_columns(output)
    ps = params(nn)
    println(DIAG, " eltype(xin)=", eltype(xin), " eltype(yout)=", eltype(yout),
        " typeof(gf)=", nameof(typeof(gf)))
    g = gf(xin, yout, ps)

    nn64 = NeuralNetwork(architecture, Float64)
    foreach_parameter((a, b) -> (a .= b), params(nn64), ps)
    g64 = gf(Float64.(xin), Float64.(yout), params(nn64))
    for (i, half) in enumerate((:q, :p))
        println(DIAG, " T=", T, " half=", half,
            " maxrel(gT vs g64)=", diag_maxrel(g[i], g64[i]))
        foreach_parameter(g[i], g64[i]) do a, b
            println(DIAG, "   leaf T=", a, " 64=", b)
        end
    end

    T === Float32 || return nothing
    diag_kernels(gf, xin, yout, ps, params(nn64); label = "in-test")

    # The same check in fresh processes, with other CPU targets, flags and compile orders.
    script = joinpath(@__DIR__, "diag_f32_sub.jl")
    project = Base.active_project()
    variants = [
        ("native", ``),
        ("native-plain-first", ``),
        ("native-64-first", ``),
        ("x86-64-v3", `-C x86-64-v3`),
        ("x86-64-v4", `-C x86-64-v4`),
        ("znver4", `-C znver4`),
        ("generic", `-C generic`),
        ("native-O1", `-O1`),
        ("native-checkbounds-yes", `--check-bounds=yes`)
    ]
    for (label, flags) in variants
        launcher = tempname() * ".jl"
        write(launcher, "label = $(repr(label))\ninclude($(repr(script)))\n")
        command = `$(Base.julia_cmd()) --startup-file=no $flags --project=$project $launcher`
        println(DIAG, " subprocess ", label, ": ", command)
        try
            run(command)
        catch e
            println(DIAG, " subprocess ", label, " failed: ", sprint(showerror, e))
        end
    end
    nothing
end

# Run each generated kernel of `gf` as a `RuntimeGeneratedFunction` and as an ordinary `eval`'d
# function in the element type of `ps`, and compare both with the kernel in Float64.
function diag_kernels(gf, xin, yout, ps, ps64; label, plain_first = false,
        f64_first = false, print_expression = false)
    for (j, f) in enumerate(diag_batched_functions(gf))
        SNN = parentmodule(typeof(f))
        kernel = f.kernel!
        RGF = parentmodule(typeof(kernel))
        expression = RGF.get_expression(kernel)
        text = string(Base.remove_linenums!(deepcopy(expression)))
        println(DIAG, " [", label, "] kernel ", j, " length=", length(text),
            " hash=", string(hash(text); base = 16))
        if print_expression
            println("::group::", DIAG, " kernel ", j, " expression")
            println(text)
            println("::endgroup::")
        end

        # The same expression as an ordinary function, compiled outside RuntimeGeneratedFunctions.
        plain = Core.eval(SNN, expression)
        outT = SNN.promoted_eltype(xin, yout, ps)
        o1 = SNN.allocate_batch_output(outT, f.equation_size, size(xin, 2), f.reduction)
        o2 = SNN.allocate_batch_output(outT, f.equation_size, size(xin, 2), f.reduction)
        o3 = SNN.allocate_batch_output(Float64, f.equation_size, size(xin, 2), f.reduction)
        x64, y64 = Float64.(xin), Float64.(yout)
        f64_first && kernel(similar(o3), x64, y64, ps64, first(axes(xin, 2)))
        for k in axes(xin, 2)
            if plain_first
                Base.invokelatest(plain, o2, xin, yout, ps, k)
                kernel(o1, xin, yout, ps, k)
            else
                kernel(o1, xin, yout, ps, k)
                Base.invokelatest(plain, o2, xin, yout, ps, k)
            end
            kernel(o3, x64, y64, ps64, k)
        end
        r(a, b) = norm(Float64.(vec(a)) - Float64.(vec(b))) / norm(Float64.(vec(b)))
        println(DIAG, " [", label, "] kernel ", j, " CPU=", Sys.CPU_NAME,
            " cpu_target=", unsafe_string(Base.JLOptions().cpu_target),
            " outT=", outT, " rel(rgf vs 64)=", r(o1, o3), " rel(plain vs 64)=", r(o2, o3),
            " rel(rgf vs plain)=", r(o1, o2))
    end
    nothing
end
