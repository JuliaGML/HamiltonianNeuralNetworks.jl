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
    for (j, f) in enumerate(diag_batched_functions(gf))
        SNN = parentmodule(typeof(f))
        kernel = f.kernel!
        RGF = parentmodule(typeof(kernel))
        expression = RGF.get_expression(kernel)
        text = string(Base.remove_linenums!(deepcopy(expression)))
        println(DIAG, " kernel ", j, " module=", RGF, " length=", length(text),
            " hash=", string(hash(text); base = 16))
        println("::group::", DIAG, " kernel ", j, " expression")
        println(text)
        println("::endgroup::")

        # The same expression as an ordinary function, compiled outside RuntimeGeneratedFunctions.
        plain = Core.eval(SNN, expression)
        outT = SNN.promoted_eltype(xin, yout, ps)
        o1 = SNN.allocate_batch_output(outT, f.equation_size, size(xin, 2), f.reduction)
        o2 = SNN.allocate_batch_output(outT, f.equation_size, size(xin, 2), f.reduction)
        o3 = SNN.allocate_batch_output(Float64, f.equation_size, size(xin, 2), f.reduction)
        ps64 = params(nn64)
        for k in axes(xin, 2)
            kernel(o1, xin, yout, ps, k)
            Base.invokelatest(plain, o2, xin, yout, ps, k)
            kernel(o3, Float64.(xin), Float64.(yout), ps64, k)
        end
        r(a, b) = norm(Float64.(vec(a)) - Float64.(vec(b))) / norm(Float64.(vec(b)))
        println(DIAG, " kernel ", j, " outT=", outT,
            " rel(rgf vs 64)=", r(o1, o3), " rel(plain vs 64)=", r(o2, o3),
            " rel(rgf vs plain)=", r(o1, o2))
    end
    nothing
end
