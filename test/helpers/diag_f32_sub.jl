# [DEBUG-f32] The kernel check of `diag_f32.jl` in a fresh process. Not for merging.
# A launcher defines `label` and then includes this file.

using HamiltonianNeuralNetworks
using GeometricMachineLearning: NeuralNetwork, ParametricLoss
using AbstractNeuralNetworks: params
using LinearAlgebra: norm
import Random

include("parameter_leaves.jl")
include("diag_f32.jl")

Random.seed!(1234)
architecture = ForcedGeneralizedHamiltonianArchitecture(4;
    width = 2, nhidden = 1, n_forcing_layers = 1, forcing_type = :P,
    parameters = (m = 1.0, ω = 2.0))
nn = NeuralNetwork(architecture, Float32)
nn64 = NeuralNetwork(architecture, Float64)
foreach_parameter((a, b) -> (a .= b), params(nn64), params(nn))
pullback = SymbolicPullback(architecture, ParametricLoss())
μs = [(m = 1.0, ω = 2.0), (m = 2.0, ω = 3.0)]
input = rand(Float32, 4, 1, 2)
output = rand(Float32, 4, 1, 2)
xin = HamiltonianNeuralNetworks._sample_input(input, μs)
yout = HamiltonianNeuralNetworks._sample_columns(output)
diag_kernels(pullback.fun.gradient_function, xin, yout, params(nn), params(nn64);
    label, plain_first = endswith(label, "plain-first"), f64_first = endswith(label, "64-first"))
