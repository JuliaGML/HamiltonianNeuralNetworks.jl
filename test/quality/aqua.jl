using Aqua
using HamiltonianNeuralNetworks
using Test

# Aqua's package-level checks, all eight, with an enclosing testset: `Aqua.test_all` adds none, so
# without it the first failing check would end the file and hide the others.
@testset "Aqua" begin
    Aqua.test_all(HamiltonianNeuralNetworks)
end
