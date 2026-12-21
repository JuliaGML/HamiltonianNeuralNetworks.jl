using ExplicitImports
using HamiltonianNeuralNetworks

# Names reached in dependencies that those dependencies do not declare public.
const NON_PUBLIC_IMPORTS = (
    :AbstractExplicitLayer,  # AbstractNeuralNetworks
    :Architecture,           # AbstractNeuralNetworks
    :derivative             # SymbolicNeuralNetworks
)

const NON_PUBLIC_QUALIFIED = (
    :Initializer,                  # AbstractNeuralNetworks
    :dim,                          # AbstractNeuralNetworks
    :Callable,                     # Base
    :Jacobian,                     # SymbolicNeuralNetworks
    :LayerwiseGradientFunction,    # SymbolicNeuralNetworks
    :carried_variables,            # SymbolicNeuralNetworks
    :loss_expression,              # SymbolicNeuralNetworks
    :scalar_expressions,           # SymbolicNeuralNetworks
    :seam_arguments,               # SymbolicNeuralNetworks
    :seam_value,                   # SymbolicNeuralNetworks
    :state_expressions,            # SymbolicNeuralNetworks
    :symbolic_derivative,          # SymbolicNeuralNetworks
    :symbolic_differentials,       # SymbolicNeuralNetworks
    :symbolic_parameter_gradient,  # SymbolicNeuralNetworks
    :variables                    # Symbolics
)

test_explicit_imports(HamiltonianNeuralNetworks;
    all_explicit_imports_are_public = (; ignore = NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = NON_PUBLIC_QUALIFIED))
