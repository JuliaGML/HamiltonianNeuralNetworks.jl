"""Generate the PyTorch forward-pass reference fixture for GeneralizedHamiltonianArchitecture.

Loads the PyTorch symplectic-Euler Hamiltonian modules from the reference repositories of
Philipp Horn (2026), Structure-Preserving Neural Networks for Hamiltonian Systems
(AELITTEN/GHNN and AELITTEN/PGHNN), and the published pendulum weights
(AELITTEN/NeuralNets_GHNN), evaluates all three benchmark models in Float64, and writes their
weights, test inputs, and reference outputs to a TOML fixture consumed by Julia tests.

Usage:
    python scripts/utilities/generate_thesis_pytorch_fixture.py \\
        --ghnn-repo /path/to/GHNN \\
        --pghnn-repo /path/to/PGHNN \\
        --nn1-json /path/to/m025T_pendulum/GHNN/nn_1/nn.json \\
        --neuralnets-commit 7669c77f6f45b6f09c55be11345e2d49cc7261c2 \\
        --output test/fixtures/thesis_pytorch_forward_pass.toml
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

# Non-zero phase-space inputs (q, p) with |q|, |p| in [0.1, 2.5].
GHNN_INPUTS: tuple[tuple[float, float], ...] = (
    (0.35, -0.82),
    (-1.15, 0.45),
    (1.72, 1.34),
    (-2.18, -1.65),
    (0.64, 2.31),
)

# Same phase-space domain with pendulum lengths l in [0.5, 1.5].
# The last sample repeats the first (q, p) at a different l so tests can check parameter dependence
# at fixed state.
PGHNN_INPUTS: tuple[tuple[float, float], ...] = (
    (0.35, -0.82),
    (-1.15, 0.45),
    (1.72, 1.34),
    (-2.18, -1.65),
    (0.64, 2.31),
    (0.35, -0.82),
)

PGHNN_PARAMETERS: tuple[tuple[float], ...] = (
    (0.55,),
    (0.78,),
    (1.05,),
    (1.27,),
    (1.48,),
    (1.45,),
)


@dataclass(frozen=True)
class GeneratorConfig:
    """Validated CLI arguments for fixture generation."""

    ghnn_repo: Path
    pghnn_repo: Path
    nn1_json: Path
    neuralnets_commit: str
    output: Path


@dataclass(frozen=True)
class IntegratorWeights:
    """Raw PyTorch weights for one symplectic-Euler Hamiltonian integrator.

    K matrices keep PyTorch's (dim_in, dim_out) shape; the Julia test applies the transposition
    and output-sign mapping (W_J = K_PT', b_J = b_PT, W_out_J = -a_PT').
    """

    k_p: tuple[list[list[float]], ...]
    b_p: tuple[list[float], ...]
    a_p: list[float]
    k_q: tuple[list[list[float]], ...]
    b_q: tuple[list[float], ...]
    a_q: list[float]


@dataclass(frozen=True)
class ModelFixture:
    """Complete fixture record for one benchmark model."""

    name: str
    description: str
    dim: int
    width: int
    nhidden: int
    n_integrators: int
    n_parameters: int
    activation: str
    seed: int | None
    inputs: list[list[float]]
    parameters: list[list[float]] | None
    outputs: list[list[float]]
    integrators: tuple[IntegratorWeights, ...]


def parse_args(argv: list[str] | None = None) -> GeneratorConfig:
    """Parse and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate the TOML forward-pass reference fixture from AELITTEN/GHNN, "
            "AELITTEN/PGHNN, and AELITTEN/NeuralNets_GHNN."
        )
    )
    parser.add_argument(
        "--ghnn-repo",
        type=Path,
        required=True,
        help="Path to a local checkout of AELITTEN/GHNN.",
    )
    parser.add_argument(
        "--pghnn-repo",
        type=Path,
        required=True,
        help="Path to a local checkout of AELITTEN/PGHNN.",
    )
    parser.add_argument(
        "--nn1-json",
        type=Path,
        required=True,
        help="Path to m025T_pendulum/GHNN/nn_1/nn.json from AELITTEN/NeuralNets_GHNN.",
    )
    parser.add_argument(
        "--neuralnets-commit",
        type=str,
        required=True,
        help="Commit SHA of AELITTEN/NeuralNets_GHNN providing nn1-json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for the generated TOML fixture.",
    )
    args = parser.parse_args(argv)
    return GeneratorConfig(
        ghnn_repo=args.ghnn_repo,
        pghnn_repo=args.pghnn_repo,
        nn1_json=args.nn1_json,
        neuralnets_commit=args.neuralnets_commit.strip(),
        output=args.output,
    )


def git_head_sha(repo: Path) -> str:
    """Return the full HEAD commit SHA of a local git checkout."""
    env = dict(os.environ)
    for var in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR"):
        env.pop(var, None)
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    completed = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    return completed.stdout.strip()


def load_module_from_path(module_name: str, file_path: Path) -> ModuleType:
    """Load a standalone Python module file without importing its parent package."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Expected module file does not exist: {file_path}")
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def tensor_to_matrix(tensor: torch.Tensor) -> list[list[float]]:
    """Convert a 2D float64 tensor to a nested Python list of finite floats."""
    if tensor.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tuple(tensor.shape)}")
    values = [[float(v) for v in row] for row in tensor.detach().cpu().tolist()]
    for row in values:
        for v in row:
            if not math.isfinite(v):
                raise ValueError(f"Non-finite matrix entry: {v}")
    return values


def tensor_to_vector(tensor: torch.Tensor) -> list[float]:
    """Convert a 1D float64 tensor to a Python list of finite floats."""
    if tensor.ndim != 1:
        raise ValueError(f"Expected 1D tensor, got shape {tuple(tensor.shape)}")
    values = [float(v) for v in tensor.detach().cpu().tolist()]
    for v in values:
        if not math.isfinite(v):
            raise ValueError(f"Non-finite vector entry: {v}")
    return values


def build_ghnn_pendulum_nn1(ghnn_pt: ModuleType, nn1_json: Path) -> ModelFixture:
    """Load published pendulum GHNN nn_1 in Float64 and evaluate reference outputs."""
    with nn1_json.open("r", encoding="utf-8") as handle:
        nn_dict: dict[str, Any] = json.load(handle)

    settings = nn_dict["_parsed_settings"]
    if nn_dict.get("nn_type") != "GHNN":
        raise ValueError(f"Expected nn_type 'GHNN', got {nn_dict.get('nn_type')!r}")
    if settings["l_hamilt"] != 5:
        raise ValueError(f"Expected l_hamilt == 5, got {settings['l_hamilt']}")
    if settings["layer"] != [2, 2, 2, 2, 2]:
        raise ValueError(f"Expected 2-hidden-layer modules, got {settings['layer']}")
    if settings["neurons"] != [25, 25, 25, 25, 25]:
        raise ValueError(f"Expected width 25, got {settings['neurons']}")
    if settings["activations"] != ["sigmoid"] * 5:
        raise ValueError(f"Expected sigmoid activations, got {settings['activations']}")
    if settings["integrators"] != ["symp_euler"] * 5:
        raise ValueError(
            f"Expected symp_euler integrators, got {settings['integrators']}"
        )

    dim = len(settings["feature_names"]) // 2
    if dim != 1:
        raise ValueError(f"Expected dim == 1 (2d == 2), got {dim}")

    modules: list[torch.nn.Module] = []
    integrators: list[IntegratorWeights] = []
    weight_dict = nn_dict["weights"]

    for idx in range(settings["l_hamilt"]):
        mod = ghnn_pt.Double_SE_HamiltonModule(
            dim, settings["neurons"][idx], settings["activations"][idx]
        )
        raw_tensors = weight_dict[f"hamilton_{idx + 1}"]
        param_names = list(mod.params.keys())
        if len(raw_tensors) != len(param_names):
            raise ValueError(
                f"hamilton_{idx + 1} has {len(raw_tensors)} tensors, expected {len(param_names)}"
            )
        # Load via float32 then promote to float64, matching NNet.load_from_json followed by
        # model.double(), so PyTorch and Julia share bit-identical Float64 weights.
        for name, raw in zip(param_names, raw_tensors, strict=True):
            tensor = torch.tensor(raw, dtype=torch.float32).double()
            mod.params[name] = torch.nn.Parameter(tensor, requires_grad=False)
        mod.double()
        mod.eval()
        modules.append(mod)
        integrators.append(
            IntegratorWeights(
                k_p=(
                    tensor_to_matrix(mod.params["K1_p"]),
                    tensor_to_matrix(mod.params["K2_p"]),
                ),
                b_p=(
                    tensor_to_vector(mod.params["b1_p"]),
                    tensor_to_vector(mod.params["b2_p"]),
                ),
                a_p=tensor_to_vector(mod.params["a_p"]),
                k_q=(
                    tensor_to_matrix(mod.params["K1_q"]),
                    tensor_to_matrix(mod.params["K2_q"]),
                ),
                b_q=(
                    tensor_to_vector(mod.params["b1_q"]),
                    tensor_to_vector(mod.params["b2_q"]),
                ),
                a_q=tensor_to_vector(mod.params["a_q"]),
            )
        )

    inputs_tensor = torch.tensor(GHNN_INPUTS, dtype=torch.float64)
    with torch.no_grad():
        slot1, slot2 = inputs_tensor[..., :dim], inputs_tensor[..., dim:]
        for mod in modules:
            slot1, slot2 = mod([slot1, slot2])
        outputs_tensor = torch.cat([slot1, slot2], dim=-1)

    return ModelFixture(
        name="ghnn_pendulum_nn1",
        description=(
            "Published pendulum GHNN nn_1 from AELITTEN/NeuralNets_GHNN "
            "(m025T_pendulum/GHNN/nn_1/nn.json), evaluated with AELITTEN/GHNN "
            "Double_SE_HamiltonModule in Float64."
        ),
        dim=2 * dim,
        width=25,
        nhidden=1,
        n_integrators=5,
        n_parameters=0,
        activation="sigmoid",
        seed=None,
        inputs=[list(row) for row in GHNN_INPUTS],
        parameters=None,
        outputs=tensor_to_matrix(outputs_tensor),
        integrators=tuple(integrators),
    )


def build_pghnn_5x2x25(pghnn_pt: ModuleType) -> ModelFixture:
    """Build seeded 5x2x25 PGHNN in Float64 with non-zero biases and evaluate outputs."""
    seed = 20260502
    generator = torch.Generator(device="cpu").manual_seed(seed)
    dim = 1
    num_par = 1
    width = 25
    n_integrators = 5

    modules: list[torch.nn.Module] = []
    integrators: list[IntegratorWeights] = []

    for _ in range(n_integrators):
        mod = pghnn_pt.P_Double_SE_HamiltonModule(dim, num_par, width, "sigmoid")
        mod.double()
        scales = {
            "K1_p": 0.30,
            "K2_p": 0.20,
            "b1_p": 0.30,
            "b2_p": 0.30,
            "a_p": 0.20,
            "K1_q": 0.30,
            "K2_q": 0.20,
            "b1_q": 0.30,
            "b2_q": 0.30,
            "a_q": 0.20,
        }
        for name, scale in scales.items():
            shape = tuple(mod.params[name].shape)
            values = (
                torch.randn(shape, generator=generator, dtype=torch.float64) * scale
            )
            mod.params[name] = torch.nn.Parameter(values, requires_grad=False)
        mod.eval()
        modules.append(mod)
        integrators.append(
            IntegratorWeights(
                k_p=(
                    tensor_to_matrix(mod.params["K1_p"]),
                    tensor_to_matrix(mod.params["K2_p"]),
                ),
                b_p=(
                    tensor_to_vector(mod.params["b1_p"]),
                    tensor_to_vector(mod.params["b2_p"]),
                ),
                a_p=tensor_to_vector(mod.params["a_p"]),
                k_q=(
                    tensor_to_matrix(mod.params["K1_q"]),
                    tensor_to_matrix(mod.params["K2_q"]),
                ),
                b_q=(
                    tensor_to_vector(mod.params["b1_q"]),
                    tensor_to_vector(mod.params["b2_q"]),
                ),
                a_q=tensor_to_vector(mod.params["a_q"]),
            )
        )

    inputs_tensor = torch.tensor(PGHNN_INPUTS, dtype=torch.float64)
    params_tensor = torch.tensor(PGHNN_PARAMETERS, dtype=torch.float64)
    with torch.no_grad():
        slot1, slot2 = inputs_tensor[..., :dim], inputs_tensor[..., dim:]
        for mod in modules:
            slot1, slot2 = mod([slot1, slot2, params_tensor])
        outputs_tensor = torch.cat([slot1, slot2], dim=-1)

    return ModelFixture(
        name="pghnn_pendulum_5x2x25",
        description=(
            "Seeded 5x2x25 PGHNN (5 Hamiltonians, 2 hidden layers of width 25, |mu| = 1) "
            "with non-zero biases, evaluated with AELITTEN/PGHNN "
            "P_Double_SE_HamiltonModule in Float64."
        ),
        dim=2 * dim,
        width=width,
        nhidden=1,
        n_integrators=n_integrators,
        n_parameters=num_par,
        activation="sigmoid",
        seed=seed,
        inputs=[list(row) for row in PGHNN_INPUTS],
        parameters=[list(row) for row in PGHNN_PARAMETERS],
        outputs=tensor_to_matrix(outputs_tensor),
        integrators=tuple(integrators),
    )


def build_pghnn_10x1x50(pghnn_pt: ModuleType) -> ModelFixture:
    """Build seeded 10x1x50 PGHNN in Float64 with non-zero biases and evaluate outputs."""
    seed = 20261050
    generator = torch.Generator(device="cpu").manual_seed(seed)
    dim = 1
    num_par = 1
    width = 50
    n_integrators = 10

    modules: list[torch.nn.Module] = []
    integrators: list[IntegratorWeights] = []

    for _ in range(n_integrators):
        mod = pghnn_pt.P_SE_HamiltonModule(dim, num_par, width, "sigmoid")
        mod.double()
        scales = {
            "K_p": 0.30,
            "b_p": 0.30,
            "a_p": 0.10,
            "K_q": 0.30,
            "b_q": 0.30,
            "a_q": 0.10,
        }
        for name, scale in scales.items():
            shape = tuple(mod.params[name].shape)
            values = (
                torch.randn(shape, generator=generator, dtype=torch.float64) * scale
            )
            mod.params[name] = torch.nn.Parameter(values, requires_grad=False)
        mod.eval()
        modules.append(mod)
        integrators.append(
            IntegratorWeights(
                k_p=(tensor_to_matrix(mod.params["K_p"]),),
                b_p=(tensor_to_vector(mod.params["b_p"]),),
                a_p=tensor_to_vector(mod.params["a_p"]),
                k_q=(tensor_to_matrix(mod.params["K_q"]),),
                b_q=(tensor_to_vector(mod.params["b_q"]),),
                a_q=tensor_to_vector(mod.params["a_q"]),
            )
        )

    inputs_tensor = torch.tensor(PGHNN_INPUTS, dtype=torch.float64)
    params_tensor = torch.tensor(PGHNN_PARAMETERS, dtype=torch.float64)
    with torch.no_grad():
        slot1, slot2 = inputs_tensor[..., :dim], inputs_tensor[..., dim:]
        for mod in modules:
            slot1, slot2 = mod([slot1, slot2, params_tensor])
        outputs_tensor = torch.cat([slot1, slot2], dim=-1)

    return ModelFixture(
        name="pghnn_pendulum_10x1x50",
        description=(
            "Seeded 10x1x50 PGHNN (10 Hamiltonians, 1 hidden layer of width 50, |mu| = 1) "
            "with non-zero biases, evaluated with AELITTEN/PGHNN "
            "P_SE_HamiltonModule in Float64."
        ),
        dim=2 * dim,
        width=width,
        nhidden=0,
        n_integrators=n_integrators,
        n_parameters=num_par,
        activation="sigmoid",
        seed=seed,
        inputs=[list(row) for row in PGHNN_INPUTS],
        parameters=[list(row) for row in PGHNN_PARAMETERS],
        outputs=tensor_to_matrix(outputs_tensor),
        integrators=tuple(integrators),
    )


def format_float(value: float) -> str:
    """Format a finite float as a valid TOML floating-point literal."""
    if not math.isfinite(value):
        raise ValueError(f"Cannot format non-finite float in TOML: {value}")
    text = repr(float(value))
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text


def format_vector(values: list[float]) -> str:
    """Format a 1D list of floats as a single-line TOML array."""
    return "[" + ", ".join(format_float(v) for v in values) + "]"


def format_matrix(rows: list[list[float]], indent: str = "    ") -> str:
    """Format a 2D list of floats as a multi-line TOML array of arrays."""
    body = ",\n".join(f"{indent}{format_vector(row)}" for row in rows)
    return "[\n" + body + ",\n]"


def format_matrix_list(matrices: tuple[list[list[float]], ...]) -> str:
    """Format a tuple of 2D float matrices as a TOML array of matrices."""
    parts = []
    for mat in matrices:
        rows = ",\n".join(f"        {format_vector(row)}" for row in mat)
        parts.append("    [\n" + rows + ",\n    ]")
    return "[\n" + ",\n".join(parts) + ",\n]"


def format_vector_list(vectors: tuple[list[float], ...]) -> str:
    """Format a tuple of 1D float vectors as a TOML array of vectors."""
    body = ",\n".join(f"    {format_vector(vec)}" for vec in vectors)
    return "[\n" + body + ",\n]"


def render_toml(
    ghnn_commit: str,
    pghnn_commit: str,
    neuralnets_commit: str,
    models: tuple[ModelFixture, ...],
) -> str:
    """Serialize metadata and all benchmark models to TOML text."""
    lines: list[str] = [
        "# PyTorch forward-pass reference fixture for GeneralizedHamiltonianArchitecture.",
        "# Regenerated by scripts/utilities/generate_thesis_pytorch_fixture.py.",
        "",
        "[metadata]",
        'generator = "scripts/utilities/generate_thesis_pytorch_fixture.py"',
        f"pytorch_version = {json.dumps(str(torch.__version__))}",
        'dtype = "float64"',
        'ghnn_repo = "AELITTEN/GHNN"',
        f"ghnn_commit = {json.dumps(ghnn_commit)}",
        'pghnn_repo = "AELITTEN/PGHNN"',
        f"pghnn_commit = {json.dumps(pghnn_commit)}",
        'neuralnets_repo = "AELITTEN/NeuralNets_GHNN"',
        f"neuralnets_commit = {json.dumps(neuralnets_commit)}",
        'neuralnets_model_path = "m025T_pendulum/GHNN/nn_1/nn.json"',
        "",
    ]

    for model in models:
        lines.append(f"[{model.name}]")
        lines.append(f"description = {json.dumps(model.description)}")
        lines.append(f"dim = {model.dim}")
        lines.append(f"width = {model.width}")
        lines.append(f"nhidden = {model.nhidden}")
        lines.append(f"n_integrators = {model.n_integrators}")
        lines.append(f"n_parameters = {model.n_parameters}")
        lines.append(f"activation = {json.dumps(model.activation)}")
        if model.seed is not None:
            lines.append(f"seed = {model.seed}")
        lines.append(f"inputs = {format_matrix(model.inputs)}")
        if model.parameters is not None:
            lines.append(f"parameters = {format_matrix(model.parameters)}")
        lines.append(f"outputs = {format_matrix(model.outputs)}")
        lines.append("")

        for idx, integ in enumerate(model.integrators, start=1):
            lines.append(f"[[{model.name}.integrators]]")
            lines.append(f"index = {idx}")
            lines.append(f"K_p = {format_matrix_list(integ.k_p)}")
            lines.append(f"b_p = {format_vector_list(integ.b_p)}")
            lines.append(f"a_p = {format_vector(integ.a_p)}")
            lines.append(f"K_q = {format_matrix_list(integ.k_q)}")
            lines.append(f"b_q = {format_vector_list(integ.b_q)}")
            lines.append(f"a_q = {format_vector(integ.a_q)}")
            lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Entry point for generating the PyTorch forward-pass TOML fixture."""
    config = parse_args(argv)
    ghnn_commit = git_head_sha(config.ghnn_repo)
    pghnn_commit = git_head_sha(config.pghnn_repo)

    ghnn_pt = load_module_from_path(
        "ghnn_pt_modules", config.ghnn_repo / "ghnn" / "nets" / "pt_modules.py"
    )
    pghnn_pt = load_module_from_path(
        "pghnn_pt_modules",
        config.pghnn_repo / "src" / "pghnn" / "nets" / "pt_modules.py",
    )

    models = (
        build_ghnn_pendulum_nn1(ghnn_pt, config.nn1_json),
        build_pghnn_5x2x25(pghnn_pt),
        build_pghnn_10x1x50(pghnn_pt),
    )

    toml_text = render_toml(
        ghnn_commit=ghnn_commit,
        pghnn_commit=pghnn_commit,
        neuralnets_commit=config.neuralnets_commit,
        models=models,
    )
    config.output.parent.mkdir(parents=True, exist_ok=True)
    config.output.write_text(toml_text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
