"""
Templates and slot values for paragraph generation.

This module contains:
    - Positive templates (circuit structure explanations)
    - Negative templates (plots, tables, hardware, etc.)
    - Slot values for template filling
    - Hard examples for challenging cases
"""

import re

# =============================================================================
# POSITIVE TEMPLATES (Circuit Structure Explanations)
# =============================================================================

POSITIVE_GATE_TEMPLATES = [
    "The quantum circuit applies a layer of {g1} operations to all qubits, followed by a layer of {g2} gates that entangle neighboring qubits, and concludes with measurement in the computational basis.",
    "We construct the circuit by first preparing the initial state, then alternating {g1} layers with {g2} entangling layers for {layers} rounds.",
    "The ansatz circuit consists of repeated blocks: a parallel {g1} layer on every qubit, then {g2} gates applied according to the device connectivity.",
    "Starting from |0…0⟩, the circuit applies {g1} to selected qubits, followed by controlled operations implemented using {g2} gates.",
    "Figure X shows a circuit with an encoding block, an entangling block using {g2}, and a final measurement stage.",
    "The circuit depth is determined by the number of alternating {g1} and {g2} layers used to implement the variational ansatz ({layers} layers).",
    "We decompose the unitary into elementary operations and implement it using {g1} and {g2} entangling gates.",
    "The circuit prepares a GHZ-like state by applying {g1} to the first qubit followed by a cascade of {g2} gates.",
    "The algorithm is implemented as a circuit that repeatedly applies an oracle and diffusion operator, realized using {g2} gates and single-qubit {g1} operations.",
    "The circuit layout consists of parallel {g1} layers followed by nearest-neighbor {g2} interactions repeated for {layers} rounds.",
    "A multi-qubit subroutine is implemented using {g3p} together with surrounding {g1} layers and {g2} entangling gates.",
    "To implement the required conditional logic, the circuit includes {g3p} operations, decomposed into {g1} rotations and {g2} entangling gates.",
]

POSITIVE_FIGURE_TEMPLATES = [
    "Figure {fig} shows the quantum circuit used to prepare {state} on {q} qubits.",
    "Quantum circuit for {algorithm} with {layers} layers.",
    "Fig. {fig} illustrates the gate-based circuit for {task}, including {gates} and final measurement.",
    "The circuit in Fig. {fig} contains parameterized rotations {rots} followed by entangling gates {ent}.",
    "We depict the ansatz circuit in Fig. {fig}, consisting of repeated blocks of {rots} and {ent}.",
    "Fig. {fig} presents the QAOA circuit with alternating cost and mixer unitaries for depth p = {p}.",
    "The circuit in Fig. {fig} realizes the quantum Fourier transform on {q} qubits.",
    "Figure {fig} shows the SWAP-test circuit used to estimate the overlap between two states.",
    "Fig. {fig} shows the Hadamard-test circuit for estimating ⟨ψ|U|ψ⟩.",
    "The circuit of Fig. {fig} prepares the initial state |{init}⟩ and then applies {layers} layers of {ent}.",
    "We implement {algorithm} using the quantum circuit in Fig. {fig}, where the control qubit drives {ctrl}.",
    "In Fig. {fig}, qubits q0–q{q_minus_1} undergo {rots}, after which entangling gates connect {topology}.",
    "The measurement circuit in Fig. {fig} extracts the {stabilizer} stabilizers using ancilla qubits.",
    "Figure {fig}(a)–(c) shows the quantum circuit, including an encoding stage (a) and readout stage (c).",
    "The circuits in Fig. {fig}(b) and Fig. {fig}(c) differ only by the insertion of a {gate} gate.",
    "Fig. {fig}(a) depicts the full circuit; Fig. {fig}(b) shows the corresponding sub-circuit for {subtask}.",
    "Figure {fig} shows the syndrome extraction circuit for the {code} code using ancilla measurements.",
    "The circuit in Fig. {fig} measures {stabilizer} stabilizers via CNOTs to an ancilla followed by measurement.",
    "We perform mid-circuit measurement and reset as indicated in Fig. {fig} to enable repeated rounds.",
]

# =============================================================================
# NEGATIVE TEMPLATES (Non-Circuit Content)
# =============================================================================

NEGATIVE_TEMPLATES = [
    # Plots / curves / trends
    "Figure {fig} shows {metric} as a function of {xvar}, with error bars indicating {err}.",
    "Figure {fig} plots {metric} versus {xvar} for {system}, highlighting {trend}.",
    "The results in Fig. {fig} show that {change} as {xvar} increases, consistent with {model}.",
    "We plot {metric} over {xvar} and observe {trend} across {setting}.",
    "A scatter plot of {metric} against {xvar} reveals {trend} for {system}.",
    "The heatmap in Fig. {fig} summarizes {quantity} across {grid_axes}.",
    "The histogram of {quantity} indicates {trend} under {noise}.",

    # Tables
    "Table {tab} summarizes {quantity} for {system} under {setting}.",
    "Table {tab} reports {metric} (mean ± std) across {setting}.",
    "We list the fitted parameters in Table {tab}, including {params}.",
    "Ablation results are provided in Table {tab}, showing the impact of {factor}.",

    # Measurement / estimation
    "From the measured bitstring distribution, we estimate {param} using {estimator}.",
    "Measurement outcomes are post-processed to compute {quantity}, which is used to infer {param}.",
    "We compute the expectation value of {observable} and analyze its convergence with {xvar}.",
    "We evaluate performance using {metric_list} over {runs} repeated trials.",

    # Physics / noise / device characterization
    "We report coherence times (T1, T2) and observe {decay} consistent with {noise_model}.",
    "The Hamiltonian is analyzed and its eigenvalues are computed for {system} as a function of {xvar}.",
    "We characterize readout errors and quantify {quantity} under {setting}.",
    "Randomized benchmarking yields an average error per gate of {value} for {system}.",
    "Tomography results indicate {trend} in {quantity} after mitigation with {method}.",

    # Hardware diagrams (not quantum circuits)
    "Figure {fig} illustrates the experimental setup, including {hardware} and the measurement chain.",
    "Figure {fig} shows the control stack and data-processing pipeline used for {task}.",
    "A schematic in Fig. {fig} depicts the device layout and coupling map for {system}.",

    # RF / cryo circuitry
    "Figure {fig} shows the readout circuit, including {rf_blocks}, used for {task}.",
    "The measurement circuit consists of {rf_blocks} and is optimized for {goal}.",
    "We implement an impedance-matching circuit using {components} to improve {goal}.",
    "A biasing circuit with {components} stabilizes {param} during the experiment.",
    "The microwave circuit includes {rf_blocks} and is characterized by {metric}.",
    "The analog front-end circuit is designed around {components} to reduce {noise}.",
    "The cryogenic circuit uses {rf_blocks} to achieve {goal} at millikelvin temperatures.",

    # Digital control circuits
    "Figure {fig} depicts the control circuit built on {digital_platform} for {task}.",
    "A timing circuit on {digital_platform} triggers {task} with {metric}.",
    "The feedback control circuit applies {control_action} based on {sensor_signal}.",
    "The protection circuit prevents {failure_mode} under {setting}.",

    # Generic circuit schematic
    "A circuit schematic in Fig. {fig} summarizes {circuit_purpose} using {components}.",
    "We analyze the equivalent circuit model and extract {params} from {measurement}.",
]

# =============================================================================
# SLOT VALUES
# =============================================================================

# Single-qubit gates (g1)
G1_OPS = [
    "Hadamard (H)", "Pauli-X (X)", "Pauli-Y (Y)", "Pauli-Z (Z)",
    "phase (S)", "T gate", "√X (SX)", "RX", "RY", "RZ",
    "arbitrary single-qubit rotation", "single-qubit Clifford", "single-qubit layer",
]

# Two-qubit / entangling gates (g2)
G2_OPS = [
    "CNOT (CX)", "CZ", "CY", "CH", "controlled-phase (CP)",
    "CRX", "CRY", "CRZ", "SWAP", "iSWAP", "√iSWAP",
    "RXX", "RYY", "RZZ", "ECR",
    "nearest-neighbor entangling gate", "two-qubit entangling layer",
    "controlled-Z", "controlled-X",
]

# 3+ qubit / multi-controlled gates
G3P_OPS = [
    "Toffoli (CCX)", "CCZ", "Fredkin (CSWAP)",
    "multi-controlled X (MCX)", "multi-controlled Z (MCZ)",
]

# Layer counts
LAYERS = [
    "two", "three", "four", "five", "six", "eight", "ten",
    "a few", "several", "multiple", "L", "O(n)",
]

# Positive slots
POSITIVE_SLOTS = {
    "fig": list(range(1, 21)),
    "q": [2, 3, 4, 5, 6, 8, 10, 12, 16],
    "state": ["a Bell state", "a GHZ state", "a W state", "an entangled resource state", "a logical code state"],
    "algorithm": ["VQE", "QAOA", "QFT", "quantum phase estimation", "Grover search", "teleportation"],
    "layers": [1, 2, 3, 4, 5, 6, 8, 10],
    "p": [1, 2, 3, 4, 5, 6],
    "task": ["state preparation", "energy estimation", "phase estimation", "classification", "error mitigation", "benchmarking"],
    "gates": [
        "single-qubit H and Rz gates", "Rx/Ry/Rz", "Clifford+T gates",
        "CX gates and single-qubit", "controlled-Z", "SWAP gates",
    ],
    "rots": ["Rx(θ), Ry(φ), and Rz(λ)", "Rz(α) followed by Rx(β)", "U3(θ,φ,λ) rotations", "parameterized Rz rotations"],
    "ent": ["CX", "CZ", "iSWAP", "CNOT", "nearest-neighbor CX"],
    "init": ["0…0", "00", "000", "ψ0", "φ0"],
    "ctrl": ["a controlled-U", "a controlled phase rotation", "a controlled-Z interaction", "a controlled unitary block"],
    "decomp": ["a standard two-CNOT decomposition", "a KAK decomposition", "a Clifford+T decomposition", "an ancilla-assisted decomposition"],
    "topology": ["nearest neighbors", "a linear chain", "a ring topology", "a 2D grid connectivity", "the device coupling graph"],
    "stabilizer": ["X-type", "Z-type", "Pauli", "parity-check"],
    "code": ["surface", "repetition", "Steane", "Bacon–Shor"],
    "gate": ["T", "S", "CZ", "CX", "SWAP"],
    "subtask": ["state preparation", "controlled-unitary implementation", "readout mapping", "entangling layer construction"],
}

# Negative slots
NEGATIVE_SLOTS = {
    "fig": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    "tab": [1, 2, 3, 4, 5, 6],
    "metric": ["fidelity", "success probability", "energy estimate", "loss", "accuracy", "KL divergence", "runtime"],
    "xvar": ["circuit depth", "number of shots", "time", "noise strength", "temperature", "iteration", "detuning"],
    "err": ["one standard deviation", "95% confidence intervals", "bootstrap uncertainty", "standard error"],
    "system": ["superconducting qubits", "trapped ions", "neutral-atom arrays", "photonic processors"],
    "trend": ["a monotonic increase", "a saturation behavior", "a sharp transition", "a gradual degradation", "a plateau"],
    "change": ["the fidelity improves", "the error increases", "the estimate converges", "the variance decreases"],
    "model": ["a depolarizing noise model", "an amplitude-damping model", "a Lindblad master equation", "finite-sampling effects"],
    "setting": ["different noise levels", "multiple seeds", "several calibration settings", "various hyperparameters"],
    "quantity": ["measurement probabilities", "fit residuals", "calibration parameters", "error rates", "sample complexity"],
    "grid_axes": ["time and detuning", "qubit index and frequency", "noise strength and depth", "shots and iterations"],
    "noise": ["readout noise", "depolarizing noise", "1/f noise", "thermal noise"],
    "param": ["phase", "coupling strength", "ground-state energy", "noise rate", "temperature offset"],
    "estimator": ["maximum-likelihood estimation", "Bayesian inference", "a least-squares fit", "a moment-based estimator"],
    "observable": ["Z⊗Z", "the Hamiltonian", "parity", "magnetization"],
    "metric_list": ["accuracy, loss, and calibration error", "fidelity and variance", "mean and confidence interval"],
    "runs": ["20", "50", "100", "200"],
    "decay": ["exponential decay", "non-exponential tails", "a stretched-exponential decay"],
    "noise_model": ["standard decoherence models", "a correlated-noise model", "a phenomenological drift model"],
    "value": ["1e-3", "5e-3", "1e-2", "2e-2"],
    "method": ["readout-mitigation", "zero-noise extrapolation", "post-selection", "probabilistic error cancellation"],
    "hardware": ["cryostat wiring", "microwave drive lines", "laser system", "FPGA control electronics"],
    "task": ["data collection", "parameter sweeps", "calibration", "benchmarking"],
    "params": ["offset, slope, and linewidth", "T1, T2, and readout error", "noise rate and drift coefficient"],
    "factor": ["shot count", "noise model choice", "optimizer settings", "post-processing"],
    "rf_blocks": [
        "attenuators, circulators, and a cryogenic amplifier",
        "a mixer, local oscillator, and IF amplifier",
        "directional couplers and isolators",
        "a JPA/JTWPA stage followed by room-temperature amplification",
        "filters, splitters, and impedance-matching networks",
    ],
    "components": [
        "resistors and capacitors",
        "RLC elements and a low-noise amplifier",
        "a bias-tee and low-pass filtering",
        "a matching network and bandpass filters",
        "a transimpedance amplifier stage",
    ],
    "digital_platform": ["an FPGA", "a microcontroller", "a DAC/ADC board", "a PLL module"],
    "control_action": ["a correction pulse", "a bias update", "a frequency adjustment", "a gain adaptation"],
    "sensor_signal": ["a demodulated signal", "a voltage readout", "a phase error signal", "a power detector output"],
    "failure_mode": ["over-voltage", "thermal runaway", "oscillation", "saturation"],
    "circuit_purpose": ["the readout chain", "bias distribution", "pulse generation", "signal conditioning", "frequency conversion"],
    "measurement": ["S-parameter measurements", "network-analyzer data", "time-domain response measurements"],
    "goal": ["signal-to-noise ratio", "bandwidth", "stability", "dynamic range"],
}

# =============================================================================
# REGEX PATTERNS
# =============================================================================

# Positive must have circuit-related keywords
POS_MUST_HAVE = re.compile(
    r"\b(quantum circuit|circuit|ansatz|syndrome|SWAP-test|Hadamard-test|QAOA|QFT|CNOT|CX|CZ)\b",
    re.IGNORECASE
)

# Negative must NOT have quantum circuit keywords
BAD_QUANTUM_CIRCUIT = re.compile(
    r"\b(quantum\s+circuit|cnot|cx|cz|swap|toffoli|hadamard|\bh\s+gate|\bx\s+gate|\brx\b|\bry\b|\brz\b|controlled)\b",
    re.IGNORECASE
)

# =============================================================================
# HARD EXAMPLES (Manual Additions)
# =============================================================================

HARD_EXAMPLES = [
    # POSITIVES (label=1): true circuit-structure explanations
    (1, "Figure 4 illustrates the quantum circuit used for the variational algorithm. Each layer contains parameterized RX and RZ rotations on every qubit followed by entangling CZ gates between neighboring qubits."),
    (1, "The circuit is composed of alternating layers of single-qubit rotations and two-qubit entangling gates, and the same gate pattern is repeated for a fixed depth before measurement."),
    (1, "A QAOA circuit is shown in Fig. 2 where the cost and mixer operators are implemented as alternating gate layers across all qubits for p rounds, followed by measurement."),
    (1, "Figure 5 shows the compiled quantum circuit after transpilation, including decomposed two-qubit gates and the final gate sequence scheduled according to device connectivity."),
    (1, "The circuit prepares a Bell state by applying H on qubit 0 and then CNOT(0→1); the resulting two-qubit state is then measured on both wires."),
    (1, "The circuit consists of a register of n qubits, an oracle implemented via controlled operations, and a diffusion operator; these blocks appear as repeated subcircuits in the diagram."),
    (1, "The variational ansatz uses repeated blocks of RY rotations on each qubit followed by a ring of CNOT entanglers connecting qubit i to i+1, and ends with measurement."),

    # HARD NEGATIVES (label=0): quantum but NOT circuit explanation
    (0, "RZ gates per qubit are calibrated using Rabi oscillations driven by a global microwave field; Figure 2 shows the single-qubit response curves."),
    (0, "Figure 2: Single-qubit gates. Rabi oscillations driven by a global microwave field are shown for different pulse amplitudes."),
    (0, "Figure 3 shows the Bloch sphere representation of the quantum state during the experiment and visualizes the trajectory under single-qubit rotations."),
    (0, "The RX, RY, and RZ gates correspond to rotations of a single qubit around different axes of the Bloch sphere and are illustrated for pedagogy rather than a circuit diagram."),
    (0, "Single-qubit calibration experiments were performed to characterize gate fidelities; the fitted parameters are summarized in the plot."),
    (0, "The fidelity of the RX gate is evaluated using randomized benchmarking and the extracted error per Clifford is reported."),
    (0, "Bloch sphere representation of a single-qubit statevector after a rotation by angle."),
    (0, "the quantum state is visualized on the Bloch sphere with axes x, y, z and a statevector arrow."),
    (0, "Figure illustrates the evolution of the statevector on the Bloch sphere under a unitary rotation U(θ, φ)."),
    (0, "We visualize separable and entangled states using Bloch-sphere geometry as in Fig 1 , not a gate diagram."),
    (0, "Fig depicts the reduced density matrix and its Bloch-vector components for the subsystem."),
    (0, "We report coherence times T1 and T2 and observe exponential decay consistent with decoherence models; the decay curves are shown in the figure."),
    (0, "Figure 6 shows the correlation between qubits as a function of time plotted as a heatmap; this is an analysis plot, not a circuit diagram."),
    (0, "The expectation values of Pauli observables are plotted versus time for different noise strengths to study decoherence effects."),
    (0, "The measured energy converges as the number of optimization steps increases and is summarized as a curve with error bars."),
    (0, "Figure 7 presents the spectrum obtained from the quantum simulation and compares it against theoretical predictions."),
    (0, "Figure 3: Bloch sphere representation of the quantum state |ρ⟩ during quantum downsampling; rotation logic gates RX, RY, and RZ are shown for a single qubit."),
]
