from collections.abc import Sequence

import cirq
import numpy as np
import cirq_superstaq as css

class OneD_Two_Channel:
    """A two-channel ladder with n qubits per row, spaced a units apart.

    Each row has length L = n*a, with the outermost qubits half a spacing
    inside its boundaries. Both rows share the same site coordinates.
    """

    def __init__(self, n: int, a: float = 1.0) -> None:
        if not np.isfinite(a) or a <= 0:
            raise ValueError("a must be finite and positive")
        self.n = n
        self.a = a
        self.site_coordinates = (np.arange(n) - (n - 1) / 2) * a
        self.top_row = tuple(cirq.GridQubit(0, col) for col in range(n))
        self.bottom_row = tuple(cirq.GridQubit(1, col) for col in range(n))
        self.rungs = tuple(zip(self.top_row, self.bottom_row))

    def _select_qubits(self, rung: str) -> tuple[cirq.GridQubit, ...]:
        """This function will be called by injection circuits to 
           select the rung the circuit will act on"""
        if rung not in ("top", "bottom"):
            raise ValueError("rung must be 'top' or 'bottom'")
        row = self.top_row if rung == "top" else self.bottom_row
        return tuple(row)

    def woods_saxon_potential(self, V: float, a0: float) -> list[float]:
        """Sample a centered Woods–Saxon well at the n site coordinates.

        Positive V gives an attractive well. The potential reaches -V/2 at
        distance zero from the midpoint, and a0 controls the edge diffuseness.
        The diffuseness a0 is measured in the same length units as a.
        """
        if not np.isfinite(a0) or a0 <= 0:
            raise ValueError("a0 must be finite and positive")
        exponent = np.abs(self.site_coordinates) / a0
        return (-V * np.exp(-np.logaddexp(0, exponent))).tolist()

    def coulomb_potential(self, V: float) -> list[float]:
        """Sample V / |r|, where V already includes 2*Z*e^2/(4*pi*epsilon_0)."""
        distance = np.abs(self.site_coordinates)
        if np.any(distance == 0):
            raise ValueError("The point Coulomb potential is singular at r = 0.")
        return (V / distance).tolist()

    def exchange_strength(self, g0: float, a0: float) -> list[float]:
        """Sample g0 * exp(-abs(r) / a0) with r and a0 in the same length units."""
        if not np.isfinite(a0) or a0 <= 0:
            raise ValueError("a0 must be finite and positive")
        distance = np.abs(self.site_coordinates)
        return (g0 * np.exp(-distance / a0)).tolist()

    def rung_hamiltonian(
        self, J: float, W: Sequence[float], *, rung: str, V: Sequence[float]
    ) -> cirq.PauliSum:
        """Use W[i] on each ZZ bond (i, i+1), adding V[i] on the bottom row.

        A site profile supplies the left site's value to each bond. A sequence
        with one value per bond is also accepted.
        """
        sites = self._select_qubits(rung)
        if len(W) != len(sites) - 1:
            raise ValueError(f"Expected {len(sites) - 1} ZZ coefficients, one per bond")
        if rung == "bottom" and len(V) not in (len(W), len(sites)):
            raise ValueError("Expected one bottom Coulomb coefficient per bond or per site")

        hamiltonian = cirq.PauliSum()
        for i, (left, right) in enumerate(zip(sites, sites[1:])):
            hamiltonian += (J / 2) * cirq.X(left) * cirq.X(right)
            hamiltonian += (J / 2) * cirq.Y(left) * cirq.Y(right)
            Wi = W[i] + V[i] if rung == "bottom" else W[i]
            hamiltonian += Wi * cirq.Z(left) * cirq.Z(right)
           
        return hamiltonian 

    def inter_rung_hamiltonian(self, g: Sequence[float]) -> cirq.PauliSum:
        """Couple the top and bottom qubits in each column i with g[i] (XX + YY)."""
        if len(g) != self.n:
            raise ValueError(f"Expected {self.n} coupling strengths, one per column")

        hamiltonian = cirq.PauliSum()
        for strength, (top, bottom) in zip(g, self.rungs):
            hamiltonian += strength * cirq.X(top) * cirq.X(bottom)
            hamiltonian += strength * cirq.Y(top) * cirq.Y(bottom)
        return hamiltonian

    @staticmethod
    def _controlled_rotation(b, k, control, target) -> cirq.Operation:
        off_diagonal = np.exp(1j * k) * np.sqrt(1 - b**2)
        gate = cirq.MatrixGate(np.array([[b, -off_diagonal], [off_diagonal.conjugate(), b]]))
        return gate.on(target).controlled_by(control)

    def spin_wave_circuit(self, k, *, rung) -> cirq.Circuit:
        """Prepare the notebook spin wave on the selected row, in qubit order."""
        sites = self._select_qubits(rung)
        circuit = cirq.Circuit(cirq.X(sites[0]))
        for i, (control, target) in enumerate(zip(sites, sites[1:])):
            b = (-1) ** i / np.sqrt(len(sites) - i)
            circuit.append(self._controlled_rotation(b, k, control, target))
            circuit.append(cirq.CNOT(target, control))
        return circuit

    def G_wave_packet(self, i, k, sigma, r0, Z, *, rung) -> cirq.Operation:
        """Return the notebook's controlled Gaussian rotation from site i to i+1."""
        sites = self._select_qubits(rung)
        if not 0 <= i < len(sites) - 1:
            raise IndexError("i must index a site with a successor")
        p = sum(np.exp(-((j - r0) ** 2) / sigma**2) for j in range(i))
        amplitude = np.exp(-((i - r0) ** 2) / (2 * sigma**2))
        b = (-1) ** i * amplitude / np.sqrt(Z) / np.sqrt(1 + 1e-10 - p / Z)
        return self._controlled_rotation(b, k, sites[i], sites[i + 1])

    def gaussian_wavepacket_circuit(self, k, sigma=1.0, r0=0.0, *, rung):
        """Prepare a Gaussian packet with unit site spacing on the selected row."""
        sites = self._select_qubits(rung)
        Z = sum(np.exp(-((j - r0) ** 2) / sigma**2) for j in range(len(sites)))
        circuit = cirq.Circuit(cirq.X(sites[0]))
        for i in range(len(sites) - 1):
            circuit.append(self.G_wave_packet(i, k, sigma, r0, Z, rung=rung))
            circuit.append(cirq.CNOT(sites[i + 1], sites[i]))
        return circuit
    
