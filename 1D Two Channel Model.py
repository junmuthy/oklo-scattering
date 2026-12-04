from collections.abc import Sequence

import cirq
import numpy as np
import cirq_superstaq as css

class OneD_Two_Channel:
    """A two-channel ladder with n qubits per row, spaced a units apart.

    Each row has length L = n*a, with the outermost qubits half a spacing
    inside its boundaries. Both rows share the same site coordinates.
    """

    def __init__(self, n: int, a: float = 1.0, sigma: float = 0.5, r0: float = 0) -> None:
        if not np.isfinite(a) or a <= 0:
            raise ValueError("a must be finite and positive")
        self.n = n
        self.a = a
        self.sigma = sigma
        self.r0 = r0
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
    # code to break down the CG matrix into elementary gates
    def decomposed_cg_matrix(a, theta, sites, n):
        if not -1 <= a <= 1:
            raise ValueError("a must be in [-1, 1]")
        if n < 0 or n + 1 >= len(sites):
            raise IndexError("n must identify a control qubit with a following target qubit")

        alpha = np.arccos(a)
        phi = np.pi / 2 - theta
        control, target = sites[n], sites[n + 1]

        # Circuits list operations in application order (rightmost matrix factor first).
        return cirq.Circuit(
            cirq.rz(-phi).on(target),
            cirq.H(target),
            cirq.CNOT(control, target),
            cirq.rz(-alpha).on(target),
            cirq.CNOT(control, target),
            cirq.rz(alpha).on(target),
            cirq.H(target),
            cirq.rz(phi).on(target),
        )

    def Single_excitation_circuit_decomposed(self, which='spin-wave', rung='top'):
        """Prepare a single excitation on the selected row.
        For a wavepacket, site positions start at zero on the leftmost qubit,
        so the default r0=0 centers the Gaussian there.
        """
        a = self.a 
        sigma = self.sigma 
        r0 = self.r0

        if which not in ['spin-wave', 'wavepacket']:
            raise ValueError("which must be either 's,pin-wave' or 'wavepacket'")
        if rung not in ['top', 'bottom']:
            raise ValueError("rung must be either 'top' or 'bottom'")
        sites = self._select_qubits(rung)
        k = np.pi / len(sites)

        c = cirq.Circuit(cirq.X(sites[0]))

        if which == 'wavepacket':
            positions = np.arange(len(sites)) * a
            gaussian_weights = np.exp(-((positions - r0) / sigma) ** 2)
            Z = gaussian_weights.sum()

        for i in range(len(sites)-1):
            if which == 'spin-wave':
                b = (-1)**(i)/np.sqrt(len(sites)-i)
                theta = k
            else:
                p = gaussian_weights[:i].sum()
                b = (-1)**i * np.sqrt(gaussian_weights[i] / Z) / np.sqrt(1 + 1E-10 - p / Z)
                theta = k*a

            c.append(self.decomposed_cg_matrix(b, theta, sites, i))
            c.append(cirq.CNOT(sites[i+1], sites[i]))
        return c
    
