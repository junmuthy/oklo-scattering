import numpy as np
from numpy.polynomial.chebyshev import chebval
import qiskit as qis
from qiskit import circuit
from qiskit.circuit.library import RYGate
from qiskit.quantum_info import Operator
import qsvt_funcs as qsvt
from functools import reduce
from scipy.linalg import expm


class EndFlipMini(qis.QuantumCircuit):
    def __init__(self, num_spatial_points):
        super().__init__()
        anc2 = qis.QuantumRegister(1, name='anc2')
        pos_reg_size = int(np.rint(np.log2(num_spatial_points)))
        position = qis.QuantumRegister(pos_reg_size, name='pos')
        self.add_register(anc2, position)

        self.x(anc2)
        self.mcx(position, anc2)
        self.mcx(position, anc2, ctrl_state='0'*num_spatial_points)
        self.x(position)


class BoundaryFlip(qis.QuantumCircuit):
    def __init__(self, num_spatial_points):
        super().__init__()
        anc1 = qis.QuantumRegister(1, name='anc1')
        anc2 = qis.QuantumRegister(1, name='anc2')
        pos_reg_size = int(np.rint(np.log2(num_spatial_points)))
        position = qis.QuantumRegister(pos_reg_size, name='pos')
        self.add_register(anc1, anc2, position)

        theta = 2 * np.arccos(np.sqrt(2 / 3))
        self.ry(theta, anc1)
        self.append(EndFlipMini(num_spatial_points).to_gate().control(), [anc1, anc2, *position])
        self.ry(-theta, anc1)

class CyclicAdd(qis.QuantumCircuit):
    def __init__(self, num_spatial_points):
        super().__init__()
        pos_reg_size = int(np.rint(np.log2(num_spatial_points)))
        position = qis.QuantumRegister(pos_reg_size, name='pos')
        self.add_register(position)

        for x in range(pos_reg_size-1, 0, -1):
            self.mcx(position[:x], position[x])
        self.x(position[0])


class Potential(qis.QuantumCircuit):
    def __init__(self, num_spatial_points, potential_values_table):
        super().__init__()
        anc2 = qis.QuantumRegister(1, name='anc2')
        pos_reg_size = int(np.rint(np.log2(num_spatial_points)))
        position = qis.QuantumRegister(pos_reg_size, name='pos')
        self.add_register(anc2, position)

        for x in range(num_spatial_points):
            bs = np.binary_repr(x, width=pos_reg_size)
            angle = 2 * np.arccos(potential_values_table[x])
            self.append(RYGate(angle).control(num_ctrl_qubits=pos_reg_size, ctrl_state=bs), [*position, anc2])


class Select(qis.QuantumCircuit):
    def __init__(self, num_spatial_points, potential_values_table, free=False):
        super().__init__()
        ell = qis.QuantumRegister(2, name='ell')
        pos_reg_size = int(np.rint(np.log2(num_spatial_points)))
        position = qis.QuantumRegister(pos_reg_size, name='pos')
        anc1 = qis.QuantumRegister(1, name='anc1')
        anc2 = qis.QuantumRegister(1, name='anc2')
        self.add_register(ell, anc1, anc2, position)

        self.append(CyclicAdd(num_spatial_points).to_gate().control(num_ctrl_qubits=2, ctrl_state='00'), [*ell, *position])
        self.append(CyclicAdd(num_spatial_points).inverse().to_gate().control(num_ctrl_qubits=2, ctrl_state='01'), [*ell, *position])
        self.append(BoundaryFlip(num_spatial_points).to_gate().control(num_ctrl_qubits=2, ctrl_state='10'), [*ell, anc1, anc2, *position])
        if not free:
            self.append(Potential(num_spatial_points, potential_values_table).to_gate().control(num_ctrl_qubits=2, ctrl_state='11'), [*ell, anc2, *position])
        self.x(ell[1])
        self.z(ell[1])
        self.x(ell[1])



class Prep(qis.QuantumCircuit):
    def __init__(self, alpha_V, reduced_mass, lattice_spacing, free=False):
        super().__init__()
        ell = qis.QuantumRegister(2, name='ell')
        self.add_register(ell)

        tau = 1/(2 * reduced_mass * lattice_spacing**2)
        if not free:
            c0 = 2*tau
            c1 = 3*tau + alpha_V
            lam = c0 + c1
            # print(tau, c0, c1, lam, alpha_V)
            self.ry(2 * np.arccos(np.sqrt(c0 / lam)), ell[1])
            self.ch(ell[1], ell[0], ctrl_state='0')
            self.cry(2 * np.arccos(np.sqrt(3*tau / c1)), ell[1], ell[0])
        else:
            c0 = 2*tau
            c1 = 3*tau
            lam = c0 + c1
            self.ry(2 * np.arccos(np.sqrt(c0 / lam)), ell[1])
            self.ch(ell[1], ell[0], ctrl_state='0')
            


class HamiltonianBlockEncode(qis.QuantumCircuit):
    def __init__(self, num_spatial_points, potential_values_table, reduced_mass, lattice_spacing, free=False):
        super().__init__()
        eps = 0.01
        alpha_V = np.max(np.abs(potential_values_table)) + eps
        # alpha_V = 1
        normalized_potential_values = potential_values_table / alpha_V
        print("normalized potential values:", normalized_potential_values)

        ell = qis.QuantumRegister(2, name='ell')
        pos_reg_size = int(np.rint(np.log2(num_spatial_points)))
        position = qis.QuantumRegister(pos_reg_size, name='pos')
        anc1 = qis.QuantumRegister(1, name='anc1')
        anc2 = qis.QuantumRegister(1, name='anc2')
        self.add_register(ell, anc1, anc2, position)
    
        self.append(Prep(alpha_V, reduced_mass, lattice_spacing).to_gate(), [*ell])
        self.append(Select(num_spatial_points, normalized_potential_values).to_gate(), [*ell, anc1, anc2, *position])
        self.append(Prep(alpha_V, reduced_mass, lattice_spacing).inverse().to_gate(), [*ell])


def nuclear_potential(x, V0, R, A):
    return - V0 / (1 + np.exp((x-R)/A))


class InitialState(qis.QuantumCircuit):
    def __init__(self, volume, k0, rc, sigma):
        super().__init__()
        pass

    
if __name__ == '__main__':
    volume = 4
    V0, R, A = 1, 1, 1
    potential_values = nuclear_potential(np.arange(volume), V0, R, A)
    k0 = 1
    rc = volume // 2
    sigma = 1
    T = 2
    d = 8
    neutron_mass = 1
    sodium_mass = 1
    reduced_mass = neutron_mass * sodium_mass / (neutron_mass + sodium_mass)
    lattice_spacing = 1

    arr = qsvt.real_part(T, d)
    # arr = qsvt.imaginary_part(T, d)
    def poly(x):
        return chebval(x, arr)
    angles = qsvt.phase_find(d, poly, T)
    print(angles)

    circuit = InitialState(volume, k0, rc, sigma)
    ham = HamiltonianBlockEncode(volume, potential_values, reduced_mass, lattice_spacing)
    qsp = qsvt.QuantumSignalProcessor()
    qsp.build_circuit(num_block_encoding_qubits=4, block_encoding=ham, phases=angles)
    # print(qsp)


    # arr = Operator(qsp).to_matrix()
    # # # print(np.round(np.real(arr), 8))
    # zero = np.array([1,0])
    # # # proj = np.kron(np.eye(4), zero)
    # # # print(proj.dot(arr.dot(proj.transpose())))
    # # # proj = reduce(np.kron, [np.eye(4)] + [zero]*4)
    # # # print(np.round(np.real(proj.dot(arr.dot(proj.transpose()))), 8))
    # # # proj = reduce(np.kron, [np.eye(4)] + [zero]*2)
    # # # print(np.round(np.real(proj.dot(arr.dot(proj.transpose()))), 8))
    # proj = reduce(np.kron, [np.eye(4)] + [zero]*5)
    # proj_for_ham = reduce(np.kron, [np.eye(4)] + [zero]*4)
    # print(np.round(np.real(proj.dot(arr.dot(proj.transpose()))), 8))
    # ham_proj = proj_for_ham.dot(ham_op.dot(proj_for_ham.transpose()))
    # u = expm(-1j * T * ham_proj)
    # print(np.real(u))
