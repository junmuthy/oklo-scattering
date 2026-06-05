import numpy as np
from numpy.polynomial.chebyshev import chebval
import qiskit as qis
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
    def __init__(self, num_spatial_points, potential_values_table):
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
        self.append(Potential(num_spatial_points, potential_values_table).to_gate().control(num_ctrl_qubits=2, ctrl_state='11'), [*ell, anc2, *position])
        self.x(ell[1])
        self.z(ell[1])
        self.x(ell[1])



class Prep(qis.QuantumCircuit):
    def __init__(self, alpha_V, reduced_mass, lattice_spacing):
        super().__init__()
        ell = qis.QuantumRegister(2, name='ell')
        self.add_register(ell)

        tau = 1/(2 * reduced_mass * lattice_spacing**2)
        c0 = 2*tau
        c1 = 3*tau + alpha_V
        lam = c0 + c1
        print(tau, c0, c1, lam, alpha_V)
        self.ry(2 * np.arccos(np.sqrt(c0 / lam)), ell[1])
        self.ch(ell[1], ell[0], ctrl_state='0')
        self.cry(2 * np.arccos(np.sqrt(3*tau / c1)), ell[1], ell[0])


class HamiltonianBlockEncode(qis.QuantumCircuit):
    def __init__(self, num_spatial_points, potential_values_table, reduced_mass, lattice_spacing):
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


class Projector(qis.QuantumCircuit):
    def __init__(self, num_spatial_points, angle):
        super().__init__()
        ell = qis.QuantumRegister(2, name='ell')
        pos_reg_size = int(np.rint(np.log2(num_spatial_points)))
        position = qis.QuantumRegister(pos_reg_size, name='pos')
        anc1 = qis.QuantumRegister(1, name='anc1')
        anc2 = qis.QuantumRegister(1, name='anc2')
        total_num_qubits = ell.size + anc1.size + anc2.size + position.size
        # print(total_num_qubits)
        anc3  =qis.QuantumRegister(1, name='anc3')
        self.add_register(anc3, ell, anc1, anc2, position)

        self.mcx([*ell, anc1, anc2, *position], anc3, ctrl_state='0'*total_num_qubits)
        self.rz(2 * angle, anc3)
        self.mcx([*ell, anc1, anc2, *position], anc3, ctrl_state='0'*total_num_qubits)


class HamiltonianSimulation(qis.QuantumCircuit):
    def __init__(self, num_spatial_points, phis, potential_values_table, reduced_mass, lattice_spacing):
        super().__init__()
        ell = qis.QuantumRegister(2, name='ell')
        pos_reg_size = int(np.rint(np.log2(num_spatial_points)))
        position = qis.QuantumRegister(pos_reg_size, name='pos')
        anc1 = qis.QuantumRegister(1, name='anc1')
        anc2 = qis.QuantumRegister(1, name='anc2')
        # total_num_qubits = ell.size + anc1.size + anc2.size + position.size
        anc3  =qis.QuantumRegister(1, name='anc3')
        self.add_register(anc3, ell, anc1, anc2, position)

        UA = HamiltonianBlockEncode(num_spatial_points, potential_values_table, reduced_mass, lattice_spacing)
        # if d % 2 == 0: # even d
        #     for i in range(d//2):
        #         self.append(U.to_gate(), [*ell, anc1, anc2, *position])
        #         self.append(Projector(num_spatial_points, angles[2*i]), [anc3, *ell, anc1, anc2, *position])
        #         self.append(U.inverse().to_gate(), [*ell, anc1, anc2, *position])
        #         self.append(Projector(num_spatial_points, angles[2*i-1]), [anc3, *ell, anc1, anc2, *position])
        # else:                   # odd d
        #     for i in range((d-1)//2):
        #         self.append(U.to_gate(), [*ell, anc1, anc2, *position])
        #         self.append(Projector(num_spatial_points, angles[2*i]), [anc3, *ell, anc1, anc2, *position])
        #         self.append(U.inverse().to_gate(), [*ell, anc1, anc2, *position])
        #         self.append(Projector(num_spatial_points, angles[2*i-1]), [anc3, *ell, anc1, anc2, *position])
        #     self.append(U.to_gate(), [*ell, anc1, anc2, *position])
        #     self.append(Projector(num_spatial_points, angles[0]), [anc3, *ell, anc1, anc2, *position])
        phis[0] = phis[0] + np.pi/4
        phis[-1] = phis[-1] + np.pi/4
        phis[1:-1] = phis[1:-1] + np.pi/2
        phi_flip = phis[::-1]
        self.h(anc3)
        if len(phi_flip) % 2 == 0:
            # print("even number of phases, d should be odd")
            for i in range(len(phi_flip)//2-1):
                # print(2*i, 2*i+1, len(phi_flip))
                self.append(Projector(num_spatial_points, phi_flip[2*i]), [anc3, *ell, anc1, anc2, *position])
                # self.z(anc3)
                self.append(UA, [*ell, anc1, anc2, *position])
                self.append(Projector(num_spatial_points, phi_flip[2*i+1]), [anc3, *ell, anc1, anc2, *position])
                # self.z(anc3)
                self.append(UA, [*ell, anc1, anc2, *position])
            self.append(Projector(num_spatial_points, phi_flip[-2]), [anc3, *ell, anc1, anc2, *position])
            # self.z(anc3)
            self.append(UA, [*ell, anc1, anc2, *position])
            self.append(Projector(num_spatial_points, phi_flip[-1]), [anc3, *ell, anc1, anc2, *position])
        else:
            # print("odd number of phases, d should be even")
            for i in range((len(phi_flip)-1)//2):
                # print(2*i, 2*i+1, len(phi_flip))
            #     self.compose(UA, inplace=True)
            #     self.compose(Uproj(phi_flip[2*i], nsys, dim), inplace=True)
            #     self.compose(UA.inverse(), inplace=True)
            #     self.compose(Uproj(phi_flip[2*i+1], nsys, dim), inplace=True)
            # self.compose(UA, inplace=True)
            # self.compose(Uproj(phi_flip[-1], nsys, dim), inplace=True)
                self.append(UA, [*ell, anc1, anc2, *position])
                self.append(Projector(num_spatial_points, phi_flip[2*i]), [anc3, *ell, anc1, anc2, *position])
                # self.z(anc3)
                self.append(UA.inverse(), [*ell, anc1, anc2, *position])
                self.append(Projector(num_spatial_points, phi_flip[2*i+1]), [anc3, *ell, anc1, anc2, *position])
                # self.z(anc3)
            self.append(UA, [*ell, anc1, anc2, *position])
            self.append(Projector(num_spatial_points, phi_flip[-1]), [anc3, *ell, anc1, anc2, *position])
        self.h(anc3)


    
if __name__ == '__main__':
    # x = EndFlipMini(4)
    # x = BoundaryFlip(4)
    # x = CyclicAdd(4)
    # x = Potential(4, np.linspace(0.1, 1, 4))
    # x = Select(4, np.linspace(0, 1, 4))
    # x = Prep(1, 100, 0.1)
    ham = HamiltonianBlockEncode(4, -1*np.linspace(0.1, 1, 4), 100, 0.1)
    ham_op = Operator(ham).to_matrix()
    print(np.allclose(ham_op, ham_op.conjugate().transpose()))
    # x = Projector(4, 0.1)
    T = 1
    d = 8
    arr = qsvt.real_part(T, d)
    # arr = qsvt.imaginary_part(T, d)
    def poly(x):
        return chebval(x, arr)
    angles = qsvt.phase_find(d, poly, T)
    print(angles)
    qsp = qsvt.QuantumSignalProcessor()
    qsp.build_circuit(4, ham, angles)
    print(qsp)
    # x = HamiltonianSimulation(4, angles, np.linspace(0.1, 1, 4), 100, 0.1)
    # print(x)
    arr = Operator(qsp).to_matrix()
    # # print(np.round(np.real(arr), 8))
    zero = np.array([1,0])
    # # proj = np.kron(np.eye(4), zero)
    # # print(proj.dot(arr.dot(proj.transpose())))
    # # proj = reduce(np.kron, [np.eye(4)] + [zero]*4)
    # # print(np.round(np.real(proj.dot(arr.dot(proj.transpose()))), 8))
    # # proj = reduce(np.kron, [np.eye(4)] + [zero]*2)
    # # print(np.round(np.real(proj.dot(arr.dot(proj.transpose()))), 8))
    proj = reduce(np.kron, [np.eye(4)] + [zero]*5)
    proj_for_ham = reduce(np.kron, [np.eye(4)] + [zero]*4)
    print(np.round(np.real(proj.dot(arr.dot(proj.transpose()))), 8))
    ham_proj = proj_for_ham.dot(ham_op.dot(proj_for_ham.transpose()))
    u = expm(-1j * T * ham_proj)
    print(np.real(u))
