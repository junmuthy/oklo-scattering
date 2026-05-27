import numpy as np
import qiskit as qis
from qiskit.circuit.library import RYGate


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

        self.append(CyclicAdd(num_spatial_points).control(num_ctrl_qubits=2, ctrl_state='00'), [*ell, *position])
        self.append(CyclicAdd(num_spatial_points).inverse().control(num_ctrl_qubits=2, ctrl_state='01'), [*ell, *position])
        self.append(BoundaryFlip(num_spatial_points).control(num_ctrl_qubits=2, ctrl_state='10'), [*ell, anc1, anc2, *position])
        self.append(Potential(num_spatial_points, potential_values_table).control(num_ctrl_qubits=2, ctrl_state='11'), [*ell, anc2, *position])
        
        
if __name__ == '__main__':
    # x = EndFlipMini(4)
    # x = BoundaryFlip(4)
    # x = CyclicAdd(8)
    # x = Potential(4, np.linspace(0, 1, 4))
    x = Select(4, np.linspace(0, 1, 4))
    print(x.decompose())
