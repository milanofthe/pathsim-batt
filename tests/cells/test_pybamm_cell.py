import unittest

import numpy as np
import pybamm

from pathsim import Connection, Simulation
from pathsim.blocks import Constant
from pathsim.solvers import SSPRK22, ESDIRK43

from pathsim_batt.cells import (
    Cell,
    CellElectrical,
    CellElectrothermal,
)


class TestConstruction(unittest.TestCase):
    """Test model building and state vector extraction."""

    def test_electrical_builds(self):
        cell = CellElectrical()
        self.assertGreater(cell._len_rhs, 0)
        self.assertEqual(len(cell.initial_value), cell._len_rhs)

    def test_electrothermal_builds(self):
        cell = CellElectrothermal()
        self.assertGreater(cell._len_rhs, 0)
        self.assertEqual(len(cell.initial_value), cell._len_rhs)

    def test_custom_soc(self):
        cell = CellElectrical(initial_soc=0.5)
        self.assertAlmostEqual(cell._initial_soc, 0.5)

    def test_custom_parameters(self):
        pv = pybamm.ParameterValues("Chen2020")
        cell = CellElectrical(parameter_values=pv)
        self.assertIsInstance(
            cell._parameter_values["Current function [A]"],
            pybamm.InputParameter,
        )

    def test_alias(self):
        self.assertIs(Cell, CellElectrothermal)


class TestPorts(unittest.TestCase):

    def test_electrical_input_labels(self):
        self.assertEqual(CellElectrical.input_port_labels["I"], 0)
        self.assertEqual(CellElectrical.input_port_labels["T_cell"], 1)

    def test_electrical_output_labels(self):
        self.assertEqual(CellElectrical.output_port_labels["V"], 0)
        self.assertEqual(CellElectrical.output_port_labels["Q_heat"], 1)
        self.assertEqual(CellElectrical.output_port_labels["SOC"], 2)

    def test_electrothermal_input_labels(self):
        self.assertEqual(CellElectrothermal.input_port_labels["I"], 0)
        self.assertEqual(CellElectrothermal.input_port_labels["T_amb"], 1)

    def test_electrothermal_output_labels(self):
        self.assertEqual(CellElectrothermal.output_port_labels["V"], 0)
        self.assertEqual(CellElectrothermal.output_port_labels["T"], 1)
        self.assertEqual(CellElectrothermal.output_port_labels["Q_heat"], 2)
        self.assertEqual(CellElectrothermal.output_port_labels["SOC"], 3)


class TestProtocol(unittest.TestCase):
    """Test that the block follows PathSim's dynamic block protocol."""

    def test_len_zero(self):
        cell = CellElectrical()
        cell.set_solver(SSPRK22, parent=None)
        self.assertEqual(len(cell), 0)

    def test_has_engine_after_set_solver(self):
        cell = CellElectrical()
        cell.set_solver(SSPRK22, parent=None)
        self.assertIsNotNone(cell.engine)

    def test_engine_state_matches_initial_value(self):
        cell = CellElectrical()
        cell.set_solver(SSPRK22, parent=None)
        np.testing.assert_array_equal(cell.engine.state, cell.initial_value)

    def test_reset_restores_algebraic_state(self):
        cell = CellElectrical()
        cell.set_solver(SSPRK22, parent=None)
        z_orig = cell._z.copy()
        cell._z[:] = 999.0
        cell.reset()
        np.testing.assert_array_equal(cell._z, z_orig)


class TestElectricalSimulation(unittest.TestCase):
    """Integration tests: run CellElectrical inside a PathSim simulation."""

    def _run(self, cell, t_end, dt=1.0, Solver=ESDIRK43):
        I_src = Constant(1.0)
        T_src = Constant(298.15)
        sim = Simulation(
            blocks=[I_src, T_src, cell],
            connections=[
                Connection(I_src, cell["I"]),
                Connection(T_src, cell["T_cell"]),
            ],
            dt=dt,
            Solver=Solver,
        )
        sim.run(t_end)
        return cell

    def test_voltage_in_range(self):
        cell = self._run(CellElectrical(initial_soc=1.0), t_end=10.0)
        V = cell.outputs[0]
        self.assertGreater(V, 3.0)
        self.assertLess(V, 4.3)

    def test_soc_decreases_on_discharge(self):
        cell = self._run(CellElectrical(initial_soc=1.0), t_end=60.0)
        self.assertLess(cell.outputs[2], 1.0)
        self.assertGreater(cell.outputs[2], 0.0)

    def test_heat_nonnegative(self):
        cell = self._run(CellElectrical(initial_soc=1.0), t_end=10.0)
        self.assertGreaterEqual(cell.outputs[1], 0.0)


class TestElectrothermalSimulation(unittest.TestCase):
    """Integration tests: run CellElectrothermal inside a PathSim simulation."""

    def _run(self, cell, t_end, dt=1.0, Solver=ESDIRK43):
        I_src = Constant(1.0)
        T_src = Constant(298.15)
        sim = Simulation(
            blocks=[I_src, T_src, cell],
            connections=[
                Connection(I_src, cell["I"]),
                Connection(T_src, cell["T_amb"]),
            ],
            dt=dt,
            Solver=Solver,
        )
        sim.run(t_end)
        return cell

    def test_voltage_in_range(self):
        cell = self._run(CellElectrothermal(initial_soc=1.0), t_end=10.0)
        V = cell.outputs[0]
        self.assertGreater(V, 3.0)
        self.assertLess(V, 4.3)

    def test_temperature_increases(self):
        cell = self._run(CellElectrothermal(initial_soc=1.0), t_end=60.0)
        T = cell.outputs[1]
        self.assertGreater(T, 298.15)
        self.assertLess(T, 400.0)

    def test_soc_decreases_on_discharge(self):
        cell = self._run(CellElectrothermal(initial_soc=1.0), t_end=60.0)
        self.assertLess(cell.outputs[3], 1.0)
        self.assertGreater(cell.outputs[3], 0.0)


if __name__ == "__main__":
    unittest.main()
