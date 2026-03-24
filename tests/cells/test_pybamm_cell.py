import unittest

import numpy as np
import pybamm

from pathsim import Connection, Simulation
from pathsim.blocks import Constant, Scope
from pathsim.solvers import SSPRK22, ESDIRK43

from pathsim_batt.cells import (
    Cell,
    CellElectrical,
    CellElectrothermal,
)
from pathsim_batt.thermal import LumpedThermal


# CONSTRUCTION ==========================================================================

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

    def test_electrothermal_has_more_states(self):
        """Lumped thermal adds a temperature state."""
        e = CellElectrical()
        et = CellElectrothermal()
        self.assertGreater(et._len_rhs, e._len_rhs)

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

    def test_different_soc_gives_different_initial_value(self):
        cell_full = CellElectrical(initial_soc=1.0)
        cell_half = CellElectrical(initial_soc=0.5)
        self.assertFalse(
            np.allclose(cell_full.initial_value, cell_half.initial_value),
            "Different SOC must yield different initial states",
        )


# PORT LABELS ===========================================================================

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


# PATHSIM PROTOCOL ======================================================================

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

    def test_reset_restores_engine_state(self):
        cell = CellElectrical()
        cell.set_solver(ESDIRK43, parent=None)
        iv = cell.initial_value.copy()
        #manually perturb engine state
        cell.engine.state[:] = 0.0
        cell.reset()
        np.testing.assert_array_equal(cell.engine.state, iv)


# EXTRA OUTPUT VARIABLES ================================================================

class TestExtraOutputs(unittest.TestCase):
    """Test the output_variables parameter for custom PyBaMM variables."""

    def _run(self, cell, t_end=10.0, dt=1.0):
        I_src = Constant(1.0)
        T_src = Constant(298.15)
        sim = Simulation(
            blocks=[I_src, T_src, cell],
            connections=[
                Connection(I_src, cell["I"]),
                Connection(T_src, cell["T_cell"]),
            ],
            dt=dt,
            Solver=ESDIRK43,
        )
        sim.run(t_end)
        return cell

    def test_extra_variables_populated(self):
        cell = CellElectrical(
            output_variables=["Electrolyte concentration [mol.m-3]"],
        )
        self._run(cell)
        self.assertIn("Electrolyte concentration [mol.m-3]", cell.extra_outputs)
        self.assertIsInstance(
            cell.extra_outputs["Electrolyte concentration [mol.m-3]"], float,
        )

    def test_extra_variables_cleared_on_reset(self):
        cell = CellElectrical(
            output_variables=["Electrolyte concentration [mol.m-3]"],
        )
        self._run(cell)
        self.assertTrue(len(cell.extra_outputs) > 0)
        cell.reset()
        self.assertEqual(len(cell.extra_outputs), 0)


# ELECTRICAL SIMULATION =================================================================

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

    def test_zero_current_holds_ocv(self):
        """No current -> voltage should stay near open-circuit voltage."""
        cell = CellElectrical(initial_soc=1.0)
        I_src = Constant(0.0)
        T_src = Constant(298.15)
        sim = Simulation(
            blocks=[I_src, T_src, cell],
            connections=[
                Connection(I_src, cell["I"]),
                Connection(T_src, cell["T_cell"]),
            ],
            dt=1.0,
            Solver=ESDIRK43,
        )
        sim.run(10.0)
        V = cell.outputs[0]
        #at SOC=1.0, Chen2020 OCV is ~4.2V
        self.assertAlmostEqual(V, 4.2, delta=0.05)
        #SOC should not change
        self.assertAlmostEqual(cell.outputs[2], 1.0, places=4)

    def test_lower_soc_gives_lower_voltage(self):
        cell_full = self._run(CellElectrical(initial_soc=1.0), t_end=10.0)
        cell_half = self._run(CellElectrical(initial_soc=0.5), t_end=10.0)
        self.assertGreater(cell_full.outputs[0], cell_half.outputs[0])


# ELECTROTHERMAL SIMULATION =============================================================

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


# RESET AND RE-RUN ======================================================================

class TestResetAndRerun(unittest.TestCase):
    """Verify that reset() allows a clean re-run with identical results."""

    def test_electrical_reset_rerun(self):
        cell = CellElectrical(initial_soc=1.0)
        I_src = Constant(1.0)
        T_src = Constant(298.15)
        sim = Simulation(
            blocks=[I_src, T_src, cell],
            connections=[
                Connection(I_src, cell["I"]),
                Connection(T_src, cell["T_cell"]),
            ],
            dt=1.0,
            Solver=ESDIRK43,
        )

        sim.run(30.0)
        V1 = cell.outputs[0]
        SOC1 = cell.outputs[2]

        sim.reset()
        sim.run(30.0)
        V2 = cell.outputs[0]
        SOC2 = cell.outputs[2]

        self.assertAlmostEqual(V1, V2, places=10)
        self.assertAlmostEqual(SOC1, SOC2, places=10)


# ISOTHERMAL HEAT LIMITATION ============================================================

class TestIsothermalHeatLimitation(unittest.TestCase):
    """Document that PyBaMM's isothermal model does not compute heat generation.

    The CellElectrical block uses thermal='isothermal', where PyBaMM zeroes out
    all heating variables. External thermal coupling via Q_heat requires a model
    with thermal='lumped' or 'x-full' instead.
    """

    def test_isothermal_q_heat_is_zero(self):
        cell = CellElectrical(initial_soc=1.0)
        I_src = Constant(5.0)
        T_src = Constant(298.15)
        sim = Simulation(
            blocks=[I_src, T_src, cell],
            connections=[
                Connection(I_src, cell["I"]),
                Connection(T_src, cell["T_cell"]),
            ],
            dt=1.0,
            Solver=ESDIRK43,
        )
        sim.run(10.0)
        self.assertEqual(cell.outputs[1], 0.0)


# COUPLED ELECTROTHERMAL + LUMPED THERMAL ===============================================

class TestCoupledSimulation(unittest.TestCase):
    """Test CellElectrothermal wired to external blocks in a full system."""

    def test_electrothermal_coupled_runs(self):
        """CellElectrothermal driven by constant current with external T_amb."""
        cell = CellElectrothermal(initial_soc=1.0)
        I_src = Constant(5.0)
        T_amb = Constant(298.15)

        sim = Simulation(
            blocks=[I_src, T_amb, cell],
            connections=[
                Connection(I_src, cell["I"]),
                Connection(T_amb, cell["T_amb"]),
            ],
            dt=1.0,
            Solver=ESDIRK43,
        )
        sim.run(60.0)

        #temperature should rise with 5A discharge
        T_final = cell.outputs[1]
        self.assertGreater(T_final, 298.15)
        self.assertLess(T_final, 400.0)

        #voltage should be reasonable
        V_final = cell.outputs[0]
        self.assertGreater(V_final, 3.0)
        self.assertLess(V_final, 4.3)

        #Q_heat should be nonzero for lumped thermal model
        self.assertGreater(cell.outputs[2], 0.0)


# REFERENCE COMPARISON AGAINST PYBAMM ==================================================

class TestReferenceComparison(unittest.TestCase):
    """Compare PathSim integration results against PyBaMM's native solver.

    This is the critical correctness test: for the same model, parameters,
    current, and duration, do both solvers agree on voltage and SOC?
    """

    def _run_pybamm_reference(self, thermal, initial_soc, I_app, T_amb, t_end, dt):
        """Run a PyBaMM simulation natively and return (V, SOC) at t_end."""
        model = pybamm.lithium_ion.SPMe(options={"thermal": thermal})
        pv = pybamm.ParameterValues("Chen2020")
        pv["Current function [A]"] = I_app
        pv["Ambient temperature [K]"] = T_amb

        sim = pybamm.Simulation(model, parameter_values=pv)
        sim.solve([0, t_end])
        sol = sim.solution

        V = float(sol["Terminal voltage [V]"].entries[-1])
        q_dis = float(sol["Discharge capacity [A.h]"].entries[-1])
        q_nom = float(pv["Nominal cell capacity [A.h]"])
        SOC = max(0.0, min(1.0, initial_soc - q_dis / q_nom))
        return V, SOC

    def _run_pathsim(self, cell_cls, initial_soc, I_app, T_amb, t_end, dt):
        """Run a PathSim simulation and return (V, SOC) at t_end."""
        cell = cell_cls(initial_soc=initial_soc)
        I_src = Constant(I_app)
        T_src = Constant(T_amb)

        #determine port name for temperature input
        t_port = "T_cell" if cell_cls is CellElectrical else "T_amb"

        sim = Simulation(
            blocks=[I_src, T_src, cell],
            connections=[
                Connection(I_src, cell["I"]),
                Connection(T_src, cell[t_port]),
            ],
            dt=dt,
            Solver=ESDIRK43,
        )
        sim.run(t_end)

        V = cell.outputs[0]
        soc_idx = 2 if cell_cls is CellElectrical else 3
        SOC = cell.outputs[soc_idx]
        return V, SOC

    def test_electrical_matches_pybamm(self):
        """PathSim isothermal cell should agree with PyBaMM within tolerance."""
        I_app, T_amb, soc, t_end, dt = 1.0, 298.15, 1.0, 60.0, 1.0

        V_ref, SOC_ref = self._run_pybamm_reference(
            "isothermal", soc, I_app, T_amb, t_end, dt,
        )
        V_ps, SOC_ps = self._run_pathsim(
            CellElectrical, soc, I_app, T_amb, t_end, dt,
        )

        self.assertAlmostEqual(V_ps, V_ref, delta=0.05,
            msg=f"Voltage mismatch: PathSim={V_ps:.4f} vs PyBaMM={V_ref:.4f}")
        self.assertAlmostEqual(SOC_ps, SOC_ref, delta=0.01,
            msg=f"SOC mismatch: PathSim={SOC_ps:.4f} vs PyBaMM={SOC_ref:.4f}")

    def test_electrothermal_matches_pybamm(self):
        """PathSim lumped-thermal cell should agree with PyBaMM within tolerance."""
        I_app, T_amb, soc, t_end, dt = 1.0, 298.15, 1.0, 60.0, 1.0

        V_ref, SOC_ref = self._run_pybamm_reference(
            "lumped", soc, I_app, T_amb, t_end, dt,
        )
        V_ps, SOC_ps = self._run_pathsim(
            CellElectrothermal, soc, I_app, T_amb, t_end, dt,
        )

        self.assertAlmostEqual(V_ps, V_ref, delta=0.05,
            msg=f"Voltage mismatch: PathSim={V_ps:.4f} vs PyBaMM={V_ref:.4f}")
        self.assertAlmostEqual(SOC_ps, SOC_ref, delta=0.01,
            msg=f"SOC mismatch: PathSim={SOC_ps:.4f} vs PyBaMM={SOC_ref:.4f}")


if __name__ == "__main__":
    unittest.main()
