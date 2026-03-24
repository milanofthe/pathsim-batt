#########################################################################################
##
##                              PyBaMM CELL BLOCKS
##                          (cells/pybamm_cell.py)
##
##                  Battery cell blocks wrapping PyBaMM models
##                    for use in the PathSim simulation framework
##
#########################################################################################

# IMPORTS ===============================================================================

import casadi
import numpy as np
import pybamm

from pathsim.blocks._block import Block


# HELPERS ===============================================================================

_DUMMY_INPUTS = {
    "Current function [A]": 0.0,
    "Ambient temperature [K]": 298.15,
    }


def _build_model(model, parameter_values, initial_soc, output_var_names):
    """Build and discretize a PyBaMM model.

    Uses a dummy CasadiSolver.set_up() to compile the RHS and Jacobian
    into CasADi functions. Then registers the requested output variables
    so they can be evaluated from the state vector.
    """

    sim = pybamm.Simulation(model, parameter_values=parameter_values)
    sim.build(initial_soc=initial_soc, inputs=_DUMMY_INPUTS)
    built = sim.built_model

    #compile RHS, Jacobians into CasADi functions
    dummy_solver = pybamm.CasadiSolver()
    dummy_solver.set_up(built, inputs=_DUMMY_INPUTS)

    #register output variables for post-processing from state vector
    for name in output_var_names:
        built.process_and_register_variable(name, built.variables[name])

    return built


# BASE ==================================================================================

class _CellBase(Block):
    """Shared base for PyBaMM cell blocks.

    Builds the PyBaMM model at construction time and exposes its discretized
    ODE system to PathSim's integration engine. The full electrochemical state
    vector is integrated by PathSim; output variables (voltage, temperature, etc.)
    are evaluated from the state in ``update()``.

    If the discretized model contains algebraic constraints (``len_alg > 0``),
    those are resolved internally via Newton iteration in ``update()``, making
    the block appear as a pure ODE to PathSim. For the default SPMe models,
    ``len_alg == 0`` so no algebraic solve is needed.

    Subclasses define port labels and implement ``_read_outputs()`` to map
    PyBaMM solution variables to block outputs.
    """

    #output variable names evaluated from state vector (set by subclasses)
    _output_var_names = ()

    def __init__(self, model, parameter_values, initial_soc, thermal_option,
                 output_variables):
        super().__init__()

        #store config
        self._initial_soc = float(initial_soc)
        self._extra_var_names = list(output_variables or [])
        self.extra_outputs = {}

        #model defaults
        if model is None:
            model = pybamm.lithium_ion.SPMe(options={"thermal": thermal_option})

        #parameter setup -- mark current and temperature as runtime inputs
        if parameter_values is None:
            parameter_values = pybamm.ParameterValues("Chen2020")
        parameter_values = parameter_values.copy()
        parameter_values["Current function [A]"] = "[input]"
        parameter_values["Ambient temperature [K]"] = "[input]"
        self._parameter_values = parameter_values

        #build and discretize
        all_var_names = list(self._output_var_names) + self._extra_var_names
        built = _build_model(model, parameter_values, initial_soc, all_var_names)

        #store compiled CasADi functions for RHS and Jacobian
        self._rhs_eval = built.rhs_eval
        self._jac_rhs_eval = built.jac_rhs_eval
        self._len_rhs = built.len_rhs
        self._len_alg = built.len_alg

        #store processed variable evaluators
        self._var_eval = built._variables_processed

        #algebraic (for DAE models)
        if self._len_alg > 0:
            self._alg_eval = built.algebraic_eval
            self._jac_alg_eval = built.jac_algebraic_eval

        #initial state vector
        y0 = np.asarray(built.concatenated_initial_conditions.evaluate(
            0.0, inputs=_DUMMY_INPUTS
            )).flatten()
        self.initial_value = y0[:self._len_rhs].copy()
        self._z = y0[self._len_rhs:].copy()
        self._z0 = self._z.copy()


    # -- PathSim protocol ---------------------------------------------------------------

    def __len__(self):
        return 0


    def reset(self):
        super().reset()
        self._z = self._z0.copy()
        self.extra_outputs = {}


    def update(self, t):
        """Resolve algebraic constraints and compute outputs.

        Called before ``step()`` and ``solve()`` at every solver stage.
        """
        if not self.engine:
            return

        #resolve algebraic constraints if present
        if self._len_alg > 0:
            self._solve_algebraic(t)

        #evaluate outputs from consistent state
        self._read_outputs(t)


    def solve(self, t, dt):
        """Advance implicit solver stage."""
        f, J = self._eval_rhs_and_jac(t)
        return self.engine.solve(f, J, dt)


    def step(self, t, dt):
        """Evaluate RHS and advance integration engine."""
        f = self._eval_rhs(t)
        return self.engine.step(f, dt)


    # -- helpers ------------------------------------------------------------------------

    def _pybamm_inputs(self):
        """Build PyBaMM input dict from current block inputs."""
        I = float(self.inputs[0])
        T = float(self.inputs[1]) or 298.15
        return {"Current function [A]": I, "Ambient temperature [K]": T}


    def _casadi_args(self, t):
        """Prepare CasADi arguments (t, y, inputs) for compiled functions."""
        t_cas = casadi.DM(t)
        y = np.concatenate([self.engine.state, self._z])
        y_cas = casadi.DM(y.reshape(-1, 1))
        inp = self._pybamm_inputs()
        inp_cas = casadi.DM([inp["Current function [A]"],
                             inp["Ambient temperature [K]"]])
        return t_cas, y_cas, inp_cas


    def _eval_rhs(self, t):
        """Evaluate RHS via compiled CasADi function, return numpy array."""
        t_cas, y_cas, inp_cas = self._casadi_args(t)
        f = self._rhs_eval(t_cas, y_cas, inp_cas)
        return np.asarray(f).flatten()


    def _eval_rhs_and_jac(self, t):
        """Evaluate RHS and Jacobian for implicit solvers."""
        t_cas, y_cas, inp_cas = self._casadi_args(t)
        f = np.asarray(self._rhs_eval(t_cas, y_cas, inp_cas)).flatten()
        J_full = np.asarray(self._jac_rhs_eval(t_cas, y_cas, inp_cas))
        #slice to differential states only if algebraic states present
        J = J_full[:, :self._len_rhs] if self._len_alg > 0 else J_full
        return f, J


    def _solve_algebraic(self, t, tol=1e-10, max_iter=10):
        """Newton iteration to solve g(x, z, u, t) = 0 for z."""
        x = self.engine.state
        inp = self._pybamm_inputs()
        inp_cas = casadi.DM([inp["Current function [A]"],
                             inp["Ambient temperature [K]"]])
        z = self._z.copy()

        for _ in range(max_iter):
            y = np.concatenate([x, z])
            y_cas = casadi.DM(y.reshape(-1, 1))
            t_cas = casadi.DM(t)

            g = np.asarray(self._alg_eval(t_cas, y_cas, inp_cas)).flatten()
            if np.linalg.norm(g) < tol:
                break

            J_full = np.asarray(self._jac_alg_eval(t_cas, y_cas, inp_cas))
            J_z = J_full[:, self._len_rhs:]
            z -= np.linalg.solve(J_z, g)

        self._z = z


    def _eval_var(self, name, t):
        """Evaluate a named PyBaMM variable at the current state."""
        y = np.concatenate([self.engine.state, self._z]).reshape(-1, 1)
        inp = self._pybamm_inputs()
        return float(np.asarray(
            self._var_eval[name].evaluate(t=t, y=y, inputs=inp)
            ).flatten()[-1])


    def _read_outputs(self, t):
        """Evaluate output variables from current state. Implemented by subclasses."""
        raise NotImplementedError


# BLOCKS ================================================================================

class CellElectrical(_CellBase):
    """Cell block -- electrical outputs only, external thermal coupling.

    PyBaMM runs with an isothermal assumption; PathSim is responsible for
    integrating the cell temperature ODE.  Wire ``Q_heat`` to a
    ``LumpedThermal`` (or similar) and feed its temperature output back
    to ``T_cell``.

    Parameters
    ----------
    model : pybamm.BaseBatteryModel or None
        PyBaMM lithium-ion model.  Defaults to ``SPMe(thermal="isothermal")``.
    parameter_values : pybamm.ParameterValues or None
        PyBaMM parameter set.  Defaults to ``Chen2020``.
    initial_soc : float
        Initial state of charge (0-1).  Default 1.0.
    output_variables : list[str] or None
        Extra PyBaMM variable names stored in ``block.extra_outputs`` after
        each step.

    Inputs
    ------
    I (0) : current [A], positive = discharge
    T_cell (1) : cell temperature [K] from external PathSim thermal block

    Outputs
    -------
    V (0) : terminal voltage [V]
    Q_heat (1) : X-averaged volumetric heat generation [W m-3]
    SOC (2) : state of charge (0-1)
    """

    _output_var_names = (
        "Terminal voltage [V]",
        "X-averaged total heating [W.m-3]",
        "Discharge capacity [A.h]",
        )

    input_port_labels = {"I": 0, "T_cell": 1}
    output_port_labels = {"V": 0, "Q_heat": 1, "SOC": 2}

    def __init__(self, model=None, parameter_values=None, initial_soc=1.0,
                 output_variables=None):
        super().__init__(model, parameter_values, initial_soc,
                         thermal_option="isothermal",
                         output_variables=output_variables)

    def _read_outputs(self, t):
        self.outputs[0] = self._eval_var("Terminal voltage [V]", t)
        self.outputs[1] = self._eval_var("X-averaged total heating [W.m-3]", t)

        #compute SOC from discharge capacity
        q_nom = float(self._parameter_values["Nominal cell capacity [A.h]"])
        q_dis = self._eval_var("Discharge capacity [A.h]", t)
        self.outputs[2] = max(0.0, min(1.0, self._initial_soc - q_dis / q_nom))

        for name in self._extra_var_names:
            self.extra_outputs[name] = self._eval_var(name, t)


class CellElectrothermal(_CellBase):
    """Cell block -- coupled electrical and thermal model.

    PyBaMM's built-in lumped thermal submodel integrates the cell temperature
    ODE internally.  Supply a time-varying ambient / coolant temperature via
    ``T_amb`` to couple to a pack-level thermal model.

    Parameters
    ----------
    model : pybamm.BaseBatteryModel or None
        PyBaMM lithium-ion model.  Defaults to ``SPMe(thermal="lumped")``.
    parameter_values : pybamm.ParameterValues or None
        PyBaMM parameter set.  Defaults to ``Chen2020``.
    initial_soc : float
        Initial state of charge (0-1).  Default 1.0.
    output_variables : list[str] or None
        Extra PyBaMM variable names stored in ``block.extra_outputs`` after
        each step.

    Inputs
    ------
    I (0) : current [A], positive = discharge
    T_amb (1) : ambient / coolant temperature [K]

    Outputs
    -------
    V (0) : terminal voltage [V]
    T (1) : cell temperature [K] (computed by PyBaMM)
    Q_heat (2) : X-averaged volumetric heat generation [W m-3]
    SOC (3) : state of charge (0-1)
    """

    _output_var_names = (
        "Terminal voltage [V]",
        "X-averaged cell temperature [K]",
        "X-averaged total heating [W.m-3]",
        "Discharge capacity [A.h]",
        )

    input_port_labels = {"I": 0, "T_amb": 1}
    output_port_labels = {"V": 0, "T": 1, "Q_heat": 2, "SOC": 3}

    def __init__(self, model=None, parameter_values=None, initial_soc=1.0,
                 output_variables=None):
        super().__init__(model, parameter_values, initial_soc,
                         thermal_option="lumped",
                         output_variables=output_variables)

    def _read_outputs(self, t):
        self.outputs[0] = self._eval_var("Terminal voltage [V]", t)
        self.outputs[1] = self._eval_var("X-averaged cell temperature [K]", t)
        self.outputs[2] = self._eval_var("X-averaged total heating [W.m-3]", t)

        #compute SOC from discharge capacity
        q_nom = float(self._parameter_values["Nominal cell capacity [A.h]"])
        q_dis = self._eval_var("Discharge capacity [A.h]", t)
        self.outputs[3] = max(0.0, min(1.0, self._initial_soc - q_dis / q_nom))

        for name in self._extra_var_names:
            self.extra_outputs[name] = self._eval_var(name, t)


Cell = CellElectrothermal
