"""
Homogenisation checks: a coarse system model against the fine one it stands in for.

The coarse model's spec has a `homogenisation:` section:

  fine                   the fine model's id
  quantities             what is compared, each with a `fine` and a `coarse` reading of the outputs:
                         {weighted_mean: [[output, weight], ...]} or {sum_matching: <glob over outputs>}
  window                 {bath: <output, or a list of them: their mean>, mean: <quantity name>, relaxation_time_s,
                         relaxation_times, steady_relaxation_times, max_depletion}
  steady_state_tol       the limit on each quantity's relative error at the end of the run
  transient_nrmse_tol    the limit on each quantity's error in the transient
  sweep                  {parameters: {name: {pattern: <instance glob>/<parameter>}}, points: [{name: value}]}

At every sweep point both models run from their initial state for `steady_relaxation_times` of the coarse model's
relaxation time. The transient error is measured over the first `relaxation_times` of them, so the transient fills
it: the root mean square difference over the range of the fine model's values (NRMSE). The coarse model is only
meant for tissue that is not too depleted, so the limits apply where the depletion, (bath - mean)/mean in the fine
model at steady state, is below `max_depletion`; the errors at the other points are recorded, not limited.
"""
import contextlib
import fnmatch
import io
import json
import os

import numpy as np

from physiome_modules_testing import system as systems

STEPS_PER_RELAXATION_TIME = 200


def read(reading, out):
    '''A quantity's time course from a model's outputs.'''
    if 'weighted_mean' in reading:
        return sum(w * out(name) for name, w in reading['weighted_mean'])
    matching = fnmatch.filter(out.names, reading['sum_matching'])
    if not matching:
        raise KeyError(f'no output matches {reading["sum_matching"]!r}')
    return sum(out(name) for name in matching)


def nrmse(fine, coarse):
    return float(np.sqrt(np.mean((coarse - fine) ** 2)) / np.ptp(fine))


class Model:
    '''A system model generated once and run at any number of parameter values. Calling it with an output's
    name ("<instance>/<variable>") gives that output's time course in the last run.'''

    def __init__(self, system, sim_time, dt, work_dir):
        from libcuflynx.solver_wrappers import get_simulation_helper
        self.id = system.id
        path = systems.generate(system, work_dir)
        with contextlib.redirect_stdout(io.StringIO()):
            self.helper = get_simulation_helper(model_path=path, solver='CVODE_myokit', model_type='cellml', dt=dt,
                                                sim_time=sim_time, solver_info=system.spec['solver_info'], pre_time=0.0)
        self.names = [n.replace('_module.', '/', 1) for n in self.helper.get_all_variable_names() if '_module.' in n]
        with open(system.parameters_path) as f:
            self.parameters = [f'{instance}/{name}' for instance, values in json.load(f).items()
                               if isinstance(values, dict) for name in values]

    def run(self, values):
        '''Runs from the initial state with {"<instance glob>/<parameter>": value} set.'''
        for pattern, value in values.items():
            names = fnmatch.filter(self.parameters, pattern)
            if not names:
                raise KeyError(f'{self.id}: no parameter matches {pattern!r}')
            self.helper.set_param_vals([[n] for n in names], [value] * len(names))
        self.helper.reset_states()   # re-derives the initial values the parameters set
        with contextlib.redirect_stdout(io.StringIO()):
            self.helper.run()

    def __call__(self, name):
        return np.asarray(self.helper.get_results([[name]], flatten=True)[0], dtype=float).ravel()


def compare_levels(coarse, work_dir, points=None, coarse_values=None):
    '''One row per sweep point: {point, depletion, limited, steady: {quantity: relative error},
    transient: {quantity: NRMSE}, ok}. coarse_values: parameters set in the coarse model only.'''
    spec = coarse.spec['homogenisation']
    window, tau = spec['window'], spec['window']['relaxation_time_s']
    times = window['steady_relaxation_times'] * tau, tau / STEPS_PER_RELAXATION_TIME
    fine_model = Model(systems.load_system(spec['fine']), *times, os.path.join(work_dir, 'fine'))
    coarse_model = Model(coarse, *times, os.path.join(work_dir, 'coarse'))
    transient = slice(window['relaxation_times'] * STEPS_PER_RELAXATION_TIME + 1)
    rows = []
    for point in points or spec['sweep']['points']:
        values = {spec['sweep']['parameters'][name]['pattern']: v for name, v in point.items()}
        fine_model.run(values)
        coarse_model.run({**values, **(coarse_values or {})})
        courses = {q['name']: (read(q['fine'], fine_model), read(q['coarse'], coarse_model)) for q in spec['quantities']}
        mean = courses[window['mean']][0][-1]
        bath = np.mean([fine_model(name)[-1] for name in np.atleast_1d(window['bath'])])
        depletion = float((bath - mean) / mean)
        steady = {name: float(c[-1] / f[-1] - 1) for name, (f, c) in courses.items()}
        errors = {name: nrmse(f[transient], c[transient]) for name, (f, c) in courses.items()}
        limited = depletion < window['max_depletion']
        rows.append({'point': point, 'depletion': depletion, 'limited': limited, 'steady': steady, 'transient': errors,
                     'ok': not limited or (all(abs(e) <= spec['steady_state_tol'] for e in steady.values())
                                           and all(e <= spec['transient_nrmse_tol'] for e in errors.values()))})
    return rows


def describe(row):
    point = ', '.join(f'{k} {v:g}' for k, v in row['point'].items())
    errors = '; '.join(f'{name}: steady {e:+.2%}, transient {row["transient"][name]:.1%}' for name, e in row['steady'].items())
    return f'{point}: depletion {row["depletion"]:.2f}{"" if row["limited"] else " (outside the limit)"}; {errors}'
