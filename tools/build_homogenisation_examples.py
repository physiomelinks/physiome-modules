"""
Builds the homogenisation system-model pairs (system_models/homogenisation/): for each pair, a fine model
and a coarse model of the same physical object, so that the coarse level's derived parameters can be
checked against the finer level (physiome_modules_testing.homogenisation, system_homogenisation_test).

Every volume is diffusion_volume's tissue_diffusion_volume (Michaelis-Menten O2 consumption) and every face
tissue_diffusion_face. The surroundings are a well-mixed bath: one volume of 1 m^3 with no consumption,
so its concentration is fixed to within ~1e-13 mM over a run. Only in-plane faces exchange; the top and
bottom of the 2D sheet (depth DEPTH) are insulated.

  level 0 -> 1  cell_disc_fv      a disc cell (radius R) meshed into N_RINGS concentric finite volumes
                cell_disc_lumped  the same cell as one well-mixed volume. Its face to the bath uses the
                                  derived effective distance d_eff = R/4: for uniform consumption q the
                                  steady profile is C(r) = C_s - q (R^2 - r^2)/(4 sigma), whose area mean
                                  C_s - q R^2/(8 sigma) a single volume reproduces with J = sigma A (C_s - C)/d_eff,
                                  A = 2 pi R DEPTH, J = q pi R^2 DEPTH  =>  d_eff = R/4.
  level 1 -> 2  tissue_square_cells    an N_SIDE x N_SIDE patch of square cells (one volume per cell, faces at
                                       half-widths: the cell level), exposed to the bath on all four sides
                tissue_square_lumped   the same patch as one tissue volume. The continuum gives d_eff = 4 m L
                                       (m = 0.0351442, the mean of u for -lap(u) = 1 on the unit square with u = 0
                                       on its boundary), but the 8 x 8 cell level is discrete and differs from the
                                       continuum by ~6%, so d_eff is calibrated to the cell level instead.
                tissue_square_cells_two_baths  the same patch of cells between a left and a right bath at different
                                       O2, each exposed face shared between them by its place across the patch
                tissue_square_groups_two_baths  the same patch as N_GROUPS volumes, each a group of cells alike in depth
                                       and in side. The conductances between the groups and to the baths are fitted,
                                       none below zero, to the cell level's steady response to several patterns of
                                       uptake and bath O2 (fit_groups); the consumption law is not used in the fit.

Upscaling rule: use the derived formula where it reproduces the finer level's mean deficit (uniform
consumption, linear problem) to 1%; otherwise calibrate to the finer level. Both values are recorded in the
coarse spec's homogenisation.upscaling.

Each model's spec gets invariants for mass conservation (consumption and bath exchange accounted, i.e.
zero mass loss) and the second law (every face's dissipation J ln(C_up/C_down) >= 0). The first law
(enthalpy) is covered by mass conservation here: ideal diffusion of a dilute solute releases no heat and
no thermal domain is modelled, so enthalpy is conserved exactly when mass is. The coarse spec of each pair
gets a `homogenisation:` section. Rewrites module arrays, parameters and specs.

    python tools/build_homogenisation_examples.py
"""
import os
import sys

import numpy as np
import yaml
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physiome_modules_testing import module_array  # noqa: E402
from physiome_modules_testing.system import parameters_path  # noqa: E402
from parameter_files import write_model_parameters  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'system_models', 'homogenisation')
MODULES = os.path.join(REPO, 'modules')
SIGMA = 2.41e-9          # m2/s, tissue O2 diffusivity (Secomb 2020, Table 1), as build_diffusion_examples
DEPTH = 2.0e-5           # m, depth of the 2D sheet
C_BATH = 0.2             # mM, air-saturated water at ~37 C
BATH_V = 1.0             # m3: the bath's concentration is effectively fixed
M_DEFAULT = -0.0558      # mM/s, tissue_diffusion_volume default instance (CelayaAlcala2021)
C50 = 0.0133             # mM, default instance
R_CELL = 1.0e-5          # m, disc cell radius (20 um cell)
N_RINGS = 32
L_CELL = 2.0e-5          # m, square cell side
N_SIDE = 8               # cells per side of the tissue patch
N_GROUPS = 6             # volumes standing for the patch between two baths
SQUARE_MEAN = 0.0351442  # mean of u, -lap u = 1 on the unit square, u = 0 on the boundary

# Parameters swept in both models of a pair: each name is a glob over the parameters file.
SWEEP_PARAMETERS = {
    'bath_O2': {'pattern': 'bath/C_P_init', 'units': 'millimolar'},
    'M': {'pattern': 'c*/M', 'units': 'millimolar_per_s'},
}
MEAN_O2 = 'mean O2 concentration (mM)'
SWEEP_POINTS = [
    {'bath_O2': 0.2, 'M': M_DEFAULT},
    {'bath_O2': 0.3, 'M': M_DEFAULT},
    {'bath_O2': 0.05, 'M': M_DEFAULT},
    {'bath_O2': 0.02, 'M': M_DEFAULT},
    {'bath_O2': 0.2, 'M': -0.02},
    {'bath_O2': 0.2, 'M': -0.15},
]
# The same between two baths: alike, and either one at a tenth of the other.
TWO_BATH_SWEEP_PARAMETERS = {
    'left_O2': {'pattern': 'bath_left/C_P_init', 'units': 'millimolar'},
    'right_O2': {'pattern': 'bath_right/C_P_init', 'units': 'millimolar'},
    'M': SWEEP_PARAMETERS['M'],
}
TWO_BATH_SWEEP_POINTS = [{'left_O2': left, 'right_O2': right, 'M': m} for left, right, m in [
    (0.2, 0.2, M_DEFAULT), (0.05, 0.05, M_DEFAULT), (0.2, 0.2, -0.15),
    (0.2, 0.02, M_DEFAULT), (0.02, 0.2, M_DEFAULT), (0.3, 0.03, M_DEFAULT), (0.05, 0.005, M_DEFAULT),
    (0.2, 0.02, -0.02), (0.2, 0.02, -0.15)]]


# The check of a pair, in relaxation times of the coarse volume: the transient is the first RELAXATION_TIMES, the
# steady state is at STEADY_RELAXATION_TIMES. The limits apply where the tissue is not too depleted.
RELAXATION_TIMES = 5
STEADY_RELAXATION_TIMES = 40
STEADY_STATE_TOL = 0.01
TRANSIENT_NRMSE_TOL = 0.075
MAX_DEPLETION = 0.25     # (bath - mean)/mean at steady state


# ---------------------------------------------------------------- meshes
def disc_fv():
    '''Concentric rings: ring 0 is the central disc (node at the centre), ring i>0 has its node mid-ring.'''
    dr = R_CELL / N_RINGS
    edges = [i * dr for i in range(N_RINGS + 1)]
    nodes = [0.0] + [0.5 * (edges[i] + edges[i + 1]) for i in range(1, N_RINGS)]
    cells = {f'c{i}': {'V': np.pi * (edges[i + 1] ** 2 - edges[i] ** 2) * DEPTH} for i in range(N_RINGS)}
    faces = [(f'c{i}', f'c{i + 1}', 2 * np.pi * edges[i + 1] * DEPTH, edges[i + 1] - nodes[i], nodes[i + 1] - edges[i + 1])
             for i in range(N_RINGS - 1)]
    exposed = [(f'c{N_RINGS - 1}', 2 * np.pi * R_CELL * DEPTH, R_CELL - nodes[-1])]
    return cells, faces, exposed


def disc_lumped():
    cells = {'c0': {'V': np.pi * R_CELL ** 2 * DEPTH}}
    return cells, [], [('c0', 2 * np.pi * R_CELL * DEPTH, R_CELL / 4)]


def square_cells():
    cells = {f'c{i}_{j}': {'V': L_CELL * L_CELL * DEPTH} for i in range(N_SIDE) for j in range(N_SIDE)}
    faces, exposed = [], []
    for i in range(N_SIDE):
        for j in range(N_SIDE):
            if i + 1 < N_SIDE:
                faces.append((f'c{i}_{j}', f'c{i + 1}_{j}', L_CELL * DEPTH, L_CELL / 2, L_CELL / 2))
            if j + 1 < N_SIDE:
                faces.append((f'c{i}_{j}', f'c{i}_{j + 1}', L_CELL * DEPTH, L_CELL / 2, L_CELL / 2))
            sides = (i == 0) + (i == N_SIDE - 1) + (j == 0) + (j == N_SIDE - 1)
            if sides:
                exposed.append((f'c{i}_{j}', sides * L_CELL * DEPTH, L_CELL / 2))
    return cells, faces, exposed


def square_cells_two_baths():
    '''The same patch between a left and a right bath: each exposed face is split between them by its cell's place
    across the patch, so the level outside falls linearly from one side to the other.'''
    cells, faces, exposed = square_cells()
    split = []
    for name, area, d in exposed:
        right = (int(name[1:].split('_')[0]) + 0.5) / N_SIDE
        split += [(name, (1 - right) * area, d, 'bath_left'), (name, right * area, d, 'bath_right')]
    return cells, faces, split


def square_lumped(d_eff=None):
    side = N_SIDE * L_CELL
    return {'c0': {'V': side * side * DEPTH}}, [], [('c0', 4 * side * DEPTH, d_eff or 4 * SQUARE_MEAN * side)]


# ---------------------------------------------------------------- numerical check of the derivations
def network(cells, faces, exposed):
    '''The mesh as (V, K, G) with the diffusivity left out: V dc/dt = sigma (G c_bath - K c) + V q, one column of G
    per bath, in order of appearance.'''
    idx = {n: k for k, n in enumerate(cells)}
    baths = list(dict.fromkeys(e[3:] for e in exposed))
    K, G = np.zeros((len(cells), len(cells))), np.zeros((len(cells), len(baths)))
    for a, c, area, da, dc in faces:
        g = area / (da + dc)
        K[idx[a], idx[a]] += g
        K[idx[c], idx[c]] += g
        K[idx[a], idx[c]] -= g
        K[idx[c], idx[a]] -= g
    for a, area, d, *bath in exposed:
        K[idx[a], idx[a]] += area / d
        G[idx[a], baths.index(tuple(bath))] += area / d
    return np.array([c['V'] for c in cells.values()]), K, G


def steady_linear(cells, faces, exposed):
    '''Steady state with uniform unit consumption, unit diffusivity and the bath at 0: the volume-weighted mean deficit
    below the bath (positive).'''
    V, K, _ = network(cells, faces, exposed)
    return float(np.dot(V, np.linalg.solve(K, V)) / V.sum())


def calibrated_distance(fine, coarse):
    '''Effective distance that makes the coarse volume reproduce the fine level's mean deficit exactly
    (uniform consumption, linear problem): deficit = q V d / (sigma A).'''
    cells, _, exposed = coarse
    (V,) = [c['V'] for c in cells.values()]
    (area,) = [e[1] for e in exposed]
    return steady_linear(*fine) * area / V


def relaxation_time(coarse):
    '''How fast the slowest pattern of the coarse volumes approaches the baths without consumption; V d / (sigma A)
    for one volume.'''
    V, K, _ = network(*coarse)
    return float(1 / (SIGMA * np.linalg.eigvals(K / V[:, None]).real.min()))


def group_cells(fine, n_groups):
    '''Splits the cells into groups alike in depth (the deficit when every cell takes up the same) and in side (the
    share of the last bath): k-means from a Ward start. Returns each group's cell indices.'''
    V, K, G = network(*fine)
    depth = np.linalg.solve(K, V)
    features = np.column_stack([depth / depth.mean(), 2 * np.linalg.solve(K, G)[:, -1]])
    label = fcluster(linkage(features, 'ward'), n_groups, 'maxclust')
    for _ in range(50):
        centres = np.array([features[label == g].mean(0) for g in np.unique(label)])
        label = ((features[:, None] - centres) ** 2).sum(2).argmin(1)
    return [np.flatnonzero(label == g) for g in np.unique(label)]


def fit_groups(fine, groups):
    '''Conductances between the groups and to the baths, none below zero, that best carry the cell level's steady flows
    at its group means (non-negative least squares). The load cases: every cell taking up the same (weight 30); less
    uptake where deeper, uptake following either bath, and no uptake with either bath raised (10 each); one group taking
    up alone (1 each). Returns {(i, j): conductance} and an array of groups x baths, diffusivity left out.'''
    V, K, G = network(*fine)
    n, k, n_baths = len(V), len(groups), G.shape[1]
    resistance, from_bath = np.linalg.inv(K), np.linalg.solve(K, G)
    mean = np.array([np.isin(np.arange(n), g) / len(g) for g in groups])
    largest = np.linalg.inv(mean @ resistance @ mean.T).diagonal().max()   # scales the cases without uptake
    even, still = np.ones(n), np.zeros(n_baths)
    depth = resistance @ even
    loads = [(even, still, 30.0), (1 - 0.5 * depth / depth.max(), still, 10.0)]
    for b in range(n_baths):
        loads += [(from_bath[:, b], still, 10.0), (0 * even, np.eye(n_baths)[b], 10.0)]
    loads += [(np.isin(np.arange(n), g).astype(float), still, 1.0) for g in groups]
    pairs = [(i, j) for i in range(k) for j in range(i)]
    rows, flows = [], []
    for uptake, bath, weight in loads:
        c = mean @ (from_bath @ bath - resistance @ uptake)
        flow = np.array([uptake[g].sum() for g in groups])
        scale = weight / (np.abs(flow).max() if flow.any() else largest)
        M = np.zeros((k, len(pairs) + n_baths * k))
        for e, (i, j) in enumerate(pairs):
            M[i, e], M[j, e] = c[j] - c[i], c[i] - c[j]
        for b in range(n_baths):
            M[range(k), range(len(pairs) + b * k, len(pairs) + (b + 1) * k)] = bath[b] - c
        rows.append(M * scale)
        flows.append(flow * scale)
    M = np.vstack(rows)
    size = np.linalg.norm(M, axis=0)
    g = nnls(M / size, np.hstack(flows), maxiter=20000)[0] / size
    g[g < 1e-6 * g.max()] = 0
    return dict(zip(pairs, map(float, g))), g[len(pairs):].reshape(n_baths, k).T


def square_groups_two_baths():
    '''The patch between two baths as N_GROUPS volumes: each conductance above zero is a face at the cell mesh's
    distances, with the area that gives it.'''
    fine = square_cells_two_baths()
    groups = group_cells(fine, N_GROUPS)
    V = network(*fine)[0]
    links, to_bath = fit_groups(fine, groups)
    baths = list(dict.fromkeys(e[3] for e in fine[2]))
    cells = {f'c{i}': {'V': float(V[g].sum())} for i, g in enumerate(groups)}
    faces = [(f'c{i}', f'c{j}', g * L_CELL, L_CELL / 2, L_CELL / 2) for (i, j), g in links.items() if g > 0]
    exposed = [(f'c{i}', float(to_bath[i, b]) * L_CELL / 2, L_CELL / 2, bath) for i in range(len(groups))
               for b, bath in enumerate(baths) if to_bath[i, b] > 0]
    return cells, faces, exposed


def upscale(name, fine, derived):
    '''Derived where the formula reproduces the finer level to 1%, calibrated to the finer level where not.'''
    calibrated = calibrated_distance(fine, derived)
    d_derived = derived[2][0][2]
    rel = abs(d_derived - calibrated) / calibrated
    use = 'derived' if rel < 0.01 else 'calibrated'
    print(f'{name}: d_eff derived {d_derived:.6g} m, calibrated to the fine level {calibrated:.6g} m '
          f'(differ by {rel:.2%}) -> using {use}')
    return {'derived_m': d_derived, 'calibrated_m': calibrated, 'relative_difference': rel, 'used': use,
            'value_m': d_derived if use == 'derived' else calibrated}


# ---------------------------------------------------------------- writing
def write(model, description, cells, faces, exposed, sim_time, homogenisation=None, baths=None):
    '''Writes a system model. `exposed` faces are (cell, area, distance) to the one bath, or (cell, area, distance,
    bath) with `baths`, {name: O2 concentration}.'''
    baths = baths or {'bath': C_BATH}
    d = os.path.join(OUT, model)
    os.makedirs(d, exist_ok=True)
    rows = []
    params = [['sigma_diff', 'm2_per_s', SIGMA, 'secomb2020mass; Table 1 tissue O2 diffusivity 2410 um^2/s']]
    all_faces = [(a, c, area, da, dc, f'f{k}') for k, (a, c, area, da, dc) in enumerate(faces)]
    all_faces += [(*(bath or ['bath']), a, area, 0.0, dist, f'e{k}') for k, (a, area, dist, *bath) in enumerate(exposed)]

    def add_volume(name, V, c0, m, ref):
        inp = [f[5] for f in all_faces if f[1] == name]
        out = [f[5] for f in all_faces if f[0] == name]
        rows.append([name, 'Fang2008_v01', 'tissue_diffusion_volume', ' '.join(inp), ' '.join(out), 'default'])
        params.extend([[f'{name}/C_P_init', 'millimolar', c0, ref],
                       [f'{name}/V_P', 'm3', V, ref],
                       [f'{name}/flux_c', 'mol_per_s', 0, 'no capillary supply'],
                       [f'{name}/M', 'millimolar_per_s', m, ref],
                       [f'{name}/C50', 'millimolar', C50, 'CelayaAlcala2021 via the default instance']])

    for name, c0 in baths.items():
        add_volume(name, BATH_V, c0, 0, 'homogenisation example: well-mixed bath, no consumption')
    for name, c in cells.items():
        # Cells start empty, so each run also contains the transient (an initial-condition step).
        add_volume(name, c['V'], 0, M_DEFAULT, 'homogenisation example: geometry and default consumption')
    for a, c, area, da, dc, fname in all_faces:
        kind = 'derived effective distance (see tools/build_homogenisation_examples.py)' \
            if a in baths and model.endswith('lumped') else 'mesh geometry'
        rows.append([fname, 'Fang2008_v01', 'tissue_diffusion_face', a, c, 'default'])
        params += [[f'{fname}/A_f', 'm2', area, 'mesh geometry: face area'],
                   [f'{fname}/d_up', 'metre', da, kind],
                   [f'{fname}/d_down', 'metre', dc, kind],
                   [f'{fname}/open_flag', 'dimensionless', 1, 'open face']]
    array = module_array.write_records(os.path.join(d, f'{model}_module_array.json'), module_array.from_rows(rows))
    write_model_parameters(parameters_path(d), [dict(zip(('variable_name', 'units', 'value', 'data_reference'),
                                                         map(str, r))) for r in params], array, [MODULES])

    vols = ' + '.join(f'{c["V"]!r}*{n}__C_P' for n, c in cells.items())
    cons = ' + '.join(f'{c["V"]!r}*{n}__M_reduced' for n, c in cells.items())
    supply = ' + '.join(f'{f[5]}__J' for f in all_faces if f[0] in baths)
    invariants = [
        {'description': 'mass conservation (zero loss): over every output step the amount in the cells, A = sum V C, '
                        'changes by the integral of f = supply + sum V M_reduced. That integral is the trapezoid '
                        'to within 0.5 dt |f(t+dt) - f(t)| where f is monotone over the step; the check allows '
                        'twice that, dt |f(t+dt) - f(t)|, plus 1e-6 of max |A|, so a transient faster than the '
                        'output step (the cells start empty) is bounded rather than failed',
         'expr': f'(lambda A, f: np.all(np.abs(np.diff(A) - 0.5*np.diff(t)*(f[1:] + f[:-1])) '
                 f'<= np.diff(t)*np.abs(np.diff(f)) + 1e-6*np.max(np.abs(A))))'
                 f'({vols}, {supply} + {cons})'},
        {'description': 'second law: every face dissipates, J ln(C_up/C_down) >= 0 (using the connected volumes, so '
                        'it also checks the couplings)',
         'expr': ' and '.join(f'np.all({f[5]}__J*(np.log(np.maximum({f[0]}__C_P, 1e-300)) - '
                              f'np.log(np.maximum({f[1]}__C_P, 1e-300))) >= -1e-30)' for f in all_faces)},
    ]
    spec = {
        'model': model, 'category': 'homogenisation', 'reviewed': False,
        'description': description,
        'sim_time': sim_time, 'pre_time': 0.0, 'dt': 0.01,
        'solver_info': {'rtol': 1e-10, 'atol': 1e-16},
        'equivalence': {'status': 'not_applicable',
                        'reason': 'a homogenisation example built from this library '
                                  '(tools/build_homogenisation_examples.py); there is no circulatory_autogen original'},
        'invariants': invariants,
        'notes': ['Built by tools/build_homogenisation_examples.py: re-run it after changing the geometry.',
                  'First law: ideal diffusion releases no heat and no thermal domain is modelled, so enthalpy is '
                  'conserved exactly when mass is (the mass invariant).'],
    }
    if homogenisation:
        spec['homogenisation'] = homogenisation
    with open(os.path.join(d, f'{model}_system.yaml'), 'w') as f:
        yaml.safe_dump(spec, f, sort_keys=False, width=120)


def homogenisation_spec(fine_model, level, fine_cells, coarse, derivation, upscaling, baths='bath/C_P',
                        parameters=SWEEP_PARAMETERS, points=SWEEP_POINTS):
    def weights(cells):
        total_v = sum(c['V'] for c in cells.values())
        return [[f'{n}/C_P', c['V'] / total_v] for n, c in cells.items()]
    return {
        'fine': f'homogenisation/{fine_model}',
        'level': level,
        'derivation': derivation,
        'upscaling': {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in upscaling.items()},
        'quantities': [
            {'name': MEAN_O2,
             'fine': {'weighted_mean': weights(fine_cells)},
             'coarse': {'weighted_mean': weights(coarse[0])}},
            {'name': 'total uptake from the bath (mol/s)',
             'fine': {'sum_matching': 'e*/J'},
             'coarse': {'sum_matching': 'e*/J'}},
        ],
        'window': {'bath': baths, 'mean': MEAN_O2, 'relaxation_time_s': relaxation_time(coarse),
                   'relaxation_times': RELAXATION_TIMES, 'steady_relaxation_times': STEADY_RELAXATION_TIMES,
                   'max_depletion': MAX_DEPLETION},
        'steady_state_tol': STEADY_STATE_TOL,
        'transient_nrmse_tol': TRANSIENT_NRMSE_TOL,
        'sweep': {'parameters': parameters, 'points': points},
    }


def main():
    disc_up = upscale('disc (level 0 -> 1)', disc_fv(), disc_lumped())
    square_up = upscale('square (level 1 -> 2)', square_cells(), square_lumped())
    disc_cells = disc_fv()[0]
    write('cell_disc_fv', f'Level 0: a {2e6 * R_CELL:g} um disc cell meshed into {N_RINGS} concentric finite volumes '
          f'({1e6 * DEPTH:g} um deep), consuming O2 in a bath.', *disc_fv(), sim_time=1.0)
    write('cell_disc_lumped', 'Level 1: the same disc cell as one well-mixed volume; face to the bath at the derived '
          'effective distance R/4.', *disc_lumped(), sim_time=1.0,
          homogenisation=homogenisation_spec('cell_disc_fv', '0->1', disc_cells, disc_lumped(),
                                             'd_eff = R/4 from the steady profile of uniform consumption in a disc',
                                             disc_up))
    square = square_cells()[0]
    side_um = N_SIDE * L_CELL * 1e6
    square_coarse = square_lumped(square_up['value_m'])
    write('tissue_square_cells', f'Level 1: a {side_um:g} um square patch of {N_SIDE}x{N_SIDE} cells (one volume per '
          'cell) consuming O2, bath on all four sides.', *square_cells(), sim_time=60.0)
    write('tissue_square_cells_two_baths', 'Level 1: the same patch between two baths, the right one at a tenth of the '
          'left one\'s O2; each exposed face is shared between them by its place across the patch.',
          *square_cells_two_baths(), sim_time=60.0, baths={'bath_left': C_BATH, 'bath_right': C_BATH / 10})
    groups = square_groups_two_baths()
    write('tissue_square_groups_two_baths', f'Level 2: the patch between two baths as {N_GROUPS} volumes, each a group of '
          'cells alike in depth and in side; conductances fitted to the cell level, none below zero.', *groups,
          sim_time=60.0, baths={'bath_left': C_BATH, 'bath_right': C_BATH / 10},
          homogenisation=homogenisation_spec(
              'tissue_square_cells_two_baths', '1->2', square, groups,
              'groups by k-means on depth and side; conductances by non-negative least squares on the cell level\'s '
              'linear responses (fit_groups)',
              {'used': 'calibrated', 'groups': N_GROUPS, 'faces': len(groups[1]) + len(groups[2])},
              baths=['bath_left/C_P', 'bath_right/C_P'], parameters=TWO_BATH_SWEEP_PARAMETERS,
              points=TWO_BATH_SWEEP_POINTS))
    write('tissue_square_lumped', 'Level 2: the same patch as one homogenised tissue volume; face to the bath at an '
          f'effective distance {square_up["used"]} from the cell level (continuum formula 4 m L, m = 0.0351442).',
          *square_coarse, sim_time=60.0,
          homogenisation=homogenisation_spec('tissue_square_cells', '1->2', square, square_coarse,
                                             'continuum: d_eff = 4 m L, m = mean of the unit-square Poisson solution; '
                                             'the discrete cell level differs, so d_eff is calibrated to it', square_up))


if __name__ == '__main__':
    main()
