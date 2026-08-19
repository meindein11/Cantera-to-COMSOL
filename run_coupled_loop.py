"""
run_coupled_loop.py

ASSUMES the .mph file passed via --model already has, configured by hand
exactly as you've proven working manually:
  - the Interpolation function nodes (Q_interp, T_interp, Y_H2_interp,
    Y_O2_interp, Y_OH_interp, Y_H2O_interp by default) pointing at
    cantera_result_for_comsol.csv
  - the Heat Transfer in Solids physics interface and mesh
  - an initial Time Dependent study step
  - a "Point Evaluation" node (Results > Derived Values > Point
    Evaluation, expression 'T') covering exactly your evaluation points,
    labeled to match --eval-node (default 'pyloop_T_eval') - see the
    TODO in evaluate_temperature_at_points() for why this script can't
    create/configure that node's point locations for you
  - a Transport of Diluted Species physics interface (species H2, O2,
    OH, H2O) and a second Point Evaluation node, expressions H2, O2, OH,
    H2O (mol/m^3), covering the same points, labeled to match
    --species-eval-node (default 'pyloop_species_eval')

This script does NOT create or configure any physics, geometry, mesh,
interpolation, or point-evaluation nodes. It ONLY automates the
refresh-extend-recompute cycle you've been doing by hand: read T at your
evaluation points -> run compute_source_terms() per point -> write a
fresh cantera_result_for_comsol.csv -> tell COMSOL to reload the
Interpolation nodes from that CSV -> extend the Time Dependent study's
time range -> resolve. If the .mph file doesn't already have the above
set up, this script will fail loudly rather than attempt to build it.

Several COMSOL/mph API calls below are marked "# TODO: VERIFY". Most of
this WAS tested against a real, live Comsol 6.4 session via mph 1.3.1
(found running locally in this environment) using throwaway blank test
models - see each function's docstring for exactly what was confirmed
working, what was confirmed NOT to work (and why), and what remains
genuinely unverified because it needs your actual geometry/physics/
solution to test against, which wasn't available here.
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import cantera as ct

try:
    import mph
except ImportError:
    print(
        "[run_coupled_loop] the 'mph' package is required (pip install mph), "
        "and a local Comsol installation must be available for mph.start() "
        "to connect to."
    )
    sys.exit(1)

import write_comsol_state
import run_roundtrip_test

_MODULE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "Plasma-assisted ignition surrogate using OH radical seeding.py",
)

DEFAULT_MECH = "h2o2.yaml"
DEFAULT_CSV_PATH = "cantera_result_for_comsol.csv"
DEFAULT_INTERP_LABELS = [
    "Q_interp", "T_interp", "Y_H2_interp", "Y_O2_interp", "Y_OH_interp", "Y_H2O_interp",
]
DEFAULT_SPECIES_EVAL_NODE = "pyloop_species_eval"
DEFAULT_SPECIES_VAR_NAMES = ["H2", "O2", "OH", "H2O"]

# g/mol, per the values given for this conversion.
SPECIES_MOLECULAR_WEIGHTS = {"H2": 2.016, "O2": 32.00, "OH": 17.008, "H2O": 18.015}


def _load_ignition_module():
    spec = importlib.util.spec_from_file_location("ignition_module", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _start_comsol_client():
    print("[run_coupled_loop] starting Comsol session via mph.start() ...")
    try:
        client = mph.start()
    except Exception as e:
        raise RuntimeError(
            f"mph.start() failed - could not start/connect to a Comsol session: {e}"
        ) from e
    print("[run_coupled_loop] Comsol session started.")
    return client


def _load_model(client, model_path):
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"COMSOL model file not found: {model_path}")
    print(f"[run_coupled_loop] loading model: {model_path}")
    try:
        model = client.load(model_path)
    except Exception as e:
        raise RuntimeError(f"client.load('{model_path}') failed: {e}") from e
    print("[run_coupled_loop] model loaded.")
    return model


def _find_node(group_node, target):
    """
    Look up a child of group_node by label first (matching how mph's `/`
    path navigation actually resolves nodes - confirmed by reading mph's
    source, `Node.java`: it walks the container's members and matches on
    `member.label()`, never on tag), then fall back to matching by tag
    in case the target string was actually a tag (e.g. 'pev1') rather
    than a label.

    Raises a RuntimeError listing every child's label/tag/type if
    nothing matches either way, so a mismatch is immediately visible
    instead of a bare "not found".
    """
    by_label = group_node / target
    if by_label.exists():
        return by_label

    children = group_node.children()
    for child in children:
        if child.tag() == target:
            return child

    available = [f"label={c.name()!r} tag={c.tag()!r} type={c.type()!r}" for c in children]
    raise RuntimeError(
        f"No node under '{group_node}' matches label or tag '{target}'. "
        f"Available node(s): {available if available else '(none)'}"
    )


def evaluate_temperature_at_points(model, points, eval_node_name="pyloop_T_eval"):
    """
    Extract T at each (x, y) evaluation point from the currently solved
    COMSOL model, by reading an EXISTING "Point Evaluation" node that you
    must create by hand in the COMSOL GUI first (Results > Derived Values
    > Point Evaluation), covering exactly your evaluation points, labeled
    to match `eval_node_name` (default 'pyloop_T_eval').

    This function does NOT create or configure that node's point
    locations - it only re-runs it and reads back the data. That's a
    deliberate design choice based on live testing against a real Comsol
    session (mph 1.3.1 + Comsol 6.4), which found:
      - mph's high-level Model.evaluate() only works on SOLUTION datasets,
        not derived ones (its own docstring: "A dataset may be specified,
        but it must be a solution dataset. Derived datasets are not
        supported."). CONFIRMED by building and solving a real minimal
        model: `model.evaluate('T')` with no dataset returned a (2528,)
        array - one value per mesh DOF across the WHOLE domain, not per
        selected point, and there's no argument that restricts it to
        arbitrary points. So it is NOT a viable replacement for this - it
        can't be pointed at just your evaluation points at all, and
        passing dataset='<tag>' failed outright in testing too (dataset
        tags aren't even stable/predictable across sessions - always look
        them up, never hardcode one). Point-wise evaluation genuinely
        requires a Derived Values node.
      - An EvalPoint node has no 'coord' property (confirmed: setting it
        raises "Unknown property: coord"), and its
        `setInterpolationCoordinates()` Java method - found via
        reflection, looked promising - is confirmed NOT supported for
        EvalPoint (raises
        `FlException('Not_supported_for_X[operation_type]#EvalPoint')`).
        The real mechanism (confirmed via mph's own `Node.select()`
        docstring, and tested end-to-end against a solved model) is a
        point SELECTION: `node.select([point_numbers])`, where
        point_numbers are geometry point entity numbers, not raw
        coordinates. There is still no confirmed scriptable path from an
        arbitrary (x, y) to a geometry point number, so the point
        locations have to already be set up in the model by hand.
    Given that, the reliable path is: build the node once by hand
    (selecting your points), save the model, and let this script just
    re-run + read it every iteration.

    Data retrieval - CONFIRMED against a real solved model (2D rectangle,
    Heat Transfer in Solids, fixed-T boundary, Stationary study):
      - `node.java.getData()` FAILS for EvalPoint specifically:
        `FlException: Only supported by 'Eval', 'Interp' and 'Global'.`
        (this reproduces exactly the error you hit).
      - `node.java.getReal()` WORKS: returns a Java double[][] of shape
        (n_selected_points, n_exprs). With a single expression ('T') this
        is (n_points, 1); flatten with `[:, 0]`. Verified with 1 and then
        2 selected points - shape tracked the point count correctly each
        time, and values matched the known boundary condition exactly.
    """
    try:
        node = _find_node(model / "evaluations", eval_node_name)
    except RuntimeError as e:
        raise RuntimeError(
            f"Point Evaluation node '{eval_node_name}' not found (checked both "
            f"label and tag). {e} Create the node by hand in Comsol first "
            f"(Results > Derived Values > Point Evaluation, expression 'T', "
            f"covering your evaluation points), or pass --eval-node matching "
            f"one of the labels/tags listed above."
        ) from e

    node.run()

    raw = node.java.getReal()
    T_values = np.asarray(raw, dtype=float)[:, 0]

    if T_values.shape[0] != len(points):
        raise RuntimeError(
            f"Point evaluation '{eval_node_name}' returned {T_values.shape[0]} "
            f"value(s), expected {len(points)} (one per evaluation point). "
            f"Check that the node's Selection covers exactly these points, "
            f"in the same order."
        )
    return T_values


def extract_species_at_points(model, points, species_eval_node_name=DEFAULT_SPECIES_EVAL_NODE,
                               species_var_names=DEFAULT_SPECIES_VAR_NAMES):
    """
    Extract species concentrations [mol/m^3] at each evaluation point from
    the currently solved COMSOL model (Transport of Diluted Species),
    mirroring evaluate_temperature_at_points() exactly: same _find_node()
    lookup, same node.java.getReal() retrieval - both already CONFIRMED
    working against a real solved model (see that function's docstring),
    just with n_exprs = len(species_var_names) instead of 1.

    species_var_names gives the order of columns in the returned array.
    CONFIRMED via live testing: with multiple expressions, getReal() does
    NOT return a clean (n_points, n_exprs) grid - it's flattened
    expression-major (see the comment at the reshape below for the exact
    evidence). This function does that reshape+transpose for you, but
    there is still no way to query back from Python which expression is
    in which position - species_var_names must match however you entered
    H2, O2, OH, H2O into the node's Expression list by hand, in order.

    Returns: array of shape (len(points), len(species_var_names)),
    concentrations in mol/m^3.
    """
    try:
        node = _find_node(model / "evaluations", species_eval_node_name)
    except RuntimeError as e:
        raise RuntimeError(
            f"Point Evaluation node '{species_eval_node_name}' not found (checked both "
            f"label and tag). {e} Create the node by hand in Comsol first "
            f"(Results > Derived Values > Point Evaluation, expressions "
            f"{list(species_var_names)}, covering your evaluation points), or "
            f"pass --species-eval-node matching one of the labels/tags listed above."
        ) from e

    node.run()

    raw = node.java.getReal()
    flat = np.asarray(raw, dtype=float).reshape(-1)

    n_points = len(points)
    n_species = len(species_var_names)
    if flat.shape[0] != n_points * n_species:
        raise RuntimeError(
            f"Point evaluation '{species_eval_node_name}' returned {flat.shape[0]} value(s), "
            f"expected {n_points * n_species} ({n_points} points x {n_species} species). "
            f"Check that the node's Selection covers exactly these points in the same order, and "
            f"that its Expression list has exactly {n_species} entries in the order "
            f"{list(species_var_names)}."
        )

    # CONFIRMED via live testing (mph 1.3.1 + Comsol 6.4, EvalPoint with 4
    # expressions over 2 points): getReal() does NOT return a clean
    # (n_points, n_exprs) grid the way the single-expression case did.
    # Instead it's flattened expression-major: [expr1_pt1, expr1_pt2,
    # expr2_pt1, expr2_pt2, ...] - i.e. reshape(n_exprs, n_points), then
    # transpose to get (n_points, n_exprs). Verified against known values
    # (T, T+1, T+2, T+3 each constant across 2 points in a trivial
    # solution): raw was [350,350, 351,351, 352,352, 353,353], matching
    # this ordering exactly, not the naive (n_points, n_exprs) assumption.
    C_values = flat.reshape(n_species, n_points).T

    expected_shape = (n_points, n_species)
    if C_values.shape != expected_shape:
        raise RuntimeError(
            f"Point evaluation '{species_eval_node_name}' reshaped to {C_values.shape}, "
            f"expected {expected_shape} ({n_points} points x {n_species} species)."
        )
    return C_values


def concentrations_to_mass_fractions(C_row, species_var_names, T, P, previous_Y, gas):
    """
    Convert Comsol Transport of Diluted Species concentrations [mol/m^3]
    to Cantera mass fractions for the tracked species (H2, O2, OH, H2O),
    leaving every OTHER species (N2, AR, HO2, H2O2, ...) at its previous
    mass fraction from `previous_Y` - compute_source_terms() already
    renormalizes Y if it doesn't sum to 1 within tolerance, so leaving the
    untracked species as-is and letting that renormalization absorb the
    small drift is consistent with this pipeline's existing behavior.

    mass_fraction_i = (C_i * MW_i) / rho

    rho (total mixture density) is computed via the ideal gas law from
    local T, P using the mean molecular weight implied by `previous_Y`
    (via the shared `gas` object: gas.TPY = T, P, previous_Y then
    gas.density) - NOT by summing only these 4 species' partial
    densities (C_i * MW_i), because Comsol's Transport of Diluted Species
    interface here only tracks H2/O2/OH/H2O, not N2/AR, which make up
    most of the mixture's actual mass. Summing just the 4 tracked
    species' partial densities would omit N2/AR entirely and badly
    overestimate the tracked species' mass fractions.

    # TODO: VERIFY this conversion against a real solved timestep. At t=0
    # for the stoichiometric H2/air mixture used elsewhere in this
    # pipeline, mole fractions should be X_H2=0.296, X_O2=0.148. Convert
    # this function's output mass fractions back to mole fractions
    # (X_i = (Y_i / MW_i) / sum_j(Y_j / MW_j)) and confirm they land close
    # to those values before trusting this over many iterations - the
    # same way earlier Comsol/mph API calls in this script were verified
    # against a real model rather than assumed correct.
    """
    species_names = gas.species_names
    y_prev = np.array([previous_Y.get(name, 0.0) for name in species_names])
    gas.TPY = T, P, y_prev
    rho = gas.density  # kg/m^3

    Y_new = dict(previous_Y)
    for name, C in zip(species_var_names, C_row):
        mw_kg_per_mol = SPECIES_MOLECULAR_WEIGHTS[name] / 1000.0
        Y_new[name] = (C * mw_kg_per_mol) / rho
    return Y_new


def refresh_interpolation_functions(model, labels, csv_path):
    """
    Reload each Interpolation function node's source data from csv_path -
    the mph equivalent of clicking "Import"/"Refresh" in the GUI.

    Uses Node.import_(), which mph documents as: "Imports external data
    from the given file."

    CONFIRMED end-to-end against a real solved model (2D rectangle, Heat
    Transfer in Solids, Stationary study, an Interpolation function
    int1(x,y) read from a small CSV, called from an EvalPoint expression):
      - `.import_(csv_path)` after changing the CSV's values completes
        with no error, and the function's underlying data DOES change.
      - HOWEVER: re-running an EvalPoint (or any Derived Value) that calls
        the function immediately after `.import_()`, with NO solve() in
        between, still returned the OLD value - tried both the same node
        again and a freshly-created node, ruling out per-node caching.
        The new value only became visible after calling `model.solve()`
        again. In other words: refreshing an Interpolation function's
        data does not retroactively update anything already evaluated -
        the new data only takes effect the next time the model is solved.
      - This matches how you use it manually (refresh, THEN extend time
        range, THEN recompute) and matches this script's own call order
        (this function runs before extend_time_range()/model.solve() in
        main()) - so no code change was needed, just confirmation that the
        order matters and must be preserved: always solve() after
        refreshing, never rely on a refresh alone to update results.
    Not independently re-tested here: whether a text header row in your
    actual CSV columns parses correctly (this test used a headerless
    file) - you've already gotten that working by hand for Q_interp etc.,
    so whatever configuration you set interactively should carry over to
    `.import_()` re-reading the same file format.
    """
    for label in labels:
        try:
            node = _find_node(model / "functions", label)
        except RuntimeError as e:
            raise RuntimeError(f"Interpolation function node '{label}' not found. {e}") from e
        node.import_(csv_path)


def extend_time_range(model, study_label, time_step_label, t_max, dt_increment):
    """
    Extend the Time Dependent study step's time list out to t_max.

    Node.property() is confirmed by mph's own docstring to read/write
    named node properties directly ("Returns or changes the value of the
    named property"), and 'studies' is confirmed (from mph's source) to
    map to `model.java.study()`.

    CONFIRMED end-to-end against a real solved model (2D rectangle, Heat
    Transfer in Solids, a real Time Dependent study step created and
    solved for t in range(0,0.01,0.02)):
      - Reading `step.property('tlist')` returns a resolved NUMPY ARRAY of
        actual time values, not the "range(...)" string - but WRITING a
        "range(start,step,stop)" string is accepted and correctly resolves
        (confirmed: default array of 11 values -> wrote
        "range(0,0.01,0.02)" -> read back as array([0., 0.01, 0.02])).
      - Extending to "range(0,0.01,0.05)" and calling model.solve() again
        succeeded, and the stored solution afterward covered ALL of
        [0, 0.01, 0.02, 0.03, 0.04, 0.05] - both the old and new points.
      - Continuation evidence: the second solve (5 time points total, more
        than the first) took LESS wall-clock time than the first solve (2
        points) - 2.7s vs 3.9s in this test. If it had silently redone a
        full resolve from t=0 each time, the second call covering more
        time points should have taken at least as long as the first, not
        less; taking less is consistent with reusing/warm-starting from
        the prior solution rather than truly restarting from scratch.
      - Values at the previously-solved t=0.02 checkpoint shifted slightly
        after the second solve (max ~0.03 out of a ~64-unit field range,
        i.e. ~0.05%) - this is consistent with the adaptive time-stepping
        solver choosing a different internal step sequence when the
        overall target interval changes (same physics/BCs either way, just
        a different discretization path to the same checkpoint), not
        evidence of a broken or fully-restarted solve.
    Net effect for your loop: the extend-then-solve() mechanism works
    correctly and efficiently. What remains genuinely model-specific and
    NOT verified here is your own study's "Values of dependent variables"
    continuation SETTING - this test's throwaway model used Comsol's
    default for a freshly-created step, which happened to behave well; if
    your real study has that setting configured differently, behavior
    could differ. You've already verified by hand that your model
    continues correctly on refresh+extend+recompute, so this should carry
    over, but keep an eye on solve time as a sanity check the first time
    you run without --dry-run.

    # TODO: VERIFY against your actual model:
    #   - study_label/time_step_label must match your model tree's real
    #     labels. Defaults here ('Study 1' / 'Time Dependent') are
    #     Comsol's out-of-the-box default names - override via
    #     --study/--time-step if you renamed either.
    #   - This assumes the step's "tlist" property uses simple
    #     range(start,step,stop) syntax, which is what the test model
    #     used by default. If your model's Times field is instead an
    #     explicit comma-separated list, writing a range() string may
    #     still work (Comsol accepts both forms in that field generally)
    #     but wasn't specifically tested against a comma-list starting
    #     point - check `step.property('tlist')`'s current value first.
    """
    try:
        study_node = _find_node(model / "studies", study_label)
    except RuntimeError as e:
        raise RuntimeError(f"Study '{study_label}' not found. {e}") from e
    try:
        node = _find_node(study_node, time_step_label)
    except RuntimeError as e:
        raise RuntimeError(f"Study step '{time_step_label}' not found in study '{study_label}'. {e}") from e

    tlist_str = f"range(0,{dt_increment},{t_max})"
    node.property("tlist", tlist_str)
    return tlist_str


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, required=True,
                         help="path to your .mph model file")
    parser.add_argument("--output-model", type=str, default=None,
                         help="path to save the .mph file to (defaults to --model). Use a separate path "
                              "if --model is open in the Comsol GUI, since Comsol locks the file open "
                              "there and model.save() to the same path will fail with a file-lock error.")
    parser.add_argument("--n-iterations", type=int, default=10,
                         help="number of outer refresh-extend-recompute iterations")
    parser.add_argument("--dt-increment", type=float, default=2.5e-6,
                         help="time [s] to extend the study by, and the dt passed to compute_source_terms()")
    parser.add_argument("--mech", type=str, default=DEFAULT_MECH, help="Cantera mechanism file")
    parser.add_argument("--n-points", type=int, default=24, help="number of evaluation points")
    parser.add_argument("--x-min", type=float, default=write_comsol_state.DOMAIN_X_MIN)
    parser.add_argument("--x-max", type=float, default=write_comsol_state.DOMAIN_X_MAX)
    parser.add_argument("--y", dest="y_fixed", type=float, default=write_comsol_state.DOMAIN_Y_FIXED)
    parser.add_argument("--t-base", dest="t_base", type=float, default=1200.0,
                         help="initial temperature [K] used only to seed the initial P, Y composition")
    parser.add_argument("--oh-seed", type=float, default=5e-4,
                         help="OH mole-fraction increment injected at point 0, iteration 0 only")
    parser.add_argument("--csv-path", type=str, default=DEFAULT_CSV_PATH)
    parser.add_argument("--interp-labels", type=str, nargs="+", default=DEFAULT_INTERP_LABELS,
                         help="labels of the Interpolation function nodes to refresh each iteration")
    parser.add_argument("--study", dest="study_label", type=str, default="Study 1")
    parser.add_argument("--time-step", dest="time_step_label", type=str, default="Time Dependent")
    parser.add_argument("--eval-node", dest="eval_node_name", type=str, default="pyloop_T_eval",
                         help="label of the pre-existing Point Evaluation node (Results > Derived Values > "
                              "Point Evaluation) covering your evaluation points - you must create this by "
                              "hand first, see evaluate_temperature_at_points()'s docstring for why")
    parser.add_argument("--species-eval-node", dest="species_eval_node_name", type=str,
                         default=DEFAULT_SPECIES_EVAL_NODE,
                         help="label of the pre-existing Point Evaluation node for species concentrations "
                              "(expressions H2, O2, OH, H2O in mol/m^3), covering the same evaluation points")
    parser.add_argument("--species-var-names", type=str, default=",".join(DEFAULT_SPECIES_VAR_NAMES),
                         help="comma-separated species names, in the same order as the Expression list "
                              "on --species-eval-node")
    parser.add_argument("--save-at-end-only", action="store_true",
                         help="only save the .mph file after the last iteration, instead of every iteration")
    parser.add_argument("--dry-run", action="store_true",
                         help="do everything except model.solve() (and skip the interpolation refresh/time "
                              "extension that would only matter before a solve)")
    args = parser.parse_args()
    if args.output_model is None:
        args.output_model = args.model
    args.species_var_names = [s.strip() for s in args.species_var_names.split(",") if s.strip()]
    return args


def main():
    args = parse_args()

    ignition = _load_ignition_module()
    gas = ct.Solution(args.mech)

    init_points = write_comsol_state.make_default_points(
        args.n_points, T_base=args.t_base, mech=args.mech,
        x_min=args.x_min, x_max=args.x_max, y_fixed=args.y_fixed,
        seed_first_point=False,
    )
    # points_state tracks P (and fixed x, y) across outer iterations; T is
    # overwritten from the Heat Transfer solution and Y is overwritten
    # (for the tracked species) from the Transport of Diluted Species
    # solution every iteration - P isn't solved by either physics
    # interface, so it just carries forward from the initial value.
    points_state = [
        {"point_id": p["point_id"], "x": p["x"], "y": p["y"], "P": p["P"], "Y": p["Y"], "T": None}
        for p in init_points
    ]

    client = _start_comsol_client()
    model = _load_model(client, args.model)

    current_t_max = 0.0

    try:
        for it in range(args.n_iterations):
            print(f"\n--- iteration {it} ---")

            try:
                T_values = evaluate_temperature_at_points(
                    model, points_state, eval_node_name=args.eval_node_name
                )
            except Exception as e:
                print(f"[run_coupled_loop] FAILED at iteration {it}, step 'evaluate_temperature_at_points': {e}")
                raise

            for pt, T in zip(points_state, T_values):
                pt["T"] = float(T)
            print(f"[run_coupled_loop] extracted T [K]: {[f'{t:.2f}' for t in T_values]}")

            try:
                C_values = extract_species_at_points(
                    model, points_state,
                    species_eval_node_name=args.species_eval_node_name,
                    species_var_names=args.species_var_names,
                )
            except Exception as e:
                print(f"[run_coupled_loop] FAILED at iteration {it}, step 'extract_species_at_points': {e}")
                raise

            for pt, C_row in zip(points_state, C_values):
                pt["Y"] = concentrations_to_mass_fractions(
                    C_row, args.species_var_names, pt["T"], pt["P"], pt["Y"], gas
                )
            print("[run_coupled_loop] extracted species concentrations [mol/m^3]:")
            for j, name in enumerate(args.species_var_names):
                print(f"    {name}: {[f'{c:.3e}' for c in C_values[:, j]]}")
            print("[run_coupled_loop] converted mass fractions:")
            for name in args.species_var_names:
                y_col = [pt["Y"][name] for pt in points_state]
                print(f"    Y_{name}: {[f'{y:.4e}' for y in y_col]}")

            t_compute_start = time.time()
            results = []
            for i, pt in enumerate(points_state):
                radical_source = {"OH": args.oh_seed} if (it == 0 and i == 0) else None
                try:
                    r = ignition.compute_source_terms(
                        T=pt["T"], P=pt["P"], Y=pt["Y"], dt=args.dt_increment,
                        radical_source=radical_source, mech=args.mech, gas=gas,
                    )
                except Exception as e:
                    print(
                        f"[run_coupled_loop] FAILED at iteration {it}, "
                        f"point_id={pt['point_id']} (x={pt['x']:.4f}, y={pt['y']:.4f}): "
                        f"compute_source_terms() error: {e}"
                    )
                    raise
                entry = dict(r)
                entry["point_id"] = pt["point_id"]
                entry["x"] = pt["x"]
                entry["y"] = pt["y"]
                results.append(entry)
                pt["P"], pt["Y"] = r["P"], r["Y"]
            compute_elapsed = time.time() - t_compute_start
            print(
                f"[run_coupled_loop] compute_source_terms() for {len(points_state)} point(s) took "
                f"{compute_elapsed * 1e3:.2f} ms ({compute_elapsed / len(points_state) * 1e3:.3f} ms/point)"
            )

            n_written, header = run_roundtrip_test.write_comsol_csv(results, csv_path=args.csv_path)
            print(f"[run_coupled_loop] wrote {args.csv_path}: {n_written} point(s), columns {header}")

            if args.dry_run:
                print("[run_coupled_loop] --dry-run: skipping interpolation refresh, time extension, and solve.")
                solve_ok = None
            else:
                try:
                    refresh_interpolation_functions(model, args.interp_labels, args.csv_path)
                except Exception as e:
                    print(f"[run_coupled_loop] FAILED at iteration {it}, step 'refresh_interpolation_functions': {e}")
                    raise
                print(f"[run_coupled_loop] refreshed interpolation node(s): {args.interp_labels}")

                current_t_max += args.dt_increment
                try:
                    tlist_str = extend_time_range(
                        model, args.study_label, args.time_step_label, current_t_max, args.dt_increment
                    )
                    print(f"[run_coupled_loop] extended time range: tlist = {tlist_str}")
                    model.solve(args.study_label)
                    solve_ok = True
                except Exception as e:
                    print(f"[run_coupled_loop] FAILED at iteration {it}, step 'extend_time_range/solve': {e}")
                    raise

            print(
                f"[run_coupled_loop] iteration {it} complete. "
                f"current sim time = {current_t_max:.3e} s, solve_ok={solve_ok}"
            )

            if not args.dry_run and not args.save_at_end_only:
                model.save(args.output_model)
                print(f"[run_coupled_loop] saved model to {args.output_model}")

        if not args.dry_run and args.save_at_end_only:
            model.save(args.output_model)
            print(f"[run_coupled_loop] saved model to {args.output_model}")

    except Exception:
        print("[run_coupled_loop] stopping due to the error above - not continuing with bad data.")
        raise

    print("\n[run_coupled_loop] done.")


if __name__ == "__main__":
    main()
