import numpy as np
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed


def _element_stiffness(vertices, kappa):
    x1, y1 = vertices[0]
    x2, y2 = vertices[1]
    x3, y3 = vertices[2]

    A = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
    if A < 1e-18:
        return np.zeros((3, 3), dtype=np.float64)

    B = np.array([
        [y2 - y3, y3 - y1, y1 - y2],
        [x3 - x2, x1 - x3, x2 - x1],
    ]) / (2.0 * A)

    Ke = (kappa / (4.0 * A)) * (B.T @ B)
    return Ke


def _assemble_partition(mesh, material_kappa, start, end):
    ne_local = end - start
    row_idx_local = np.zeros(ne_local * 9, dtype=np.int64)
    col_idx_local = np.zeros(ne_local * 9, dtype=np.int64)
    vals_local = np.zeros(ne_local * 9, dtype=np.float64)

    for offset, ei in enumerate(range(start, end)):
        elem = mesh.elements[ei]
        verts = mesh.nodes[elem]
        kappa = material_kappa[mesh.element_materials[ei]]
        Ke = _element_stiffness(verts, kappa)

        base = offset * 9
        for i in range(3):
            for j in range(3):
                idx = base + i * 3 + j
                row_idx_local[idx] = elem[i]
                col_idx_local[idx] = elem[j]
                vals_local[idx] = Ke[i, j]

    return (row_idx_local, col_idx_local, vals_local, start, end)


def assemble_stiffness_matrix(mesh, material_kappa, num_threads=4):
    n = mesh.num_nodes()
    ne = mesh.num_elements()

    row_idx = np.zeros(ne * 9, dtype=np.int64)
    col_idx = np.zeros(ne * 9, dtype=np.int64)
    vals = np.zeros(ne * 9, dtype=np.float64)

    chunk_size = max(1, ne // num_threads)
    chunks = []
    s = 0
    while s < ne:
        e = min(s + chunk_size, ne)
        chunks.append((s, e))
        s = e

    with ThreadPoolExecutor(max_workers=len(chunks)) as executor:
        futures = []
        for (cs, ce) in chunks:
            fut = executor.submit(_assemble_partition, mesh, material_kappa, cs, ce)
            futures.append(fut)

        for fut in as_completed(futures):
            (row_local, col_local, vals_local, cs, ce) = fut.result()
            ne_local = ce - cs
            dest_start = cs * 9
            dest_end = ce * 9
            row_idx[dest_start:dest_end] = row_local
            col_idx[dest_start:dest_end] = col_local
            vals[dest_start:dest_end] = vals_local

    K = np.zeros((n, n), dtype=np.float64)
    for idx in range(ne * 9):
        r = row_idx[idx]
        c = col_idx[idx]
        K[r, c] += vals[idx]

    return K


def apply_dirichlet(K, F, dirichlet_nodes, dirichlet_values):
    n = K.shape[0]
    for ni, val in zip(dirichlet_nodes, dirichlet_values):
        row = K[ni].copy()
        F -= row * val
        K[ni, :] = 0.0
        K[:, ni] = 0.0
        K[ni, ni] = 1.0
        F[ni] = val
    return K, F


def conjugate_gradient(K, F, tol=1e-10, max_iter=10000, x0=None):
    n = len(F)
    if x0 is None:
        x = np.zeros(n, dtype=np.float64)
    else:
        x = x0.copy()

    r = F - K @ x
    p = r.copy()
    rs_old = r @ r

    if rs_old < tol * tol:
        return x

    for iteration in range(max_iter):
        Ap = K @ p
        pAp = p @ Ap
        if abs(pAp) < 1e-18:
            break
        alpha = rs_old / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = r @ r
        if rs_new < tol * tol:
            return x
        beta = rs_new / rs_old
        p = r + beta * p
        rs_old = rs_new

    return x


def find_boundary_nodes(mesh):
    edge_count = {}
    for elem in mesh.elements:
        edges = [
            (elem[0], elem[1]),
            (elem[1], elem[2]),
            (elem[2], elem[0]),
        ]
        for e in edges:
            key = tuple(sorted(e))
            edge_count[key] = edge_count.get(key, 0) + 1

    boundary_set = set()
    for key, count in edge_count.items():
        if count == 1:
            boundary_set.add(key[0])
            boundary_set.add(key[1])

    return sorted(boundary_set)


def solve_heat_diffusion(mesh, material_kappa, dirichlet_bcs=None,
                         neumann_bcs=None, heat_sources=None,
                         num_threads=4, cg_tol=1e-10, cg_max_iter=20000):
    """
    Solve steady-state heat diffusion: ∇·(κ∇T) = -q

    Parameters
    ----------
    mesh : Mesh
    material_kappa : dict  material_name → conductivity (W/m·K)
    dirichlet_bcs : list of (node_index, temperature)  or None
    neumann_bcs   : list of (edge_node_indices, heat_flux)  or None
    heat_sources  : dict  element_index → volumetric source (W/m³)  or None
    num_threads   : int  number of threads for assembly
    cg_tol        : float  CG tolerance
    cg_max_iter   : int  max CG iterations

    Returns
    -------
    T : ndarray  temperature field at nodes
    """
    n = mesh.num_nodes()

    K = assemble_stiffness_matrix(mesh, material_kappa, num_threads=num_threads)

    F = np.zeros(n, dtype=np.float64)

    if heat_sources:
        areas = mesh.get_element_areas()
        for ei, q in heat_sources.items():
            elem = mesh.elements[ei]
            A = areas[ei]
            for ni in elem:
                F[ni] += q * A / 3.0

    if neumann_bcs:
        for (node_a, node_b), flux in neumann_bcs:
            xa, ya = mesh.nodes[node_a]
            xb, yb = mesh.nodes[node_b]
            length = np.sqrt((xb - xa) ** 2 + (yb - ya) ** 2)
            F[node_a] += flux * length / 2.0
            F[node_b] += flux * length / 2.0

    if dirichlet_bcs and len(dirichlet_bcs) > 0:
        dir_nodes = [bc[0] for bc in dirichlet_bcs]
        dir_vals = np.array([bc[1] for bc in dirichlet_bcs], dtype=np.float64)
        K, F = apply_dirichlet(K, F, dir_nodes, dir_vals)

    T = conjugate_gradient(K, F, tol=cg_tol, max_iter=cg_max_iter)

    return T


def _assemble_capacity_partition(mesh, material_props, start, end):
    ne_local = end - start
    n = mesh.num_nodes()
    C_local = np.zeros(n, dtype=np.float64)

    for ei in range(start, end):
        elem = mesh.elements[ei]
        mat = mesh.element_materials[ei]
        props = material_props[mat]
        rho = props["rho"]
        c = props["c"]

        x1, y1 = mesh.nodes[elem[0]]
        x2, y2 = mesh.nodes[elem[1]]
        x3, y3 = mesh.nodes[elem[2]]
        A = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))

        contribution = rho * c * A / 3.0
        for ni in elem:
            C_local[ni] += contribution

    return C_local


def assemble_capacity_vector(mesh, material_props, num_threads=4):
    n = mesh.num_nodes()
    ne = mesh.num_elements()
    C = np.zeros(n, dtype=np.float64)

    chunk_size = max(1, ne // num_threads)
    chunks = []
    s = 0
    while s < ne:
        e = min(s + chunk_size, ne)
        chunks.append((s, e))
        s = e

    with ThreadPoolExecutor(max_workers=len(chunks)) as executor:
        futures = []
        for (cs, ce) in chunks:
            fut = executor.submit(
                _assemble_capacity_partition, mesh, material_props, cs, ce
            )
            futures.append(fut)
        for fut in as_completed(futures):
            C += fut.result()

    return C


def _apply_phase_change(T_old, T_new, f_old, material_props, node_materials,
                        node_volumes, dt):
    """
    Enthalpy-method phase change correction.

    When a node's temperature would cross T_m, hold T at T_m and convert
    excess thermal energy into latent heat (liquid fraction change).

    Returns (T_corrected, f_new, energy_residual).
    """
    n = len(T_new)
    T_corr = T_new.copy()
    f_new = f_old.copy()

    for i in range(n):
        mat = node_materials[i]
        props = material_props[mat]
        T_m = props["T_m"]
        L = props["L"]
        rho = props["rho"]
        c = props["c"]

        if T_m is None or L <= 0.0:
            continue

        V = node_volumes[i]
        if V <= 0.0:
            continue

        f_i = f_old[i]
        T_star = T_new[i]
        T_i_old = T_old[i]

        if T_star > T_m and f_i < 1.0:
            delta_T = T_star - T_m
            if delta_T <= 0.0:
                continue

            Q_sensible = rho * c * V * delta_T
            Q_latent_needed = rho * L * V * (1.0 - f_i)

            if Q_sensible <= Q_latent_needed:
                df = Q_sensible / (rho * L * V)
                f_new[i] = min(1.0, f_i + df)
                T_corr[i] = T_m
            else:
                Q_excess = Q_sensible - Q_latent_needed
                delta_T_after = Q_excess / (rho * c * V)
                f_new[i] = 1.0
                T_corr[i] = T_m + delta_T_after

        elif T_star < T_m and f_i > 0.0:
            delta_T = T_m - T_star
            if delta_T <= 0.0:
                continue

            Q_sensible = rho * c * V * delta_T
            Q_latent_available = rho * L * V * f_i

            if Q_sensible <= Q_latent_available:
                df = Q_sensible / (rho * L * V)
                f_new[i] = max(0.0, f_i - df)
                T_corr[i] = T_m
            else:
                Q_excess = Q_sensible - Q_latent_available
                delta_T_after = Q_excess / (rho * c * V)
                f_new[i] = 0.0
                T_corr[i] = T_m - delta_T_after

    return T_corr, f_new


def _compute_node_volumes(mesh):
    n = mesh.num_nodes()
    areas = mesh.get_element_areas()
    volumes = np.zeros(n, dtype=np.float64)
    for ei, elem in enumerate(mesh.elements):
        A = areas[ei]
        for ni in elem:
            volumes[ni] += A / 3.0
    return volumes


def solve_transient_heat_diffusion(
    mesh, material_props,
    T_initial,
    total_time,
    dt,
    dirichlet_bcs=None,
    neumann_bcs=None,
    heat_sources=None,
    heat_sources_time_dependent=None,
    phase_change=True,
    num_threads=4,
    cg_tol=1e-10,
    cg_max_iter=20000,
    output_interval=None,
):
    """
    Transient heat diffusion with optional phase change (enthalpy method).

    Governing equation: ρc ∂T/∂t = ∇·(κ∇T) + q
    With phase change: enthalpy H = ρcT + fρL, 0 ≤ f ≤ 1

    Parameters
    ----------
    mesh : Mesh
    material_props : dict  material_name → {kappa, rho, c, T_m, L}
    T_initial : ndarray  initial temperature at each node
    total_time : float  total simulation time (s)
    dt : float  time step (s)
    dirichlet_bcs : list of (node_index, temperature) or None
        Constant Dirichlet BC. For time-dependent, pass callable via
        heat_sources_time_dependent or pre-compute.
    neumann_bcs : list of ((node_a, node_b), heat_flux) or None
    heat_sources : dict  element_index → volumetric source (W/m³)  or None
    heat_sources_time_dependent : callable(t) → dict  or None
        If given, overrides heat_sources each time step.
    phase_change : bool  enable phase change latent heat
    num_threads : int
    cg_tol, cg_max_iter : CG solver params
    output_interval : int or None  record every N steps; None → only final

    Returns
    -------
    result : dict
        'times' : list of float  output time stamps
        'temperatures' : list of ndarray  temperature field at each output
        'liquid_fractions' : list of ndarray  liquid fraction f at each output
    """
    n = mesh.num_nodes()

    material_kappa = {name: props["kappa"] for name, props in material_props.items()}

    K = assemble_stiffness_matrix(mesh, material_kappa, num_threads=num_threads)

    C_vec = assemble_capacity_vector(mesh, material_props, num_threads=num_threads)

    C_inv_over_dt = np.zeros(n, dtype=np.float64)
    nonzero = C_vec > 1e-18
    C_inv_over_dt[nonzero] = 1.0 / (C_vec[nonzero] * dt)

    node_volumes = _compute_node_volumes(mesh)

    f = np.zeros(n, dtype=np.float64)
    for i in range(n):
        mat = mesh.node_materials[i]
        props = material_props[mat]
        if props["T_m"] is not None and T_initial[i] >= props["T_m"]:
            f[i] = 1.0

    T = T_initial.copy()

    times_out = []
    temps_out = []
    fracs_out = []

    if output_interval is None:
        n_steps = int(round(total_time / dt))
        output_interval = max(1, n_steps)

    t = 0.0
    times_out.append(0.0)
    temps_out.append(T.copy())
    fracs_out.append(f.copy())

    step = 0
    n_steps = int(round(total_time / dt))

    while step < n_steps:
        t += dt
        step += 1

        F = np.zeros(n, dtype=np.float64)

        if heat_sources_time_dependent is not None:
            sources = heat_sources_time_dependent(t)
        else:
            sources = heat_sources

        if sources:
            areas = mesh.get_element_areas()
            for ei, q in sources.items():
                if ei < len(mesh.elements):
                    elem = mesh.elements[ei]
                    A = areas[ei]
                    for ni in elem:
                        F[ni] += q * A / 3.0

        if neumann_bcs:
            for (node_a, node_b), flux in neumann_bcs:
                xa, ya = mesh.nodes[node_a]
                xb, yb = mesh.nodes[node_b]
                length = np.sqrt((xb - xa) ** 2 + (yb - ya) ** 2)
                F[node_a] += flux * length / 2.0
                F[node_b] += flux * length / 2.0

        A_system = np.diag(C_inv_over_dt) + K

        F_rhs = C_inv_over_dt * T + F

        K_solve = A_system.copy()
        F_solve = F_rhs.copy()

        if dirichlet_bcs and len(dirichlet_bcs) > 0:
            dir_nodes = [bc[0] for bc in dirichlet_bcs]
            dir_vals = np.array([bc[1] for bc in dirichlet_bcs], dtype=np.float64)
            K_solve, F_solve = apply_dirichlet(
                K_solve, F_solve, dir_nodes, dir_vals
            )

        T_new = conjugate_gradient(
            K_solve, F_solve, tol=cg_tol, max_iter=cg_max_iter
        )

        if phase_change:
            T_new, f = _apply_phase_change(
                T, T_new, f, material_props,
                mesh.node_materials, node_volumes, dt,
            )

        T = T_new

        if step % output_interval == 0:
            times_out.append(t)
            temps_out.append(T.copy())
            fracs_out.append(f.copy())

    if not (times_out[-1] == times_out[0] and len(times_out) == 1) and \
       times_out[-1] != t:
        times_out.append(t)
        temps_out.append(T.copy())
        fracs_out.append(f.copy())

    return {
        "times": times_out,
        "temperatures": temps_out,
        "liquid_fractions": fracs_out,
    }
