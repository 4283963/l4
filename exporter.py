import numpy as np


def _material_id(material_name, material_map):
    if material_name in material_map:
        return material_map[material_name]
    mid = len(material_map) + 1
    material_map[material_name] = mid
    return mid


def export_vtk(mesh, temperature, filepath, title="FEA Heat Diffusion Result",
               extra_point_data=None, extra_cell_data=None):
    """
    Export mesh and temperature field to VTK legacy format (.vtk).

    Parameters
    ----------
    mesh : Mesh
        Mesh object with nodes, elements, element_materials, node_materials.
    temperature : ndarray
        Temperature values at each node (shape (N,)).
    filepath : str
        Output file path (recommended .vtk extension).
    title : str
        Header title string.
    extra_point_data : dict or None
        Additional point-data arrays keyed by name.
    extra_cell_data : dict or None
        Additional cell-data arrays keyed by name.
    """
    nodes = mesh.nodes
    elements = mesh.elements
    n_nodes = len(nodes)
    n_cells = len(elements)

    material_map = {}
    cell_material_ids = np.zeros(n_cells, dtype=np.int32)
    for i, m in enumerate(mesh.element_materials):
        cell_material_ids[i] = _material_id(m, material_map)

    with open(filepath, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write(f"{title}\n")
        f.write("ASCII\n")
        f.write("DATASET UNSTRUCTURED_GRID\n")

        f.write(f"POINTS {n_nodes} float\n")
        for i in range(n_nodes):
            f.write(f"{nodes[i, 0]:.10e} {nodes[i, 1]:.10e} 0.0\n")

        f.write(f"CELLS {n_cells} {n_cells * 4}\n")
        for i in range(n_cells):
            e = elements[i]
            f.write(f"3 {e[0]} {e[1]} {e[2]}\n")

        f.write(f"CELL_TYPES {n_cells}\n")
        for i in range(n_cells):
            f.write("5\n")

        f.write(f"POINT_DATA {n_nodes}\n")
        f.write("SCALARS Temperature float 1\n")
        f.write("LOOKUP_TABLE default\n")
        for i in range(n_nodes):
            f.write(f"{temperature[i]:.10e}\n")

        if extra_point_data:
            for name, data in extra_point_data.items():
                f.write(f"SCALARS {name} float 1\n")
                f.write("LOOKUP_TABLE default\n")
                for v in data:
                    f.write(f"{v:.10e}\n")

        f.write(f"CELL_DATA {n_cells}\n")
        f.write("SCALARS Material int 1\n")
        f.write("LOOKUP_TABLE default\n")
        for i in range(n_cells):
            f.write(f"{cell_material_ids[i]}\n")

        if extra_cell_data:
            for name, data in extra_cell_data.items():
                f.write(f"SCALARS {name} float 1\n")
                f.write("LOOKUP_TABLE default\n")
                for v in data:
                    f.write(f"{v:.10e}\n")

        f.write("LOOKUP_TABLE MaterialColors {}\n".format(len(material_map) + 1))
        f.write("0.0 0.0 0.0 1.0\n")
        sorted_mats = sorted(material_map.items(), key=lambda x: x[1])
        for name, mid in sorted_mats:
            r, g, b = 0.5, 0.5, 0.5
            if name == "copper":
                r, g, b = 0.72, 0.45, 0.20
            elif name == "silicon":
                r, g, b = 0.50, 0.50, 0.55
            elif name == "epoxy":
                r, g, b = 0.90, 0.75, 0.60
            elif name == "solder":
                r, g, b = 0.85, 0.85, 0.85
            f.write(f"{r:.3f} {g:.3f} {b:.3f} 1.0\n")

    return material_map


def export_vtk_series(mesh, result, output_dir, base_name="transient_result",
                      title="Transient Thermal with Phase Change"):
    """
    Export transient results as a series of VTK files + PVD collection.

    Parameters
    ----------
    mesh : Mesh
    result : dict  from solve_transient_heat_diffusion
        Keys: 'times', 'temperatures', 'liquid_fractions'
    output_dir : str  directory for output files
    base_name : str  base filename without extension
    title : str

    Returns
    -------
    pvd_path : str  path to the .pvd file
    """
    import os

    os.makedirs(output_dir, exist_ok=True)

    times = result["times"]
    temperatures = result["temperatures"]
    fractions = result["liquid_fractions"]

    vtk_files = []
    for i, t in enumerate(times):
        vtk_name = f"{base_name}_{i:06d}.vtk"
        vtk_path = os.path.join(output_dir, vtk_name)
        extra_point = {}
        extra_point["LiquidFraction"] = fractions[i]
        export_vtk(
            mesh, temperatures[i], vtk_path,
            title=f"{title} t={t:.6e}s",
            extra_point_data=extra_point,
        )
        vtk_files.append((t, vtk_name))

    pvd_name = f"{base_name}.pvd"
    pvd_path = os.path.join(output_dir, pvd_name)
    with open(pvd_path, "w") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="Collection" version="0.1" '
                'byte_order="LittleEndian">\n')
        f.write('  <Collection>\n')
        for t, vtk_name in vtk_files:
            f.write(f'    <DataSet timestep="{t:.10e}" part="0" '
                    f'file="{vtk_name}"/>\n')
        f.write('  </Collection>\n')
        f.write('</VTKFile>\n')

    return pvd_path
