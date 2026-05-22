import numpy as np
import math
from collections import defaultdict


MATERIAL_KAPPA = {
    "copper":    401.0,
    "silicon":   150.0,
    "epoxy":       0.3,
    "solder":     50.0,
}

MATERIAL_PROPERTIES = {
    "copper": {
        "kappa": 401.0, "rho": 8960.0, "c": 385.0,
        "T_m": 1358.0, "L": 205.0e3,
    },
    "silicon": {
        "kappa": 150.0, "rho": 2330.0, "c": 705.0,
        "T_m": 1687.0, "L": 1800.0e3,
    },
    "epoxy": {
        "kappa": 0.3, "rho": 1100.0, "c": 1100.0,
        "T_m": None, "L": 0.0,
    },
    "solder": {
        "kappa": 50.0, "rho": 7310.0, "c": 230.0,
        "T_m": 456.0, "L": 59.0e3,
    },
}

MATERIAL_COLOR = {
    "copper":  (0.72, 0.45, 0.20),
    "silicon": (0.50, 0.50, 0.55),
    "epoxy":   (0.90, 0.75, 0.60),
    "solder":  (0.85, 0.85, 0.85),
}


_SNAP_TOL_FACTOR = 1e-8


def _merge_close_points(points, tol):
    if not points:
        return []
    grid = {}
    merged = []
    for p in points:
        gx = int(round(p[0] / tol))
        gy = int(round(p[1] / tol))
        found = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                key = (gx + dx, gy + dy)
                if key in grid:
                    idx = grid[key]
                    q = merged[idx]
                    if abs(p[0] - q[0]) < tol and abs(p[1] - q[1]) < tol:
                        found = True
                        break
            if found:
                break
        if not found:
            idx = len(merged)
            merged.append((p[0], p[1]))
            grid[(gx, gy)] = idx
    return merged


class Triangle:
    __slots__ = ("vertices", "circumcenter", "circumradius_sq")

    def __init__(self, v0, v1, v2):
        self.vertices = (v0, v1, v2)
        self._compute_circumcircle()

    def _compute_circumcircle(self):
        ax, ay = self.vertices[0]
        bx, by = self.vertices[1]
        cx, cy = self.vertices[2]

        d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(d) < 1e-15:
            mx = (ax + bx + cx) / 3.0
            my = (ay + by + cy) / 3.0
            self.circumcenter = (mx, my)
            self.circumradius_sq = float("inf")
            return

        ux = ((ax ** 2 + ay ** 2) * (by - cy)
              + (bx ** 2 + by ** 2) * (cy - ay)
              + (cx ** 2 + cy ** 2) * (ay - by)) / d
        uy = ((ax ** 2 + ay ** 2) * (cx - bx)
              + (bx ** 2 + by ** 2) * (ax - cx)
              + (cx ** 2 + cy ** 2) * (bx - ax)) / d
        self.circumcenter = (ux, uy)
        self.circumradius_sq = (ux - ax) ** 2 + (uy - ay) ** 2

    def has_vertex(self, v, tol=1e-12):
        for pt in self.vertices:
            if abs(pt[0] - v[0]) < tol and abs(pt[1] - v[1]) < tol:
                return True
        return False

    def contains_point_in_circumcircle(self, p):
        dx = p[0] - self.circumcenter[0]
        dy = p[1] - self.circumcenter[1]
        return dx * dx + dy * dy <= self.circumradius_sq + 1e-12

    def area(self):
        ax, ay = self.vertices[0]
        bx, by = self.vertices[1]
        cx, cy = self.vertices[2]
        return 0.5 * abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay))


def _point_in_polygon(pt, polygon_pts):
    x, y = pt
    inside = False
    n = len(polygon_pts)
    for i in range(n):
        xi, yi = polygon_pts[i]
        xj, yj = polygon_pts[(i + 1) % n]
        if ((yi > y) != (yj > y)) and \
           (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
    return inside


def _point_centroid_of_polygon(polygon_pts):
    n = len(polygon_pts)
    cx = sum(p[0] for p in polygon_pts) / n
    cy = sum(p[1] for p in polygon_pts) / n
    return (cx, cy)


def _sample_points_in_polygon(polygon_pts, spacing):
    pts = []
    xs = [p[0] for p in polygon_pts]
    ys = [p[1] for p in polygon_pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    nx = max(1, int(math.ceil((xmax - xmin) / spacing)))
    ny = max(1, int(math.ceil((ymax - ymin) / spacing)))

    for i in range(nx + 1):
        for j in range(ny + 1):
            x = xmin + i * (xmax - xmin) / nx
            y = ymin + j * (ymax - ymin) / ny
            if _point_in_polygon((x, y), polygon_pts):
                pts.append((x, y))
    return pts


def _bowyer_watson(points, super_triangle=None):
    if len(points) < 3:
        return []

    if super_triangle is None:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        cx = (min(xs) + max(xs)) / 2.0
        cy = (min(ys) + max(ys)) / 2.0
        d = max(max(xs) - min(xs), max(ys) - min(ys)) * 20.0
        super_triangle = [
            (cx - d, cy - d),
            (cx + d, cy - d),
            (cx,     cy + d),
        ]

    triangles = [Triangle(super_triangle[0], super_triangle[1], super_triangle[2])]

    for pt in points:
        bad = set()
        for idx, tri in enumerate(triangles):
            if tri.contains_point_in_circumcircle(pt):
                bad.add(idx)

        polygon_edges = defaultdict(int)
        for idx in bad:
            tri = triangles[idx]
            edges = [
                tuple(sorted((tri.vertices[0], tri.vertices[1]))),
                tuple(sorted((tri.vertices[1], tri.vertices[2]))),
                tuple(sorted((tri.vertices[2], tri.vertices[0]))),
            ]
            for e in edges:
                polygon_edges[e] += 1

        boundary_edges = [e for e, c in polygon_edges.items() if c == 1]
        triangles = [t for i, t in enumerate(triangles) if i not in bad]

        for e in boundary_edges:
            triangles.append(Triangle(e[0], e[1], pt))

    result = []
    for tri in triangles:
        if not (tri.has_vertex(super_triangle[0])
                or tri.has_vertex(super_triangle[1])
                or tri.has_vertex(super_triangle[2])):
            result.append(tri)
    return result


class Mesh:
    def __init__(self):
        self.nodes = None
        self.elements = None
        self.node_to_idx = {}
        self.element_materials = []
        self.node_materials = []

    def num_nodes(self):
        return len(self.nodes)

    def num_elements(self):
        return len(self.elements)

    def get_element_centroids(self):
        result = np.zeros((len(self.elements), 2))
        for i, e in enumerate(self.elements):
            v = self.nodes[e]
            result[i] = v.mean(axis=0)
        return result

    def get_element_areas(self):
        areas = np.zeros(len(self.elements))
        for i, e in enumerate(self.elements):
            v = self.nodes[e]
            areas[i] = 0.5 * abs((v[1, 0] - v[0, 0]) * (v[2, 1] - v[0, 1])
                                 - (v[2, 0] - v[0, 0]) * (v[1, 1] - v[0, 1]))
        return areas


def generate_mesh(regions, spacing=None):
    """
    Parameters
    ----------
    regions : list of dict
        Each dict:
            'name'     : str, material name
            'polygon'  : list of (x, y) tuples, boundary vertices (CCW/CW)
            'holes'    : optional list of list of (x, y) tuples, hole polygons
        Order matters: a region may overlap previous regions, overriding them.
    spacing : float or None
        Target element edge length. None → auto from bounding box.

    Returns
    -------
    mesh : Mesh
    """
    if spacing is None:
        all_pts = []
        for r in regions:
            all_pts.extend(r["polygon"])
            for h in r.get("holes", []):
                all_pts.extend(h)
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        d = max(max(xs) - min(xs), max(ys) - min(ys))
        spacing = d / 20.0

    snap_tol = spacing * _SNAP_TOL_FACTOR

    boundary_pts = []
    for r in regions:
        for p in r["polygon"]:
            boundary_pts.append(p)

    interior_pts = []
    for r in regions:
        pts = _sample_points_in_polygon(r["polygon"], spacing)
        for p in pts:
            interior_pts.append(p)

    raw_points = boundary_pts + interior_pts
    all_points = _merge_close_points(raw_points, snap_tol)

    tris = _bowyer_watson(all_points)

    mesh = Mesh()
    nodes_list = []
    node_idx = {}
    elements = []

    tri_vertices_raw = []
    for tri in tris:
        for v in tri.vertices:
            tri_vertices_raw.append(v)
    merged_vertices = _merge_close_points(tri_vertices_raw, snap_tol)
    merged_map = {}
    for mv in merged_vertices:
        key = (round(mv[0] / snap_tol), round(mv[1] / snap_tol))
        merged_map[key] = mv

    vertex_to_node = {}
    for mv in merged_vertices:
        gx = int(round(mv[0] / snap_tol))
        gy = int(round(mv[1] / snap_tol))
        idx = len(nodes_list)
        nodes_list.append([mv[0], mv[1]])
        vertex_to_node[(gx, gy)] = idx

    for tri in tris:
        tri_indices = []
        for v in tri.vertices:
            gx = int(round(v[0] / snap_tol))
            gy = int(round(v[1] / snap_tol))
            key = (gx, gy)
            if key in vertex_to_node:
                tri_indices.append(vertex_to_node[key])
            else:
                idx = len(nodes_list)
                nodes_list.append([v[0], v[1]])
                vertex_to_node[key] = idx
                tri_indices.append(idx)
        elements.append(tri_indices)

    mesh.nodes = np.array(nodes_list, dtype=np.float64)
    mesh.elements = np.array(elements, dtype=np.int64)
    mesh.node_to_idx = vertex_to_node

    centroids = mesh.get_element_centroids()
    materials = []
    for i in range(len(mesh.elements)):
        c = centroids[i]
        mat = None
        for r in reversed(regions):
            if _point_in_polygon(c, r["polygon"]):
                is_hole = False
                for h in r.get("holes", []):
                    if _point_in_polygon(c, h):
                        is_hole = True
                        break
                if not is_hole:
                    mat = r["name"]
                    break
        if mat is None:
            mat = regions[-1]["name"]
        materials.append(mat)

    mesh.element_materials = materials

    node_mats = []
    for i in range(len(mesh.nodes)):
        node = mesh.nodes[i]
        mat = None
        for r in reversed(regions):
            if _point_in_polygon(node, r["polygon"]):
                is_hole = False
                for h in r.get("holes", []):
                    if _point_in_polygon(node, h):
                        is_hole = True
                        break
                if not is_hole:
                    mat = r["name"]
                    break
        if mat is None:
            mat = regions[-1]["name"]
        node_mats.append(mat)
    mesh.node_materials = node_mats

    return mesh
