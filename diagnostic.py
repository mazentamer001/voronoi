import sys
import numpy as np
from scipy.spatial import cKDTree
from load_cone_map import load_cone_map
from clean_cones import clean_cones_report

cones = load_cone_map(sys.argv[1])          # raw cones, straight from the map file

r = clean_cones_report(cones, dist_tol=1.0, cross_tol=0.0)   # cross_tol=0 -> don't merge blue/yellow
c = r.cones
p = cKDTree(c[:, :2]).query_pairs(3.0, output_type="ndarray")
d = np.linalg.norm(c[p[:, 0], :2] - c[p[:, 1], :2], axis=1)
by = np.isin(c[p[:, 0], 2], [0, 1]) & np.isin(c[p[:, 1], 2], [0, 1])
cross = by & (c[p[:, 0], 2] != c[p[:, 1], 2])
bins = [0, .5, 1, 1.5, 2, 2.5, 3]
print("blue-yellow pairs:", np.histogram(d[cross], bins)[0])
print("same-colour pairs:", np.histogram(d[by & ~cross], bins)[0])