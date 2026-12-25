"""Prepare one immutable reference per wall vertex, before training."""
import numpy as np
from scipy.sparse.csgraph import dijkstra

from config import ConcaveReference as Settings, MeshGeneration as Mesh
from fan_geometry import sharp_chains, wall_graph, norm


def blend_reference(normals, guides, distance, core, outer):
    """Smoothstep on wall distance. Keep the two endpoint fields exact."""
    if not 0 <= core < outer or not np.isfinite(outer):
        raise ValueError("Expected 0 <= core < outer with finite radii")
    x = np.clip((outer - distance) / (outer - core), 0., 1.)
    alpha = x*x*(3. - 2.*x)
    ref = normals.copy()
    ref[alpha == 1.] = guides[alpha == 1.]
    band = (alpha > 0.) & (alpha < 1.)
    a = alpha[band, None]
    mixed = (1.-a)*normals[band] + a*guides[band]
    lengths = norm(mixed)
    if np.any(lengths < 1.e-8) or not np.isfinite(lengths).all():
        raise ValueError("Undefined concave reference. Check WEDGE directions.")
    ref[band] = mixed / lengths[:, None]
    return ref, alpha


def build_reference(mesh, normals, guides, scale):
    height = Mesh.FIRST_LAYER_THICKNESS * np.sum(Mesh.GROWTH_RATE**np.arange(Mesh.REFERENCE_LAYERS))
    core, outer = height*Settings.CORE_FRACTION, height*Settings.OUTER_FRACTION
    if not 0 <= core < outer <= height:
        raise ValueError("Concave radii must lie within the V4 fan exclusion distance")
    chains = sharp_chains(mesh, False)
    distance = np.full(len(normals), np.inf)
    if chains:
        # A surface path cannot jump across a narrow gap to a nearby sheet.
        distance = dijkstra(wall_graph(mesh), indices=np.concatenate(chains),
                            directed=True, min_only=True)
    if Settings.ENABLED:
        ref, alpha = blend_reference(normals, guides, distance, core, outer)
    else:
        ref, alpha = normals.copy(), np.zeros(len(normals))
    print(f"Concave reference: enabled={Settings.ENABLED}, chains={list(map(len, chains))}, "
          f"radii in input units=({core*scale:.5f}, {outer*scale:.5f}), "
          f"core={(alpha==1).sum()}, transition={((alpha>0)&(alpha<1)).sum()}, "
          f"unchanged={(alpha==0).sum()}")
    return ref, alpha, distance
