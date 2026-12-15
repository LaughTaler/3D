"""CPU checks for V5 wall reference and read-only front diagnostics."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import trimesh

from config import ConcaveReference as Settings
from concave_reference import blend_reference, build_reference
from concave_check import crossing_count, report_layers
from utils import calculate_f_d, mixed_field


def folded_wall(reverse=False):
    # The two flat strips meet in a 90-degree valley along x.
    pts = [(x, y, abs(y)) for x in range(16) for y in (-.001, 0., .001)]
    faces = []
    for i in range(45):
        if i % 3 != 2:
            faces.extend([[i, i+3, i+4], [i, i+4, i+1]])
    # A separate sheet close in space must not pick up the crease.
    pts.extend([(0., 0., .0001), (.002, 0., .0001), (0., .002, .0001)])
    faces.append([48,49,50])
    return trimesh.Trimesh(pts, np.asarray(faces)[:, ::-1] if reverse else faces, process=False)


class ReferenceTests(unittest.TestCase):
    def test_core_band_and_exterior(self):
        n = np.tile([1.,0.,0.], (5,1))
        g = np.tile([0.,1.,0.], (5,1))
        r, a = blend_reference(n, g, np.array([0.,1.,2.,3.,np.inf]), 1., 3.)
        np.testing.assert_allclose(a, [1.,1.,.5,0.,0.])
        np.testing.assert_array_equal(r[:2], g[:2])
        np.testing.assert_array_equal(r[3:], n[3:])
        np.testing.assert_allclose(r[2], [2**-.5,2**-.5,0.])
        np.testing.assert_allclose(np.linalg.norm(r, axis=1), 1.)
        v = torch.tensor(r)
        field = mixed_field(-v, v, calculate_f_d(torch.zeros(5,1)))
        torch.testing.assert_close(torch.nn.functional.normalize(field), v)

    def test_concave_chain_does_not_jump_gap(self):
        wall = folded_wall()
        n = np.array(wall.vertex_normals)
        g = np.tile([0.,0.,1.], (len(n),1))
        ref, alpha, d = build_reference(wall, n, g, 1.)
        self.assertEqual((d==0).sum(), 16)
        self.assertTrue(np.isinf(d[-3:]).all())
        np.testing.assert_array_equal(alpha[:48], 1.)
        np.testing.assert_array_equal(ref[:48], g[:48])
        np.testing.assert_array_equal(ref[-3:], n[-3:])
        with patch.object(Settings, "ENABLED", False):
            ref, alpha, _ = build_reference(wall, n, g, 1.)
            np.testing.assert_array_equal(ref, n)
            self.assertFalse(alpha.any())

    def test_convex_crease_is_untouched(self):
        mesh = folded_wall(True)
        n = np.array(mesh.vertex_normals)
        ref, alpha, _ = build_reference(mesh, n, -n, 1.)
        np.testing.assert_array_equal(ref, n)
        self.assertFalse(alpha.any())

    def test_invalid_blend_is_rejected(self):
        v = np.eye(3)
        with self.assertRaises(ValueError):
            blend_reference(v, -v, np.ones(3), 0., 2.)

    def test_proper_crossings_only(self):
        p = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                      [.1,.1,-1.],[.1,.1,1.],[1.,1.,0.]])
        faces = np.arange(6).reshape(2,3)
        self.assertEqual(crossing_count(p, faces), 1)
        self.assertEqual(crossing_count(p, faces[::-1]), 1)
        self.assertEqual(crossing_count(p, np.array([[0,1,2],[3,4,2]])), 0)
        p[3,2] = 0.
        self.assertEqual(crossing_count(p, faces), 0)

    def test_membership_follows_connectivity(self):
        wall = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                         [10.,0.,0.],[11.,0.,0.],[10.,1.,0.]])
        geo = dict(inner_vertices=wall, inner_faces=np.arange(6).reshape(2,3),
                   crease_distance=np.array([0.,1.,1.,10.,11.,11.]))
        p = np.vstack([wall, wall[::-1]+[0,0,1], wall+[0,0,2]])
        cells = [(0,1,2,11,10,9),(3,4,5,8,7,6),(8,7,6,15,16,17),(11,10,9,12,13,14)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'check.csv'
            report_layers(p, cells, np.array([0,1,0,1],bool), geo, 2., path)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['local_prisms'] for row in rows], ['1','1'])
            self.assertEqual([row['local_inverted'] for row in rows], ['0','1'])


if __name__ == "__main__":
    unittest.main()
