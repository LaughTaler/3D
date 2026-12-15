"""Checks for paired convex-reference runs and measurements on actual cells."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from scipy.sparse import csr_matrix

from config import ConvexReference
from convex_reference import add_convex_reference, convex_weights
from fan_check import fan_stats, report_fans


class TestConvex(unittest.TestCase):
    def test_weight_limits(self):
        d = np.array([0., .415, .83, np.inf, 0., 0.])
        crease = np.array([np.inf, 1., 1., 1., .83, .915])
        np.testing.assert_allclose(convex_weights(d, crease, 1.), [1.,.5,0.,0.,0.,.5])

    def test_control_retains_same_sections_and_protected_reference(self):
        normals = np.tile([1.,0.,0.], (8,1))
        guides = np.tile([0.,1.,0.], (8,1))
        base = normals.copy()
        base[6] = [0.,0.,1.]
        ca = np.zeros(8)
        ca[6] = 1.
        crease = np.full(8, np.inf)
        crease[6] = 0.
        rows = np.arange(5)[None,:]
        frames = np.eye(3)[None,:2]
        graph = csr_matrix((np.full(2,.003), ([4,5],[5,6])), shape=(8,8))
        args = (None,normals,guides,base,ca,crease)
        with patch("convex_reference.fan_sections", return_value=(rows,frames,None)), \
                patch("convex_reference.wall_graph", return_value=graph):
            ref, beta, *main = add_convex_reference(*args)
            with patch.object(ConvexReference, "ENABLED", False):
                ref0, zero, *control = add_convex_reference(*args)
        np.testing.assert_array_equal(ref[:5], guides[:5])
        self.assertTrue(0 < beta[5] < 1)
        np.testing.assert_array_equal(ref[6:], base[6:])
        np.testing.assert_allclose(np.linalg.norm(ref,axis=1),1.)
        np.testing.assert_array_equal(ref0,base)
        self.assertFalse(zero.any())
        for a,b in zip(main,control):
            np.testing.assert_array_equal(a,b)

    def test_no_match(self):
        ref = np.eye(3)
        with patch("convex_reference.detect_fans", return_value=([], None)):
            r, b, rows, *_ = add_convex_reference(None, ref, ref, ref, np.zeros(3), np.zeros(3))
        np.testing.assert_array_equal(r,ref)
        self.assertFalse(len(rows) or b.any())

    def test_postprocessing_tracks_renumbered_columns(self):
        a = np.linspace(.4,-.4,5)
        u = np.stack([np.cos(a),np.sin(a),0*a],1)
        axes = np.eye(3)[None,:2]
        gaps, cv, progress = fan_stats(u[None],axes,1.)
        self.assertLess(cv[0],1.e-12)
        np.testing.assert_allclose(progress,1.)
        np.testing.assert_allclose(gaps,np.degrees(.2))
        wall = np.column_stack([np.arange(5),np.zeros((5,2))])
        points = np.vstack([wall,(wall+u)[::-1],wall+3*u])
        f = np.array([[0,1,2],[2,3,4]])
        cells = np.vstack([np.c_[f,9-f],np.c_[9-f,10+f]])
        geo = dict(fan_rows=np.arange(5)[None],fan_axes=axes,inner_faces=f)
        with TemporaryDirectory() as folder:
            report_fans(points,cells,np.array([0,1,0,0],bool),geo,[1.,2.],Path(folder))
            with (Path(folder)/"fan_check.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["fan_inverted"] for r in rows], ["1","0"])
            self.assertTrue(all(float(r["median_cv"]) < 1.e-12 for r in rows))
            self.assertTrue(all(int(r["below_min_progress"]) == 0 for r in rows))


if __name__ == "__main__":
    unittest.main()
