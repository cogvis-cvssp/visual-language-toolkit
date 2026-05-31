"""Tests for rotation conversion utilities."""

import numpy as np
import pytest

from sltk.data.rotations import (
    RotationConverter,
    axis_angle_to_matrix,
    matrix_to_6d,
    matrix_to_axis_angle,
    rotation_6d_to_matrix,
)


class TestAxisAngleToMatrix:
    """Tests for axis-angle to rotation matrix conversion."""

    def test_identity(self):
        """Zero axis-angle should give identity matrix."""
        aa = np.array([0.0, 0.0, 0.0])
        mat = axis_angle_to_matrix(aa)

        expected = np.eye(3)
        np.testing.assert_array_almost_equal(mat, expected, decimal=5)

    def test_90_degree_rotation(self):
        """Test 90 degree rotation around z-axis."""
        # 90 degrees = pi/2 radians around z-axis
        aa = np.array([0.0, 0.0, np.pi / 2])
        mat = axis_angle_to_matrix(aa)

        # Expected: rotate x to y, y to -x
        expected = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
        np.testing.assert_array_almost_equal(mat, expected, decimal=5)

    def test_batch(self):
        """Test batch conversion."""
        aa = np.random.randn(10, 3)
        mat = axis_angle_to_matrix(aa)

        assert mat.shape == (10, 3, 3)

    def test_roundtrip(self):
        """Test axis-angle -> matrix -> axis-angle roundtrip."""
        aa_original = np.array([0.1, 0.2, 0.3])
        mat = axis_angle_to_matrix(aa_original)
        aa_recovered = matrix_to_axis_angle(mat)

        # Should recover original (up to sign ambiguity for pi rotations)
        np.testing.assert_array_almost_equal(aa_original, aa_recovered, decimal=5)

    @pytest.mark.parametrize(
        "aa",
        [
            [np.pi, 0.0, 0.0],
            [0.0, np.pi, 0.0],
            [0.0, 0.0, np.pi],
            [np.pi / np.sqrt(2), np.pi / np.sqrt(2), 0.0],  # 180 deg about a diagonal
        ],
        ids=["x_axis", "y_axis", "z_axis", "diagonal"],
    )
    def test_roundtrip_180_degrees(self, aa):
        """180-degree rotations must recover the correct axis.

        Regression: the skew-symmetric axis recovery degenerates at theta=pi
        (sin(theta)=0), which previously returned the wrong axis [0,0,pi].
        """
        mat = axis_angle_to_matrix(np.array(aa, dtype=np.float64))
        recovered = matrix_to_axis_angle(mat)
        # Rotation-by-pi axis is recovered up to overall sign, so compare
        # via the reconstructed matrix rather than the raw vector.
        mat2 = axis_angle_to_matrix(recovered)
        np.testing.assert_allclose(mat, mat2, atol=1e-6)


class TestMatrixTo6D:
    """Tests for rotation matrix to 6D conversion."""

    def test_identity(self):
        """Identity matrix should give [1,0,0, 0,1,0]."""
        mat = np.eye(3)
        r6d = matrix_to_6d(mat)

        expected = np.array([1, 0, 0, 0, 1, 0])
        np.testing.assert_array_almost_equal(r6d, expected, decimal=5)

    def test_roundtrip(self):
        """Test matrix -> 6D -> matrix roundtrip."""
        # Create a valid rotation matrix
        aa = np.array([0.1, 0.2, 0.3])
        mat_original = axis_angle_to_matrix(aa)

        r6d = matrix_to_6d(mat_original)
        mat_recovered = rotation_6d_to_matrix(r6d)

        np.testing.assert_array_almost_equal(mat_original, mat_recovered, decimal=5)


class TestRotation6DToMatrix:
    """Tests for 6D to rotation matrix conversion."""

    def test_orthogonalization(self):
        """Test that output is a valid rotation matrix."""
        # Input slightly non-orthogonal 6D
        r6d = np.array([1.01, 0.01, 0.01, 0.01, 0.99, 0.01])
        mat = rotation_6d_to_matrix(r6d)

        # Check orthogonality: R^T @ R = I
        rtrt = mat.T @ mat
        np.testing.assert_array_almost_equal(rtrt, np.eye(3), decimal=5)

        # Check determinant = 1 (proper rotation, not reflection)
        det = np.linalg.det(mat)
        np.testing.assert_almost_equal(det, 1.0, decimal=5)


class TestRotationConverter:
    """Tests for RotationConverter class."""

    @pytest.mark.parametrize(
        "target_format, expected_shape",
        [
            ("rotation_6d", (6,)),
            ("rotation_matrix", (3, 3)),
        ],
        ids=["to_6d", "to_matrix"],
    )
    def test_from_axis_angle_shape(self, target_format, expected_shape):
        """Test conversion from axis-angle yields the expected output shape."""
        converter = RotationConverter(target_format=target_format)

        aa = np.array([0.1, 0.2, 0.3])
        out = converter.from_axis_angle(aa)

        assert out.shape == expected_shape

    def test_convert_method(self):
        """Test the convert method."""
        converter = RotationConverter(target_format="rotation_6d")

        aa = np.array([0.1, 0.2, 0.3])
        r6d = converter.convert(aa, source_format="axis_angle")

        # Should be same as from_axis_angle
        expected = converter.from_axis_angle(aa)
        np.testing.assert_array_almost_equal(r6d, expected)
