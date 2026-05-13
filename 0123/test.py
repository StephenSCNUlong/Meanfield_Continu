import unittest
import numpy as np
import time
import sys
import os

# Ensure the current directory is in the path to import the sibling file
sys.path.append(os.getcwd())

try:
    # Attempt to import the class from the notebook/module
    # Note: If running in a pure python environment, new_test_RBF.ipynb needs to be converted to .py
    # or an import hook for notebooks must be active.
    from new_test_RBF import RealSystemSimulator
except ImportError:
    # Fallback/Mock for demonstration if the import environment isn't set up
    print("Module 'new_test_RBF' not found. Please ensure it is importable.")
    raise

class TestRBFInterpolation(unittest.TestCase):
    def setUp(self):
        # We use __new__ to instantiate the class without calling __init__
        # This avoids the dependency on 'n_per_side' which might not be set in the incomplete snippet
        # and allows us to test the utility method _RBF_interp in isolation.
        self.sim = RealSystemSimulator.__new__(RealSystemSimulator)

    def test_scalar_field_accuracy(self):
        """Test interpolation accuracy on a known 3D scalar field."""
        # Ground truth function: f(x,y,z) = 0.5*x + 0.2*y - 0.1*z
        def ground_truth(p):
            return 0.5 * p[:, 0] + 0.2 * p[:, 1] - 0.1 * p[:, 2]

        # 1. Generate Source Points (Random cloud in [-10, 10])
        n_source = 100
        source_points = np.random.uniform(-10, 10, (n_source, 3))
        source_values = ground_truth(source_points)

        # 2. Generate Query Points
        n_query = 20
        query_points = np.random.uniform(-5, 5, (n_query, 3))
        expected_values = ground_truth(query_points)

        # 3. Perform Interpolation
        # k=20 for local neighborhood
        interpolated = self.sim._RBF_interp(query_points, source_points, source_values, k=30)

        # 4. Check Error (RMSE)
        rmse = np.sqrt(np.mean((interpolated - expected_values)**2))
        print(f"\nScalar Field RMSE: {rmse:.6f}")
        
        # Since the function is linear and RBF (thin_plate_spline) handles linear and curvature well,
        # error should be very small/negligible.
        self.assertLess(rmse, 1e-4, "RBF Interpolation should accurately reconstruction linear fields")

    def test_vector_field_interpolation(self):
        """Test interpolation when values are vectors (e.g. Velocity field)."""
        # Vector field V(x,y,z) = [x, y, z]
        n_source = 100
        source_points = np.random.uniform(-10, 10, (n_source, 3))
        source_values = source_points  # Value equals position

        query_points = np.random.uniform(-5, 5, (10, 3))
        
        interpolated = self.sim._RBF_interp(query_points, source_points, source_values, k=30)
        
        # Check shape
        self.assertEqual(interpolated.shape, query_points.shape)
        
        # Check values
        rmse = np.sqrt(np.mean((interpolated - query_points)**2))
        print(f"Vector Field RMSE: {rmse:.6f}")
        self.assertLess(rmse, 1e-4)

    def test_rbf_performance_large_scale(self):
        """Test performance with 512 agents (8x8x8 array equivalent)."""
        n_agents = 512
        
        # Create a grid-like structure with noise
        points = np.random.uniform(-30, 30, (n_agents, 3))
        values = np.sin(points[:, 0]) * np.cos(points[:, 1])
        
        # Query at original points (reconstruction)
        start_time = time.perf_counter()
        
        _ = self.sim._RBF_interp(points, points, values, k=40)
        
        end_time = time.perf_counter()
        duration = end_time - start_time
        
        print(f"\nPerformance [{n_agents} agents]: {duration*1000:.2f} ms")
        
        # Basic sanity check: 512 points should be interpolated reasonably fast (< 200ms usually)
        self.assertLess(duration, 1.0, "Interpolation is too slow for real-time simulation")

if __name__ == '__main__':
    # argv=['first-arg-is-ignored'] is required when running inside Jupyter
    unittest.main(argv=['first-arg-is-ignored'], exit=False)