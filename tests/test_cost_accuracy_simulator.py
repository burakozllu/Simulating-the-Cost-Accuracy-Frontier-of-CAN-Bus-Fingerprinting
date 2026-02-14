import unittest
from src.cost_accuracy_simulator import CostAccuracySimulator, load_data, preprocess_data, plot_frontier

class TestCostAccuracySimulator(unittest.TestCase):
    def setUp(self):
        self.simulator = CostAccuracySimulator()
        self.input_data = 'sample_data'
        self.model_complexity = 5

    def test_calculate_cost(self):
        cost = self.simulator.calculate_cost(self.input_data, self.model_complexity)
        self.assertIsInstance(cost, float)

    def test_calculate_accuracy(self):
        accuracy = self.simulator.calculate_accuracy(self.input_data, self.model_complexity)
        self.assertIsInstance(accuracy, float)

    def test_simulate(self):
        frontier = self.simulator.simulate(100, 0.8)
        self.assertIsInstance(frontier, list)

    def test_calculate_cost_with_empty_data(self):
        with self.assertRaises(ValueError):
            self.simulator.calculate_cost('', self.model_complexity)

    def test_calculate_accuracy_with_invalid_model_complexity(self):
        with self.assertRaises(ValueError):
            self.simulator.calculate_accuracy(self.input_data, -1)

    def test_simulate_with_zero_iterations(self):
        with self.assertRaises(ValueError):
            self.simulator.simulate(0, 0.8)

if __name__ == '__main__':
    unittest.main()