from typing import List

import numpy as np


class KnapsackProblem:
    def __init__(self, filename):
        self.n_items: int = 0
        self.max_weight: int = 0
        self.values: np.ndarray[int]
        self.weights: np.ndarray[int]

        try:
            with open(filename, 'r') as f:
                lines = f.readlines()

            # Parse the first line (n_items and max_weight)
            header = lines[0].strip().split()
            self.n_items = int(header[0])
            self.max_weight = int(header[1])

            # Parse the remaining lines (value and weight for each item)
            item_data_lines = [line.strip() for line in lines[1:] if line.strip()]

            items = []
            for i, line in enumerate(item_data_lines):
                parts = line.split()
                if len(parts) != 2:
                    continue
                try:
                    value = int(parts[0])
                    weight = int(parts[1])
                    density = value / weight if weight > 0 else float('inf')
                    items.append((density, value, weight))
                except ValueError:
                    continue

            # Sort items by value density in descending order
            items.sort(key=lambda x: x[0], reverse=True)

            self.values = np.array([item[1] for item in items])
            self.weights = np.array([item[2] for item in items])
            self.n_items = len(self.values)

        except FileNotFoundError:
            print(f"Error: file '{filename}' was not found.")

    def display_problem_details(self):
        print("\n--- Knapsack Problem Details ---")
        print(f"Total Items (N): {self.n_items}")
        print(f"Max Capacity (W): {self.max_weight}")
        print("\nItem Data (Value, Weight):")
        # for i in range(self.n_items):
        #     print(f"Item {i + 1}: ({self.values[i]}, {self.weights[i]})")
        print("------------------------------")
