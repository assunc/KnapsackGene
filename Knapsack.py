import numpy as np

from KnapsackProblem import KnapsackProblem

from line_profiler import profile

def random_bit_array(n, p):
    return np.random.choice(a=[True, False], size=n, p=[p, 1-p])

class Knapsack:
    def __init__(self, sack: np.ndarray[bool]):
        self.sack = sack
        self.score = None
        self.weight = None
        self.local_searched = False

    @staticmethod
    def random(n_items: int, p: float = .5):
        return Knapsack(random_bit_array(n_items, p))

    def distance(self, other: "Knapsack"):
        return np.count_nonzero(self.sack ^ other.sack)

    def mutate(self, p: float = .05):
        mutation = random_bit_array(len(self.sack), p)
        self.sack = mutation ^ self.sack

    def uniform_crossover(self, other: "Knapsack"):
        cross = random_bit_array(len(self.sack), .5)
        return Knapsack((self.sack & cross) | (other.sack & ~cross))

    @profile
    def local_search(self, problem: KnapsackProblem):
        if self.local_searched:
            return
        self.eval(problem)
        weight = self.weight
        for i in (~self.sack & (problem.weights < problem.max_weight - self.weight)).nonzero()[0]:
            if weight + problem.weights[i] <= problem.max_weight:
                self.sack[i] = True
                weight += problem.weights[i]
            else:
                break
        if weight > self.weight:
            self.score = None
            self.eval(problem)
        self.local_searched = True

    @profile
    def eval(self, problem: KnapsackProblem):
        if self.score is not None:
            return self.score
        value, weight = 0, 0
        w_cumsum = problem.weights[self.sack].cumsum()
        limit = np.argmax(w_cumsum > problem.max_weight)
        self.weight = w_cumsum[limit-1]
        self.score = problem.values[self.sack][:limit].sum()
        return value

    def __str__(self):
        return str([int(i) for i in self.sack])
