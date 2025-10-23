import heapq
import random
import time
from typing import List

from matplotlib import pyplot as plt

from Knapsack import Knapsack
from KnapsackProblem import KnapsackProblem

from line_profiler import profile

class GeneticSolver:
    def __init__(self, problem: KnapsackProblem, pop_size: int):
        self.problem = problem
        self.pop_size = pop_size
        self.population = []
        self.history = []

    def initialize(self, p):
        for i in range(self.pop_size):
            self.population.append(Knapsack.random(self.problem.n_items, p))

    def local_search(self, population: List[Knapsack]):
        for i in range(len(population)):
            population[i].local_search(self.problem)

    @staticmethod
    def mutate(offspring: List[Knapsack]):
        for i in range(len(offspring)):
            offspring[i].mutate()

    @staticmethod
    def recombine(mating_pool: List[Knapsack], n_children: int):
        return [random.choice(mating_pool).uniform_crossover(random.choice(mating_pool)) for _ in range(n_children)]

    def k_tournament(self, l: int, k: int, diverse: bool = True):
        if not diverse:
            return [max(random.choices(self.population, k=k), key=lambda x: x.eval(self.problem)) for _ in range(l)]
        pool = []
        sample_pool = self.population.copy()
        for _ in range(l):
            sample = max(random.choices(sample_pool, k=k), key=lambda x: x.eval(self.problem))
            neighbor = min(random.choices(sample_pool, k=2*k), key=lambda x: x.distance(sample))
            if neighbor.eval(self.problem) > sample.eval(self.problem):
                sample, neighbor = sample, neighbor
            sample_pool.remove(neighbor)
            pool.append(sample)
        return pool

    def mu_plus_lam_selection(self, offspring: List[Knapsack]):
        return heapq.nlargest(self.pop_size, self.population + offspring, key=lambda x: x.eval(self.problem))

    @profile
    def solve(self, n_generations: int, n_children, n_selected, k, p=.5, diverse=True):
        start_t = time.time()
        self.initialize(p)
        self.local_search(self.population)
        self.history = []
        curr_best = None
        for generation in range(n_generations):
            selected = self.k_tournament(n_selected, k, diverse)
            children = self.recombine(selected, n_children)
            self.mutate(children)
            self.local_search(children)
            self.population = self.mu_plus_lam_selection(children)
            curr_best = max(self.population, key=lambda p: p.eval(self.problem))
            best_score = curr_best.eval(self.problem)
            self.history.append(best_score)
            self.print_progress_bar(generation+1, n_generations, best_score)
        print()
        print(f"Search completed in {time.time() - start_t:.3f} seconds")
        return curr_best

    @staticmethod
    def print_progress_bar(generation, max_generations, score):
        percent = "{0:.1f}".format(100 * (generation / max_generations))
        filled_length = 80 * generation // max_generations
        blocks = ['', '▏', '▎', '▍', '▌', '▋', '▊', '▉']
        bar = '█' * (filled_length // 8) + blocks[filled_length % 8] + '-' * int(10 - filled_length / 8)
        print(f'\r{percent}% |{bar}| {generation}/{max_generations}, best score = {score}', end='')

    def plot_history(self):
        plt.plot(self.history)
        # plt.show()
