from matplotlib import pyplot as plt

from GeneticSolver import GeneticSolver
from KnapsackProblem import KnapsackProblem

# if __name__ == '__main__':
#     prob = KnapsackProblem("instances_01_KP/low-dimensional/f1_l-d_kp_10_269")
#     prob.display_problem_details()
#     solver = GeneticSolver(prob, 10)
#     best_sack = solver.solve(100, 10, 5, 3)
#     solver.plot_history()

if __name__ == '__main__':
    prob = KnapsackProblem("instances_01_KP/large_scale/knapPI_3_10000_1000_1")
    prob.display_problem_details()
    solver = GeneticSolver(prob, 100)
    best_sack = solver.solve(150, 200, 20, 5, .2)
    print(best_sack.eval(prob))
    solver.plot_history()
    solver2 = GeneticSolver(prob, 100)
    best_sack2 = solver2.solve(150, 200, 20, 5, .2, False)
    print(best_sack2.eval(prob))
    solver2.plot_history()
    plt.show()