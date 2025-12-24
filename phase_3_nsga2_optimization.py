import random
from deap import base, creator, tools, algorithms
from config import CONFIG

class MultiObjectiveOptimizer:
    def __init__(self, model_results, X_test, y_test):
        self.model_results = model_results
        self.config = CONFIG

    def setup_nsga2(self):
        if hasattr(creator, "FitnessMulti"): del creator.FitnessMulti
        if hasattr(creator, "Individual"): del creator.Individual
        creator.create("FitnessMulti", base.Fitness, weights=(1.0, 2.0, 1.0, -0.5, -4.0))
        creator.create("Individual", list, fitness=creator.FitnessMulti)
        self.toolbox = base.Toolbox()
        self.toolbox.register("attr_model", lambda: random.choice(list(self.model_results.keys())))
        self.toolbox.register("individual", tools.initRepeat, creator.Individual, self.toolbox.attr_model, n=1)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("evaluate", self._evaluate)
        self.toolbox.register("mate", lambda i1, i2: (i2, i1) if random.random() < 0.5 else (i1, i2))
        self.toolbox.register("mutate", lambda ind: (ind, ))
        self.toolbox.register("select", tools.selNSGA2)

    def _evaluate(self, ind):
        m = self.model_results[ind[0]]['metrics']
        return (m['accuracy'], m['recall'], m['f1_score'], m['inference_latency'], m['overfit_gap'])

    def optimize(self):
        self.setup_nsga2()
        pop = self.toolbox.population(n=self.config['nsga2']['population_size'])
        algorithms.eaSimple(pop, self.toolbox, cxpb=0.5, mutpb=0.2, ngen=self.config['nsga2']['generations'], verbose=False)
        best_name = tools.selBest(pop, 1)[0][0]
        pareto_ranks = {m: (1 if m == best_name else 2) for m in self.model_results.keys()}
        return {"best_model_name": best_name, "pareto_ranks": pareto_ranks}