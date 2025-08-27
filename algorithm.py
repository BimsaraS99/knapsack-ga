from random import choices
from typing import List, Tuple
from collections import namedtuple

# ------------------ Data Structures ------------------
Genome = List[int]        # A genome = list of 0s and 1s
Population = List[Genome] # A population = list of genomes
Thing = namedtuple('Thing', ['name', 'value', 'weight'])

# Example items
things = [
    Thing('clock', 175, 10),
    Thing('painting', 90, 9),
    Thing('radio', 20, 4),
    Thing('vase', 50, 2),
    Thing('book', 10, 1),
    Thing('computer', 200, 20)
]


# ------------------ Genetic Algorithm Components ------------------

def generate_genome(length: int, gene_set: List[int]) -> Genome:
    """Generate a random genome of given length from the gene set."""
    return choices(gene_set, k=length)


def generate_population(pop_size: int, genome_length: int, gene_set: List[int]) -> Population:
    """Generate a population of random genomes."""
    return [generate_genome(genome_length, gene_set) for _ in range(pop_size)]


def fitness(genome: Genome, things: List[Thing], weight_limit: int) -> int:
    """
    Calculate the fitness of a genome.
    - Each 1 in the genome means the corresponding item is included.
    - If total weight exceeds the limit, fitness = 0.
    """
    if len(genome) != len(things):
        raise ValueError("Genome length and number of things must be the same.")
    
    total_value, total_weight = 0, 0

    for gene, thing in zip(genome, things):
        if gene == 1:  # include this item
            total_value += thing.value
            total_weight += thing.weight
            if total_weight > weight_limit:
                return 0
    return total_value


def select_parents(population: Population, fitnesses: List[int]) -> List[Genome]:
    """
    Select two parents from the population based on fitness.
    - Probability proportional to fitness (roulette wheel selection).
    - If all fitnesses are 0 → select random parents.
    """
    total_fitness = sum(fitnesses)
    if total_fitness == 0:
        return choices(population, k=2)

    probabilities = [f / total_fitness for f in fitnesses]
    return choices(population, weights=probabilities, k=2)


def single_point_crossover(parent1: Genome, parent2: Genome) -> Tuple[Genome, Genome]:
    """Perform single-point crossover between two parents."""
    if len(parent1) != len(parent2):
        raise ValueError("Parents must be of the same length.")
    
    point = choices(range(1, len(parent1)), k=1)[0]
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    
    return child1, child2


def mutate(genome: Genome, mutation_rate: float = 0.2) -> Genome:
    """Mutate a genome by flipping genes with a certain mutation rate."""
    new_genome = []
    for gene in genome:
        mutate_this_gene = choices(
            [True, False],
            weights=[mutation_rate, 1 - mutation_rate]
        )[0]

        new_genome.append(1 - gene if mutate_this_gene else gene)
    return new_genome


# ------------------ Main GA Runner ------------------

def run_genetic_algorithm(
    things: List[Thing],
    weight_limit: int,
    pop_size: int = 10,
    genome_length: int = None,
    gene_set: List[int] = [0, 1],
    generations: int = 10
):
    """Run the genetic algorithm to solve the knapsack problem."""
    if genome_length is None:
        genome_length = len(things)
    
    # Initialize population
    population = generate_population(pop_size, genome_length, gene_set)

    for generation in range(generations):
        fitnesses = [fitness(genome, things, weight_limit) for genome in population]
        best = max(population, key=lambda g: fitness(g, things, weight_limit))
        best_fit = fitness(best, things, weight_limit)

        print(f"Generation {generation + 1}: Best Fitness = {best_fit}, Genome = {best}")

        # Elitism: keep the best genome
        new_population = [best]

        # Fill rest of population
        while len(new_population) < pop_size:
            parent1, parent2 = select_parents(population, fitnesses)
            child1, child2 = single_point_crossover(parent1, parent2)
            new_population.append(mutate(child1))
            if len(new_population) < pop_size:
                new_population.append(mutate(child2))
        
        population = new_population

    # Final best solution
    best_genome = max(population, key=lambda g: fitness(g, things, weight_limit))
    best_fitness = fitness(best_genome, things, weight_limit)

    print("\nFinal best genome:", best_genome)
    print("Best value:", best_fitness)
    print("Items selected:")
    for gene, thing in zip(best_genome, things):
        if gene == 1:
            print(f"- {thing.name} (value: {thing.value}, weight: {thing.weight})")

    return best_genome, best_fitness


# ------------------ Run Example ------------------

if __name__ == "__main__":
    weight_limit = 20
    run_genetic_algorithm(things, weight_limit)
