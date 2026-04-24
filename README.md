# NeuroEvolution101
- A neural network project built in Python using Genetic Algorithms (Neuroevolution) to solve logic gates.

This project explores procedural intelligence by training a **Multilayer Perceptron (MLP)** without using Backpropagation. Instead, it uses **Evolutionary Computation** where a population of networks competes to solve non-linear problems like XOR. Each network's weights and biases are treated as genetic material that evolves over generations.

All networks have the same structure with 2 inputs, 1 output and a customizable hidden layer size.

The algorithm used is Genetic Algorithm with elites and rank selection for parent selection.
- The best [elites number] solution of each population are selected for the next population.
- During parent selection, the better the parent fitness the higher are its chances of being selected.
- Crossover is uniform: There's a 50% chance to get data from either parent
- Each weight and bias has a small chance of being mutated.

## Goal
- Practice and understand the inner workings of Neural Networks (Feedforward).
- Implement Neuroevolution (Crossover, Mutation, and Selection) from scratch.
- Master matrix manipulation with NumPy.

## Tools
- [Python] Main language.
- [NumPy] High-performance matrix algebra for weights and biases.
- [UUID] Unique identification for individual networks to track lineages.

## How to Use
- Clone the repository.
- Ensure NumPy is installed: `pip install numpy`.
- Execute `python main.py`.
- NETWORK_STRUCTURE: Describes the hidden layer structure. Pass a list with the number of neurons each hidden layers will have. They will always be fully connected.
- NAND, XOR, XNOR: Truth tables to be used in tests. New ones can be written.
- The GA parameters may also be altered: popSize, genMax, elite (number of elites for each population) and tests.
  - More than one test may be used as fitness. It's interesting to see how the algorithm tries hard.

## Status
- [FINISHED]
- Future plans: Use implementation in another project. (Tamagoshi personality... hehe)