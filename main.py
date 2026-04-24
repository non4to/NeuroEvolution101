import numpy as np, random as rd, uuid, sys

INNER_LAYER_STRUCTURE = [1]

NAND = {(0,0):1,
        (0,1):0,
        (1,0):0,
        (1,1):0}

XOR =  {(0,0):0,
        (0,1):1,
        (1,0):1,
        (1,1):0}

XNOR =  {(0,0):1,
        (0,1):0,
        (1,0):0,
        (1,1):1}


class Network():
    def __init__(self, neuronPerLayers:list[int], weights:np.ndarray=None, biases:np.ndarray=None):
        self.id = str(uuid.uuid4())[:8]
        self.neuronPerLayers = neuronPerLayers.copy()
        self.neuronPerLayers.insert(0,2)
        self.neuronPerLayers.append(1)
        self.fit = 9999
        if weights and biases:
            self.weights = weights
            self.biases = biases
        else:

            self.initialize()

    def __eq__(self, other):
        if not isinstance(other, Network):
            return False
        return self.id == other.id

    def __hash__(self):
        return hash(self.id)

    def initialize(self) -> None:
        weights = []
        biases = []

        for i in range(len(self.neuronPerLayers)-1):  
            weights.append(np.random.uniform(-1, 1, size=(self.neuronPerLayers[i], self.neuronPerLayers[i+1])))
            biases.append(np.random.uniform(-1, 1, size=(self.neuronPerLayers[i+1])))

        self.weights = weights
        self.biases = biases

    def getOutput(self, input:np.array) -> int: 
        a0 = input
        for i in range(len(self.weights)):
            a1 = np.dot(a0, self.weights[i]) + self.biases[i]
            #reLU
            a0 = np.maximum(0,a1)

        if a0 > 0:
            return 1
        else: return 0

    def crossover(self, partner:"Network") -> "Network":
        childWeights = [w.copy() for w in self.weights]
        childBiases  = [b.copy() for b in self.biases]

        #uniform crossover
        for i in range(len(childWeights)):
            weightShape = childWeights[i].shape
            for y in range(weightShape[0]):
                for x in range(weightShape[1]):
                    if rd.random() >= 0.5:
                        childWeights[i][y][x] = partner.weights[i][y][x]
            biasShape = childBiases[i].shape
            for y in range(biasShape[0]):
                    if rd.random() >= 0.5:
                        childBiases[i][y] = partner.biases[i][y]
        return Network(neuronPerLayers=INNER_LAYER_STRUCTURE, weights=childWeights, biases=childBiases)               
    
    def mutate(self, chance:float=0.05, strenght: float = 0.1) -> None:
        for i in range(len(self.weights)):
            weightShape = self.weights[i].shape
            for y in range(weightShape[0]):
                for x in range(weightShape[1]):
                    if rd.random() <= chance:
                        self.weights[i][y][x] += np.random.randn() * strenght 

            biasShape = self.biases[i].shape
            for y in range(biasShape[0]):
                  if rd.random() <= chance:
                        self.biases[i][y] += np.random.randn() * strenght

def test_network(truthtable:dict, network:"Network") -> float:
    error = 0
    for input, truth in truthtable.items():
        input = np.array(input, dtype=float)
        if network.getOutput(input) != truth:
            error += 1
    return error  

def test_various_tests(truthtables:list[dict], network:"Network") -> float:
    error = 0
    for ttable in truthtables:
        error += test_network(ttable, network)
    return error

if __name__ == "__main__":
    popSize = 50
    genMax = 200
    elite = 5
    tests = [XOR]

    population = []
    for i in range(popSize):
        n = Network(neuronPerLayers=INNER_LAYER_STRUCTURE)
        n.fit = test_various_tests(truthtables=tests, network=n)
        population.append(n)

    population.sort(key=lambda n: n.fit)    
    probabilities = list(range(len(population), 0, -1))
    probabilities = [p/sum(probabilities) for p in probabilities]

    for gen in range(genMax):
        newPop = []
        newPop.extend(population[:elite])

        while len(newPop) < len(population):
            p1:"Network" = rd.choices(population, weights=probabilities, k=1)[0]
            p2:"Network" = rd.choices(population, weights=probabilities, k=1)[0]
            while p2==p1:
                p2 = rd.choices(population, weights=probabilities, k=1)[0]
            
            child = p1.crossover(p2)
            child.mutate()
            child.fit = test_various_tests(tests, child)

            if child.fit == 0:
                print(f"Found answer in generation {gen}.")
                print(f"Weights: \n {child.weights} \n")
                print(f"Biases: \n {child.biases}")
                sys.exit()
                
            newPop.append(child)

        population = newPop
        population.sort(key=lambda n: n.fit)    

    print(f"Didn't find an answer. Best could be found is with {population[0].fit} error. ")
    print(f"Weights: \n {population[0].weights} \n")
    print(f"Biases: \n {population[0].biases}")
    print(f"Outputs: \n")
    for i,test in enumerate(tests):
        print(f"---Test{i}---")
        for input in test.keys():
            print(f"--- {input}: {population[0].getOutput(input)}")