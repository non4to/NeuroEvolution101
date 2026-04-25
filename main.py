import numpy as np, random as rd, uuid, sys
import pygame   

INNER_LAYER_STRUCTURE = [15,15,15,15]
LOGIC_START_END_STRUCTURE = [2,1]
COLORS_START_END_STRUCTURE = [3,4]

START_END_STRUCTURE = COLORS_START_END_STRUCTURE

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

PICO_COLORS = {
    0:  (0, 0, 0),        # Black
    1:  (29, 43, 83),     # Dark Blue
    2:  (126, 37, 83),    # Dark Purple
    3:  (0, 135, 81),     # Dark Green
    4:  (171, 82, 54),    # Brown
    5:  (95, 87, 79),     # Dark Grey
    6:  (194, 195, 199),  # Light Grey
    7:  (255, 241, 232),  # White
    8:  (255, 0, 77),      # Red
    9:  (255, 163, 0),    # Orange
    10: (255, 236, 39),   # Yellow
    11: (0, 228, 54),     # Green
    12: (41, 173, 255),   # Blue
    13: (131, 118, 156),  # Indigo
    14: (255, 119, 168),  # Pink
    15: (255, 204, 170)   # Peach
}

class Network():
    def __init__(self, neuronPerLayers:list[int], weights:np.ndarray=None, biases:np.ndarray=None):
        self.id = str(uuid.uuid4())[:8]
        self.neuronPerLayers = neuronPerLayers.copy()
        self.neuronPerLayers.insert(0,START_END_STRUCTURE[0])
        self.neuronPerLayers.append(START_END_STRUCTURE[1])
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
            weights.append(np.random.uniform(-5, 5, size=(self.neuronPerLayers[i], self.neuronPerLayers[i+1])))
            biases.append(np.random.uniform(-5, 5, size=(self.neuronPerLayers[i+1])))

        self.weights = weights
        self.biases = biases

    def getOutput(self, input:np.array) -> int: 
        a0 = input
        for i in range(len(self.weights)):
            a1 = np.dot(a0, self.weights[i]) + self.biases[i]
            #reLU
            # a0 = np.maximum(0,a1)
            #tangh
            a0 = np.tanh(a1)

        if a0.size == 1:
            if a0 > 0:
                return 1
            else: return 0
        else:
            return np.where(a0 > 0, 1, 0)
            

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



def runGA():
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
    print(f"NeuronsPerLayers: {population[0].neuronPerLayers}")
    print(f"Outputs: \n")
    for i,test in enumerate(tests):
        print(f"---Test{i}---")
        for input in test.keys():
            print(f"--- {input}: {population[0].getOutput(input)}")



if __name__ == "__main__":
    coords = []
    screenSize = (500,500)
    pixelSize = 5
    for y in range(0,screenSize[1],pixelSize):
        for x in range(0,screenSize[0],pixelSize):
            x1 = (x/screenSize[0]) 
            y1 = (y/screenSize[1])
            r1 = np.sqrt(x1**2 + y1**2)
            coords.append(np.array([x1,y1,r1], dtype=float))

    n = Network(neuronPerLayers=INNER_LAYER_STRUCTURE)


    pygame.init()
    screen = pygame.display.set_mode((screenSize[0], screenSize[1]))
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    n = Network(neuronPerLayers=INNER_LAYER_STRUCTURE)

        screen.fill((0, 0, 0))
        ############################################################################
        for coord in coords:
            binColor = n.getOutput(coord)
            binSTR = "".join(binColor.astype(str))
            decValue = int(binSTR,2)
            pygame.draw.rect(screen, PICO_COLORS[decValue], (coord[0]*screenSize[0], coord[1]*screenSize[1], pixelSize, pixelSize))
            # screen.set_at(coord, PICO_COLORS[decValue])
        ############################################################################
        pygame.display.flip()

    pygame.quit()