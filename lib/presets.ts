import { Node, Edge } from 'reactflow';
import { ActivationFunction } from './store/useNeuralNetworkStore';
import { LossFunction } from './tensorflow/trainer';

export interface Preset {
  id: string;
  name: string;
  description: string;
  category: 'regression' | 'classification' | 'other';
  dataset: string; // CSV format
  nodes: Node[];
  edges: Edge[];
  neuronActivations?: Record<string, ActivationFunction>; // neuronId -> activation function
  trainingConfig?: {
    epochs: number;
    learningRate: number;
    batchSize: number;
    lossFunction: LossFunction;
    optimizer: 'sgd' | 'adam';
  };
}

export const presets: Preset[] = [
  {
    id: 'linear-regression',
    name: 'Linear Regression: y = 2x + 1',
    description: 'Learn a simple linear function. Single input neuron, single output neuron.',
    category: 'regression',
    neuronActivations: {
      'output-c3d4': 'linear', // Regression output must be unbounded; the default ReLU dies at 0 and can't output negatives
    },
    trainingConfig: {
      epochs: 150,
      learningRate: 0.002,
      batchSize: 4,
      lossFunction: 'meanSquaredError',
      optimizer: 'sgd',
    },
    dataset: `1,3
2,5
3,7
4,9
5,11
6,13
7,15
8,17
9,19
10,21
11,23
12,25
13,27
14,29
15,31
16,33
17,35
18,37
19,39
20,41
21,43
22,45
23,47
24,49
25,51
26,53
27,55
28,57
29,59
30,61`,
    nodes: [
      {
        id: 'input-a1b2',
        type: 'neuron',
        position: { x: 100, y: 200 },
        data: {
          type: 'input',
          label: 'Input Neuron',
        },
      },
      {
        id: 'output-c3d4',
        type: 'neuron',
        position: { x: 400, y: 200 },
        data: {
          type: 'output',
          label: 'Output Neuron',
        },
      },
    ],
    edges: [
      {
        id: 'e1',
        source: 'input-a1b2',
        target: 'output-c3d4',
      },
    ],
  },
  {
    id: 'binary-classification',
    name: 'Binary Classification',
    description: 'Classify points as above or below a line. Two inputs, one output with sigmoid activation.',
    category: 'classification',
    neuronActivations: {
      'hidden-i9j0': 'tanh',
      // Hidden ReLUs die on all-positive inputs; tanh keeps gradients flowing
      'output-k1l2': 'sigmoid', // Output neuron should use sigmoid for classification
    },
    trainingConfig: {
      epochs: 100,
      learningRate: 0.1,
      batchSize: 4,
      lossFunction: 'binaryCrossentropy',
      optimizer: 'sgd',
    },
    dataset: `0,0,0
0,1,0
1,0,0
1,1,1
2,0,0
2,1,1
2,2,1
0,2,0
1,2,1
3,1,1
3,2,1
3,3,1
0,3,0
1,3,1
4,0,0
4,1,1
4,2,1
4,3,1
4,4,1
0,4,0
1,4,1
2,4,1
3,4,1
5,0,0
5,1,1
5,2,1
5,3,1
5,4,1
5,5,1
0,5,0
1,5,1
2,5,1
3,5,1
4,5,1`,
    nodes: [
      {
        id: 'input-e5f6',
        type: 'neuron',
        position: { x: 100, y: 150 },
        data: {
          type: 'input',
          label: 'Input X',
        },
      },
      {
        id: 'input-g7h8',
        type: 'neuron',
        position: { x: 100, y: 250 },
        data: {
          type: 'input',
          label: 'Input Y',
        },
      },
      {
        id: 'hidden-i9j0',
        type: 'neuron',
        position: { x: 300, y: 200 },
        data: {
          type: 'hidden',
          label: 'Hidden Neuron',
        },
      },
      {
        id: 'output-k1l2',
        type: 'neuron',
        position: { x: 500, y: 200 },
        data: {
          type: 'output',
          label: 'Output',
        },
      },
    ],
    edges: [
      {
        id: 'e2',
        source: 'input-e5f6',
        target: 'hidden-i9j0',
      },
      {
        id: 'e3',
        source: 'input-g7h8',
        target: 'hidden-i9j0',
      },
      {
        id: 'e4',
        source: 'hidden-i9j0',
        target: 'output-k1l2',
      },
    ],
  },
  //   {
  //     id: 'xor-problem',
  //     name: 'XOR Problem',
  //     description: 'Classic XOR problem requiring a hidden layer. Two inputs, one hidden neuron, one output.',
  //     category: 'classification',
  //     neuronActivations: {
  //       'output-s9t0': 'sigmoid', // Output neuron should use sigmoid for classification
  //     },
  //     trainingConfig: {
  //       epochs: 200,
  //       learningRate: 0.5,
  //       batchSize: 2,
  //       lossFunction: 'binaryCrossentropy',
  //       optimizer: 'sgd',
  //     },
  //     dataset: `0,0,0
  // 0,1,1
  // 1,0,1
  // 1,1,0
  // 0.5,0.5,0
  // 0.2,0.8,1
  // 0.8,0.2,1
  // 0.3,0.3,0
  // 0.7,0.7,0
  // 0.1,0.9,1
  // 0.9,0.1,1
  // 0.4,0.6,1
  // 0.6,0.4,1
  // 0.25,0.75,1
  // 0.75,0.25,1
  // 0.15,0.85,1
  // 0.85,0.15,1
  // 0.35,0.65,1
  // 0.65,0.35,1
  // 0.05,0.95,1
  // 0.95,0.05,1
  // 0.45,0.55,1
  // 0.55,0.45,1
  // 0.12,0.88,1
  // 0.88,0.12,1
  // 0.22,0.78,1
  // 0.78,0.22,1
  // 0.32,0.68,1
  // 0.68,0.32,1
  // 0.42,0.58,1
  // 0.58,0.42,1`,
  //     nodes: [
  //       {
  //         id: 'input-m3n4',
  //         type: 'neuron',
  //         position: { x: 100, y: 150 },
  //         data: {
  //           type: 'input',
  //           label: 'Input A',
  //         },
  //       },
  //       {
  //         id: 'input-o5p6',
  //         type: 'neuron',
  //         position: { x: 100, y: 250 },
  //         data: {
  //           type: 'input',
  //           label: 'Input B',
  //         },
  //       },
  //       {
  //         id: 'hidden-q7r8',
  //         type: 'neuron',
  //         position: { x: 300, y: 200 },
  //         data: {
  //           type: 'hidden',
  //           label: 'Hidden',
  //         },
  //       },
  //       {
  //         id: 'output-s9t0',
  //         type: 'neuron',
  //         position: { x: 500, y: 200 },
  //         data: {
  //           type: 'output',
  //           label: 'Output',
  //         },
  //       },
  //     ],
  //     edges: [
  //       {
  //         id: 'e5',
  //         source: 'input-m3n4',
  //         target: 'hidden-q7r8',
  //       },
  //       {
  //         id: 'e6',
  //         source: 'input-o5p6',
  //         target: 'hidden-q7r8',
  //       },
  //       {
  //         id: 'e7',
  //         source: 'hidden-q7r8',
  //         target: 'output-s9t0',
  //       },
  //     ],
  //   },
  {
    id: 'circle-classification',
    name: 'Circle Classification',
    description: 'Classify points as inside or outside a circle. Demonstrates non-linear decision boundaries.',
    category: 'classification',
    neuronActivations: {
      'hidden-c7c8': 'tanh',
      'hidden-c9c0': 'tanh',
      'hidden-d1d2': 'tanh',
      'hidden-d3d4': 'tanh',
      // Hidden ReLUs die on all-positive inputs; tanh keeps gradients flowing
      'output-c1c2': 'sigmoid',
    },
    trainingConfig: {
      epochs: 200,
      learningRate: 0.02,
      batchSize: 8,
      lossFunction: 'binaryCrossentropy',
      optimizer: 'adam',
    },
    dataset: `-2,-2,0
-2,-1,0
-2,0,0
-2,1,0
-2,2,0
-1,-2,0
-1,-1,1
-1,0,1
-1,1,1
-1,2,0
0,-2,0
0,-1,1
0,0,1
0,1,1
0,2,0
1,-2,0
1,-1,1
1,0,1
1,1,1
1,2,0
2,-2,0
2,-1,0
2,0,0
2,1,0
2,2,0
-1.5,-1.5,0
-1.5,-0.5,1
-1.5,0.5,1
-1.5,1.5,0
-0.5,-1.5,1
-0.5,-0.5,1
-0.5,0.5,1
-0.5,1.5,1
0.5,-1.5,1
0.5,-0.5,1
0.5,0.5,1
0.5,1.5,1
1.5,-1.5,0
1.5,-0.5,1
1.5,0.5,1
1.5,1.5,0
-0.7,-0.7,1
-0.7,0.7,1
0.7,-0.7,1
0.7,0.7,1
-1.2,-0.3,1
-1.2,0.3,1
1.2,-0.3,1
1.2,0.3,1
-0.3,-1.2,1
0.3,-1.2,1
-0.3,1.2,1
0.3,1.2,1`,
    nodes: [
      {
        id: 'input-c3c4',
        type: 'neuron',
        position: { x: 100, y: 150 },
        data: {
          type: 'input',
          label: 'X',
        },
      },
      {
        id: 'input-c5c6',
        type: 'neuron',
        position: { x: 100, y: 250 },
        data: {
          type: 'input',
          label: 'Y',
        },
      },
      {
        id: 'hidden-c7c8',
        type: 'neuron',
        position: { x: 300, y: 150 },
        data: {
          type: 'hidden',
          label: 'Hidden 1',
        },
      },
      {
        id: 'hidden-c9c0',
        type: 'neuron',
        position: { x: 300, y: 250 },
        data: {
          type: 'hidden',
          label: 'Hidden 2',
        },
      },
      {
        id: 'hidden-d1d2',
        type: 'neuron',
        position: { x: 300, y: 50 },
        data: {
          type: 'hidden',
          label: 'Hidden 3',
        },
      },
      {
        id: 'hidden-d3d4',
        type: 'neuron',
        position: { x: 300, y: 350 },
        data: {
          type: 'hidden',
          label: 'Hidden 4',
        },
      },
      {
        id: 'output-c1c2',
        type: 'neuron',
        position: { x: 500, y: 200 },
        data: {
          type: 'output',
          label: 'Inside Circle',
        },
      },
    ],
    edges: [
      {
        id: 'e8',
        source: 'input-c3c4',
        target: 'hidden-c7c8',
      },
      {
        id: 'e9',
        source: 'input-c5c6',
        target: 'hidden-c7c8',
      },
      {
        id: 'e10',
        source: 'input-c3c4',
        target: 'hidden-c9c0',
      },
      {
        id: 'e11',
        source: 'input-c5c6',
        target: 'hidden-c9c0',
      },
      {
        id: 'e12',
        source: 'hidden-c7c8',
        target: 'output-c1c2',
      },
      {
        id: 'e13',
        source: 'hidden-c9c0',
        target: 'output-c1c2',
      },
      {
        id: 'e13a',
        source: 'input-c3c4',
        target: 'hidden-d1d2',
      },
      {
        id: 'e13b',
        source: 'input-c5c6',
        target: 'hidden-d1d2',
      },
      {
        id: 'e13c',
        source: 'input-c3c4',
        target: 'hidden-d3d4',
      },
      {
        id: 'e13d',
        source: 'input-c5c6',
        target: 'hidden-d3d4',
      },
      {
        id: 'e13e',
        source: 'hidden-d1d2',
        target: 'output-c1c2',
      },
      {
        id: 'e13f',
        source: 'hidden-d3d4',
        target: 'output-c1c2',
      },
    ],
  },
  {
    id: 'polynomial-regression',
    name: 'Polynomial Regression: y = x²',
    description: 'Learn a quadratic function. Demonstrates how networks approximate non-linear functions.',
    category: 'regression',
    neuronActivations: {
      'hidden-p3p4': 'leakyRelu',
      'hidden-p5p6': 'leakyRelu',
      'hidden-p9q0': 'leakyRelu',
      'hidden-q1q2': 'leakyRelu',
      // Piecewise-linear like ReLU but never dies
      'output-p7p8': 'linear', // Regression output must be unbounded; the default ReLU dies at 0 and can't output negatives
    },
    trainingConfig: {
      epochs: 300,
      learningRate: 0.02,
      batchSize: 8,
      lossFunction: 'meanSquaredError',
      optimizer: 'adam',
    },
    dataset: `-5,25
-4,16
-3,9
-2,4
-1,1
0,0
1,1
2,4
3,9
4,16
5,25
-4.5,20.25
-3.5,12.25
-2.5,6.25
-1.5,2.25
-0.5,0.25
0.5,0.25
1.5,2.25
2.5,6.25
3.5,12.25
4.5,20.25
-4.2,17.64
-3.8,14.44
-2.8,7.84
-1.8,3.24
-0.8,0.64
0.8,0.64
1.8,3.24
2.8,7.84
3.8,14.44
4.2,17.64
-3.2,10.24
-2.2,4.84
-1.2,1.44
-0.2,0.04
0.2,0.04
1.2,1.44
2.2,4.84
3.2,10.24`,
    nodes: [
      {
        id: 'input-p1p2',
        type: 'neuron',
        position: { x: 100, y: 200 },
        data: {
          type: 'input',
          label: 'X',
        },
      },
      {
        id: 'hidden-p3p4',
        type: 'neuron',
        position: { x: 300, y: 150 },
        data: {
          type: 'hidden',
          label: 'Hidden 1',
        },
      },
      {
        id: 'hidden-p5p6',
        type: 'neuron',
        position: { x: 300, y: 250 },
        data: {
          type: 'hidden',
          label: 'Hidden 2',
        },
      },
      {
        id: 'hidden-p9q0',
        type: 'neuron',
        position: { x: 300, y: 50 },
        data: {
          type: 'hidden',
          label: 'Hidden 3',
        },
      },
      {
        id: 'hidden-q1q2',
        type: 'neuron',
        position: { x: 300, y: 350 },
        data: {
          type: 'hidden',
          label: 'Hidden 4',
        },
      },
      {
        id: 'output-p7p8',
        type: 'neuron',
        position: { x: 500, y: 200 },
        data: {
          type: 'output',
          label: 'X²',
        },
      },
    ],
    edges: [
      {
        id: 'e14',
        source: 'input-p1p2',
        target: 'hidden-p3p4',
      },
      {
        id: 'e15',
        source: 'input-p1p2',
        target: 'hidden-p5p6',
      },
      {
        id: 'e16',
        source: 'hidden-p3p4',
        target: 'output-p7p8',
      },
      {
        id: 'e17',
        source: 'hidden-p5p6',
        target: 'output-p7p8',
      },
      {
        id: 'e14a',
        source: 'input-p1p2',
        target: 'hidden-p9q0',
      },
      {
        id: 'e14b',
        source: 'input-p1p2',
        target: 'hidden-q1q2',
      },
      {
        id: 'e17a',
        source: 'hidden-p9q0',
        target: 'output-p7p8',
      },
      {
        id: 'e17b',
        source: 'hidden-q1q2',
        target: 'output-p7p8',
      },
    ],
  },
  {
    id: 'sin-function',
    name: 'Sine Function Approximation',
    description: 'Learn to approximate sin(x). Demonstrates periodic function learning.',
    category: 'regression',
    neuronActivations: {
      'hidden-s3s4': 'tanh',
      'hidden-s5s6': 'tanh',
      'hidden-s7s8': 'tanh',
      'output-s9s0': 'linear', // Regression output must be unbounded; the default ReLU dies at 0 and can't output negatives
    },
    trainingConfig: {
      epochs: 400,
      learningRate: 0.02,
      batchSize: 8,
      lossFunction: 'meanSquaredError',
      optimizer: 'adam',
    },
    dataset: `0,0
0.5,0.4794
1,0.8415
1.5,0.9975
2,0.9093
2.5,0.5985
3,0.1411
3.5,-0.3508
4,-0.7568
4.5,-0.9775
5,-0.9589
5.5,-0.7055
6,-0.2794
6.5,0.2151
-0.5,-0.4794
-1,-0.8415
-1.5,-0.9975
-2,-0.9093
-2.5,-0.5985
-3,-0.1411
-3.5,0.3508
-4,0.7568
-4.5,0.9775
-5,0.9589
-5.5,0.7055
-6,0.2794
-6.5,-0.2151
0.25,0.2474
0.75,0.6816
1.25,0.9490
1.75,0.9840
2.25,0.7781
2.75,0.3817
3.25,-0.1082
3.75,-0.5716
4.25,-0.8910
4.75,-0.9999
5.25,-0.8835
5.75,-0.5628
6.25,-0.0332
6.75,0.4318`,
    nodes: [
      {
        id: 'input-s1s2',
        type: 'neuron',
        position: { x: 100, y: 200 },
        data: {
          type: 'input',
          label: 'X (radians)',
        },
      },
      {
        id: 'hidden-s3s4',
        type: 'neuron',
        position: { x: 300, y: 100 },
        data: {
          type: 'hidden',
          label: 'Hidden 1',
        },
      },
      {
        id: 'hidden-s5s6',
        type: 'neuron',
        position: { x: 300, y: 200 },
        data: {
          type: 'hidden',
          label: 'Hidden 2',
        },
      },
      {
        id: 'hidden-s7s8',
        type: 'neuron',
        position: { x: 300, y: 300 },
        data: {
          type: 'hidden',
          label: 'Hidden 3',
        },
      },
      {
        id: 'output-s9s0',
        type: 'neuron',
        position: { x: 500, y: 200 },
        data: {
          type: 'output',
          label: 'sin(X)',
        },
      },
    ],
    edges: [
      {
        id: 'e18',
        source: 'input-s1s2',
        target: 'hidden-s3s4',
      },
      {
        id: 'e19',
        source: 'input-s1s2',
        target: 'hidden-s5s6',
      },
      {
        id: 'e20',
        source: 'input-s1s2',
        target: 'hidden-s7s8',
      },
      {
        id: 'e21',
        source: 'hidden-s3s4',
        target: 'output-s9s0',
      },
      {
        id: 'e22',
        source: 'hidden-s5s6',
        target: 'output-s9s0',
      },
      {
        id: 'e23',
        source: 'hidden-s7s8',
        target: 'output-s9s0',
      },
    ],
  },
  {
    id: 'overfitting-demo',
    name: 'Overfitting Demonstration',
    description: 'Small dataset with complex network. Watch training loss decrease while validation loss increases.',
    category: 'other',
    neuronActivations: {
      'output-o1o2': 'sigmoid',
    },
    trainingConfig: {
      epochs: 300,
      learningRate: 0.1,
      batchSize: 2,
      lossFunction: 'binaryCrossentropy',
      optimizer: 'sgd',
    },
    dataset: `0,0,0
0,1,1
1,0,1
1,1,0
0.5,0.5,0
0.2,0.8,1
0.8,0.2,1`,
    nodes: [
      {
        id: 'input-o3o4',
        type: 'neuron',
        position: { x: 100, y: 100 },
        data: {
          type: 'input',
          label: 'Input A',
        },
      },
      {
        id: 'input-o5o6',
        type: 'neuron',
        position: { x: 100, y: 300 },
        data: {
          type: 'input',
          label: 'Input B',
        },
      },
      {
        id: 'hidden-o7o8',
        type: 'neuron',
        position: { x: 250, y: 50 },
        data: {
          type: 'hidden',
          label: 'Hidden 1',
        },
      },
      {
        id: 'hidden-o9o0',
        type: 'neuron',
        position: { x: 250, y: 150 },
        data: {
          type: 'hidden',
          label: 'Hidden 2',
        },
      },
      {
        id: 'hidden-o1o3',
        type: 'neuron',
        position: { x: 250, y: 250 },
        data: {
          type: 'hidden',
          label: 'Hidden 3',
        },
      },
      {
        id: 'hidden-o5o7',
        type: 'neuron',
        position: { x: 250, y: 350 },
        data: {
          type: 'hidden',
          label: 'Hidden 4',
        },
      },
      {
        id: 'hidden-o9o1',
        type: 'neuron',
        position: { x: 400, y: 100 },
        data: {
          type: 'hidden',
          label: 'Hidden 5',
        },
      },
      {
        id: 'hidden-o3o5',
        type: 'neuron',
        position: { x: 400, y: 200 },
        data: {
          type: 'hidden',
          label: 'Hidden 6',
        },
      },
      {
        id: 'hidden-o7o9',
        type: 'neuron',
        position: { x: 400, y: 300 },
        data: {
          type: 'hidden',
          label: 'Hidden 7',
        },
      },
      {
        id: 'output-o1o2',
        type: 'neuron',
        position: { x: 550, y: 200 },
        data: {
          type: 'output',
          label: 'Output',
        },
      },
    ],
    edges: [
      {
        id: 'e24',
        source: 'input-o3o4',
        target: 'hidden-o7o8',
      },
      {
        id: 'e25',
        source: 'input-o3o4',
        target: 'hidden-o9o0',
      },
      {
        id: 'e26',
        source: 'input-o3o4',
        target: 'hidden-o1o3',
      },
      {
        id: 'e27',
        source: 'input-o3o4',
        target: 'hidden-o5o7',
      },
      {
        id: 'e28',
        source: 'input-o5o6',
        target: 'hidden-o7o8',
      },
      {
        id: 'e29',
        source: 'input-o5o6',
        target: 'hidden-o9o0',
      },
      {
        id: 'e30',
        source: 'input-o5o6',
        target: 'hidden-o1o3',
      },
      {
        id: 'e31',
        source: 'input-o5o6',
        target: 'hidden-o5o7',
      },
      {
        id: 'e32',
        source: 'hidden-o7o8',
        target: 'hidden-o9o1',
      },
      {
        id: 'e33',
        source: 'hidden-o7o8',
        target: 'hidden-o3o5',
      },
      {
        id: 'e34',
        source: 'hidden-o9o0',
        target: 'hidden-o3o5',
      },
      {
        id: 'e35',
        source: 'hidden-o9o0',
        target: 'hidden-o7o9',
      },
      {
        id: 'e36',
        source: 'hidden-o1o3',
        target: 'hidden-o7o9',
      },
      {
        id: 'e37',
        source: 'hidden-o5o7',
        target: 'hidden-o9o1',
      },
      {
        id: 'e38',
        source: 'hidden-o9o1',
        target: 'output-o1o2',
      },
      {
        id: 'e39',
        source: 'hidden-o3o5',
        target: 'output-o1o2',
      },
      {
        id: 'e40',
        source: 'hidden-o7o9',
        target: 'output-o1o2',
      },
    ],
  },
  {
    id: 'complex-network',
    name: 'Complex Network (1024 Parameters)',
    description: 'Deep network with multiple hidden layers. Demonstrates learning complex patterns in high-dimensional data.',
    category: 'classification',
    neuronActivations: {
      'output-z1z2': 'sigmoid',
      'output-z3z4': 'sigmoid',
      'output-z5z6': 'sigmoid',
      'output-z7z8': 'sigmoid',
    },
    trainingConfig: {
      epochs: 200,
      learningRate: 0.01,
      batchSize: 16,
      lossFunction: 'binaryCrossentropy',
      optimizer: 'adam',
    },
    dataset: `0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,1,0,0,0
0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1,0,0,0
0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1,0,0,0
0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1,0,0,0
0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1,0,0,0
0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1,0,0,0
0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1,0,0,0
0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1,0,0,0
0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6,1,0,0,0
1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1,0,0,0
-0.1,-0.2,-0.3,-0.4,-0.5,-0.6,-0.7,-0.8,0,1,0,0
-0.2,-0.3,-0.4,-0.5,-0.6,-0.7,-0.8,-0.9,0,1,0,0
-0.3,-0.4,-0.5,-0.6,-0.7,-0.8,-0.9,-1.0,0,1,0,0
-0.4,-0.5,-0.6,-0.7,-0.8,-0.9,-1.0,-1.1,0,1,0,0
-0.5,-0.6,-0.7,-0.8,-0.9,-1.0,-1.1,-1.2,0,1,0,0
-0.6,-0.7,-0.8,-0.9,-1.0,-1.1,-1.2,-1.3,0,1,0,0
-0.7,-0.8,-0.9,-1.0,-1.1,-1.2,-1.3,-1.4,0,1,0,0
-0.8,-0.9,-1.0,-1.1,-1.2,-1.3,-1.4,-1.5,0,1,0,0
-0.9,-1.0,-1.1,-1.2,-1.3,-1.4,-1.5,-1.6,0,1,0,0
-1.0,-1.1,-1.2,-1.3,-1.4,-1.5,-1.6,-1.7,0,1,0,0
0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0,0,1,0
0.6,0.6,0.6,0.6,0.6,0.6,0.6,0.6,0,0,1,0
0.7,0.7,0.7,0.7,0.7,0.7,0.7,0.7,0,0,1,0
0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8,0,0,1,0
0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0,0,1,0
1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,0,0,1,0
1.1,1.1,1.1,1.1,1.1,1.1,1.1,1.1,0,0,1,0
1.2,1.2,1.2,1.2,1.2,1.2,1.2,1.2,0,0,1,0
1.3,1.3,1.3,1.3,1.3,1.3,1.3,1.3,0,0,1,0
1.4,1.4,1.4,1.4,1.4,1.4,1.4,1.4,0,0,1,0
-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,-0.5,0,0,0,1
-0.6,-0.6,-0.6,-0.6,-0.6,-0.6,-0.6,-0.6,0,0,0,1
-0.7,-0.7,-0.7,-0.7,-0.7,-0.7,-0.7,-0.7,0,0,0,1
-0.8,-0.8,-0.8,-0.8,-0.8,-0.8,-0.8,-0.8,0,0,0,1
-0.9,-0.9,-0.9,-0.9,-0.9,-0.9,-0.9,-0.9,0,0,0,1
-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,0,0,0,1
-1.1,-1.1,-1.1,-1.1,-1.1,-1.1,-1.1,-1.1,0,0,0,1
-1.2,-1.2,-1.2,-1.2,-1.2,-1.2,-1.2,-1.2,0,0,0,1
-1.3,-1.3,-1.3,-1.3,-1.3,-1.3,-1.3,-1.3,0,0,0,1
-1.4,-1.4,-1.4,-1.4,-1.4,-1.4,-1.4,-1.4,0,0,0,1
0.2,0.1,0.3,0.2,0.4,0.3,0.5,0.4,1,0,0,0
0.3,0.2,0.4,0.3,0.5,0.4,0.6,0.5,1,0,0,0
0.4,0.3,0.5,0.4,0.6,0.5,0.7,0.6,1,0,0,0
-0.2,-0.1,-0.3,-0.2,-0.4,-0.3,-0.5,-0.4,0,1,0,0
-0.3,-0.2,-0.4,-0.3,-0.5,-0.4,-0.6,-0.5,0,1,0,0
-0.4,-0.3,-0.5,-0.4,-0.6,-0.5,-0.7,-0.6,0,1,0,0
0.6,0.6,0.5,0.5,0.6,0.6,0.5,0.5,0,0,1,0
0.7,0.7,0.6,0.6,0.7,0.7,0.6,0.6,0,0,1,0
0.8,0.8,0.7,0.7,0.8,0.8,0.7,0.7,0,0,1,0
-0.6,-0.6,-0.5,-0.5,-0.6,-0.6,-0.5,-0.5,0,0,0,1
-0.7,-0.7,-0.6,-0.6,-0.7,-0.7,-0.6,-0.6,0,0,0,1
-0.8,-0.8,-0.7,-0.7,-0.8,-0.8,-0.7,-0.7,0,0,0,1`,
    nodes: [
      // Input layer (8 neurons)
      { id: 'input-x1x2', type: 'neuron', position: { x: 50, y: 50 }, data: { type: 'input', label: 'Input 1' } },
      { id: 'input-x3x4', type: 'neuron', position: { x: 50, y: 120 }, data: { type: 'input', label: 'Input 2' } },
      { id: 'input-x5x6', type: 'neuron', position: { x: 50, y: 190 }, data: { type: 'input', label: 'Input 3' } },
      { id: 'input-x7x8', type: 'neuron', position: { x: 50, y: 260 }, data: { type: 'input', label: 'Input 4' } },
      { id: 'input-x9x0', type: 'neuron', position: { x: 50, y: 330 }, data: { type: 'input', label: 'Input 5' } },
      { id: 'input-y1y2', type: 'neuron', position: { x: 50, y: 400 }, data: { type: 'input', label: 'Input 6' } },
      { id: 'input-y3y4', type: 'neuron', position: { x: 50, y: 470 }, data: { type: 'input', label: 'Input 7' } },
      { id: 'input-y5y6', type: 'neuron', position: { x: 50, y: 540 }, data: { type: 'input', label: 'Input 8' } },
      // Hidden layer 1 (16 neurons)
      { id: 'hidden-h1h2', type: 'neuron', position: { x: 200, y: 30 }, data: { type: 'hidden', label: 'H1-1' } },
      { id: 'hidden-h3h4', type: 'neuron', position: { x: 200, y: 80 }, data: { type: 'hidden', label: 'H1-2' } },
      { id: 'hidden-h5h6', type: 'neuron', position: { x: 200, y: 130 }, data: { type: 'hidden', label: 'H1-3' } },
      { id: 'hidden-h7h8', type: 'neuron', position: { x: 200, y: 180 }, data: { type: 'hidden', label: 'H1-4' } },
      { id: 'hidden-h9h0', type: 'neuron', position: { x: 200, y: 230 }, data: { type: 'hidden', label: 'H1-5' } },
      { id: 'hidden-i1i2', type: 'neuron', position: { x: 200, y: 280 }, data: { type: 'hidden', label: 'H1-6' } },
      { id: 'hidden-i3i4', type: 'neuron', position: { x: 200, y: 330 }, data: { type: 'hidden', label: 'H1-7' } },
      { id: 'hidden-i5i6', type: 'neuron', position: { x: 200, y: 380 }, data: { type: 'hidden', label: 'H1-8' } },
      { id: 'hidden-i7i8', type: 'neuron', position: { x: 200, y: 430 }, data: { type: 'hidden', label: 'H1-9' } },
      { id: 'hidden-i9i0', type: 'neuron', position: { x: 200, y: 480 }, data: { type: 'hidden', label: 'H1-10' } },
      { id: 'hidden-j1j2', type: 'neuron', position: { x: 200, y: 530 }, data: { type: 'hidden', label: 'H1-11' } },
      { id: 'hidden-j3j4', type: 'neuron', position: { x: 200, y: 580 }, data: { type: 'hidden', label: 'H1-12' } },
      { id: 'hidden-j5j6', type: 'neuron', position: { x: 200, y: 630 }, data: { type: 'hidden', label: 'H1-13' } },
      { id: 'hidden-j7j8', type: 'neuron', position: { x: 200, y: 680 }, data: { type: 'hidden', label: 'H1-14' } },
      { id: 'hidden-j9j0', type: 'neuron', position: { x: 200, y: 730 }, data: { type: 'hidden', label: 'H1-15' } },
      { id: 'hidden-k1k2', type: 'neuron', position: { x: 200, y: 780 }, data: { type: 'hidden', label: 'H1-16' } },
      // Hidden layer 2 (16 neurons)
      { id: 'hidden-l1l2', type: 'neuron', position: { x: 350, y: 50 }, data: { type: 'hidden', label: 'H2-1' } },
      { id: 'hidden-l3l4', type: 'neuron', position: { x: 350, y: 120 }, data: { type: 'hidden', label: 'H2-2' } },
      { id: 'hidden-l5l6', type: 'neuron', position: { x: 350, y: 190 }, data: { type: 'hidden', label: 'H2-3' } },
      { id: 'hidden-l7l8', type: 'neuron', position: { x: 350, y: 260 }, data: { type: 'hidden', label: 'H2-4' } },
      { id: 'hidden-l9l0', type: 'neuron', position: { x: 350, y: 330 }, data: { type: 'hidden', label: 'H2-5' } },
      { id: 'hidden-m1m2', type: 'neuron', position: { x: 350, y: 400 }, data: { type: 'hidden', label: 'H2-6' } },
      { id: 'hidden-m3m4', type: 'neuron', position: { x: 350, y: 470 }, data: { type: 'hidden', label: 'H2-7' } },
      { id: 'hidden-m5m6', type: 'neuron', position: { x: 350, y: 540 }, data: { type: 'hidden', label: 'H2-8' } },
      { id: 'hidden-m7m8', type: 'neuron', position: { x: 350, y: 610 }, data: { type: 'hidden', label: 'H2-9' } },
      { id: 'hidden-m9m0', type: 'neuron', position: { x: 350, y: 680 }, data: { type: 'hidden', label: 'H2-10' } },
      { id: 'hidden-n1n2', type: 'neuron', position: { x: 350, y: 750 }, data: { type: 'hidden', label: 'H2-11' } },
      { id: 'hidden-n3n4', type: 'neuron', position: { x: 350, y: 820 }, data: { type: 'hidden', label: 'H2-12' } },
      { id: 'hidden-n5n6', type: 'neuron', position: { x: 350, y: 890 }, data: { type: 'hidden', label: 'H2-13' } },
      { id: 'hidden-n7n8', type: 'neuron', position: { x: 350, y: 960 }, data: { type: 'hidden', label: 'H2-14' } },
      { id: 'hidden-n9n0', type: 'neuron', position: { x: 350, y: 1030 }, data: { type: 'hidden', label: 'H2-15' } },
      { id: 'hidden-o1o2', type: 'neuron', position: { x: 350, y: 1100 }, data: { type: 'hidden', label: 'H2-16' } },
      // Hidden layer 3 (16 neurons)
      { id: 'hidden-p1p2', type: 'neuron', position: { x: 500, y: 50 }, data: { type: 'hidden', label: 'H3-1' } },
      { id: 'hidden-p3p4', type: 'neuron', position: { x: 500, y: 120 }, data: { type: 'hidden', label: 'H3-2' } },
      { id: 'hidden-p5p6', type: 'neuron', position: { x: 500, y: 190 }, data: { type: 'hidden', label: 'H3-3' } },
      { id: 'hidden-p7p8', type: 'neuron', position: { x: 500, y: 260 }, data: { type: 'hidden', label: 'H3-4' } },
      { id: 'hidden-p9p0', type: 'neuron', position: { x: 500, y: 330 }, data: { type: 'hidden', label: 'H3-5' } },
      { id: 'hidden-q1q2', type: 'neuron', position: { x: 500, y: 400 }, data: { type: 'hidden', label: 'H3-6' } },
      { id: 'hidden-q3q4', type: 'neuron', position: { x: 500, y: 470 }, data: { type: 'hidden', label: 'H3-7' } },
      { id: 'hidden-q5q6', type: 'neuron', position: { x: 500, y: 540 }, data: { type: 'hidden', label: 'H3-8' } },
      { id: 'hidden-q7q8', type: 'neuron', position: { x: 500, y: 610 }, data: { type: 'hidden', label: 'H3-9' } },
      { id: 'hidden-q9q0', type: 'neuron', position: { x: 500, y: 680 }, data: { type: 'hidden', label: 'H3-10' } },
      { id: 'hidden-r1r2', type: 'neuron', position: { x: 500, y: 750 }, data: { type: 'hidden', label: 'H3-11' } },
      { id: 'hidden-r3r4', type: 'neuron', position: { x: 500, y: 820 }, data: { type: 'hidden', label: 'H3-12' } },
      { id: 'hidden-r5r6', type: 'neuron', position: { x: 500, y: 890 }, data: { type: 'hidden', label: 'H3-13' } },
      { id: 'hidden-r7r8', type: 'neuron', position: { x: 500, y: 960 }, data: { type: 'hidden', label: 'H3-14' } },
      { id: 'hidden-r9r0', type: 'neuron', position: { x: 500, y: 1030 }, data: { type: 'hidden', label: 'H3-15' } },
      { id: 'hidden-s1s2', type: 'neuron', position: { x: 500, y: 1100 }, data: { type: 'hidden', label: 'H3-16' } },
      // Hidden layer 4 (16 neurons)
      { id: 'hidden-t1t2', type: 'neuron', position: { x: 650, y: 50 }, data: { type: 'hidden', label: 'H4-1' } },
      { id: 'hidden-t3t4', type: 'neuron', position: { x: 650, y: 120 }, data: { type: 'hidden', label: 'H4-2' } },
      { id: 'hidden-t5t6', type: 'neuron', position: { x: 650, y: 190 }, data: { type: 'hidden', label: 'H4-3' } },
      { id: 'hidden-t7t8', type: 'neuron', position: { x: 650, y: 260 }, data: { type: 'hidden', label: 'H4-4' } },
      { id: 'hidden-t9t0', type: 'neuron', position: { x: 650, y: 330 }, data: { type: 'hidden', label: 'H4-5' } },
      { id: 'hidden-u1u2', type: 'neuron', position: { x: 650, y: 400 }, data: { type: 'hidden', label: 'H4-6' } },
      { id: 'hidden-u3u4', type: 'neuron', position: { x: 650, y: 470 }, data: { type: 'hidden', label: 'H4-7' } },
      { id: 'hidden-u5u6', type: 'neuron', position: { x: 650, y: 540 }, data: { type: 'hidden', label: 'H4-8' } },
      { id: 'hidden-u7u8', type: 'neuron', position: { x: 650, y: 610 }, data: { type: 'hidden', label: 'H4-9' } },
      { id: 'hidden-u9u0', type: 'neuron', position: { x: 650, y: 680 }, data: { type: 'hidden', label: 'H4-10' } },
      { id: 'hidden-v1v2', type: 'neuron', position: { x: 650, y: 750 }, data: { type: 'hidden', label: 'H4-11' } },
      { id: 'hidden-v3v4', type: 'neuron', position: { x: 650, y: 820 }, data: { type: 'hidden', label: 'H4-12' } },
      { id: 'hidden-v5v6', type: 'neuron', position: { x: 650, y: 890 }, data: { type: 'hidden', label: 'H4-13' } },
      { id: 'hidden-v7v8', type: 'neuron', position: { x: 650, y: 960 }, data: { type: 'hidden', label: 'H4-14' } },
      { id: 'hidden-v9v0', type: 'neuron', position: { x: 650, y: 1030 }, data: { type: 'hidden', label: 'H4-15' } },
      { id: 'hidden-w1w2', type: 'neuron', position: { x: 650, y: 1100 }, data: { type: 'hidden', label: 'H4-16' } },
      // Output layer (4 neurons)
      { id: 'output-z1z2', type: 'neuron', position: { x: 800, y: 200 }, data: { type: 'output', label: 'Output 1' } },
      { id: 'output-z3z4', type: 'neuron', position: { x: 800, y: 350 }, data: { type: 'output', label: 'Output 2' } },
      { id: 'output-z5z6', type: 'neuron', position: { x: 800, y: 500 }, data: { type: 'output', label: 'Output 3' } },
      { id: 'output-z7z8', type: 'neuron', position: { x: 800, y: 650 }, data: { type: 'output', label: 'Output 4' } },
    ],
    edges: (() => {
      const edges: Edge[] = [];
      const inputIds = ['input-x1x2', 'input-x3x4', 'input-x5x6', 'input-x7x8', 'input-x9x0', 'input-y1y2', 'input-y3y4', 'input-y5y6'];
      const hidden1Ids = ['hidden-h1h2', 'hidden-h3h4', 'hidden-h5h6', 'hidden-h7h8', 'hidden-h9h0', 'hidden-i1i2', 'hidden-i3i4', 'hidden-i5i6', 'hidden-i7i8', 'hidden-i9i0', 'hidden-j1j2', 'hidden-j3j4', 'hidden-j5j6', 'hidden-j7j8', 'hidden-j9j0', 'hidden-k1k2'];
      const hidden2Ids = ['hidden-l1l2', 'hidden-l3l4', 'hidden-l5l6', 'hidden-l7l8', 'hidden-l9l0', 'hidden-m1m2', 'hidden-m3m4', 'hidden-m5m6', 'hidden-m7m8', 'hidden-m9m0', 'hidden-n1n2', 'hidden-n3n4', 'hidden-n5n6', 'hidden-n7n8', 'hidden-n9n0', 'hidden-o1o2'];
      const hidden3Ids = ['hidden-p1p2', 'hidden-p3p4', 'hidden-p5p6', 'hidden-p7p8', 'hidden-p9p0', 'hidden-q1q2', 'hidden-q3q4', 'hidden-q5q6', 'hidden-q7q8', 'hidden-q9q0', 'hidden-r1r2', 'hidden-r3r4', 'hidden-r5r6', 'hidden-r7r8', 'hidden-r9r0', 'hidden-s1s2'];
      const hidden4Ids = ['hidden-t1t2', 'hidden-t3t4', 'hidden-t5t6', 'hidden-t7t8', 'hidden-t9t0', 'hidden-u1u2', 'hidden-u3u4', 'hidden-u5u6', 'hidden-u7u8', 'hidden-u9u0', 'hidden-v1v2', 'hidden-v3v4', 'hidden-v5v6', 'hidden-v7v8', 'hidden-v9v0', 'hidden-w1w2'];
      const outputIds = ['output-z1z2', 'output-z3z4', 'output-z5z6', 'output-z7z8'];

      let edgeId = 1;
      // Input -> Hidden 1 (fully connected)
      inputIds.forEach(inputId => {
        hidden1Ids.forEach(hiddenId => {
          edges.push({ id: `e${edgeId++}`, source: inputId, target: hiddenId });
        });
      });
      // Hidden 1 -> Hidden 2 (fully connected)
      hidden1Ids.forEach(h1Id => {
        hidden2Ids.forEach(h2Id => {
          edges.push({ id: `e${edgeId++}`, source: h1Id, target: h2Id });
        });
      });
      // Hidden 2 -> Hidden 3 (fully connected)
      hidden2Ids.forEach(h2Id => {
        hidden3Ids.forEach(h3Id => {
          edges.push({ id: `e${edgeId++}`, source: h2Id, target: h3Id });
        });
      });
      // Hidden 3 -> Hidden 4 (fully connected)
      hidden3Ids.forEach(h3Id => {
        hidden4Ids.forEach(h4Id => {
          edges.push({ id: `e${edgeId++}`, source: h3Id, target: h4Id });
        });
      });
      // Hidden 4 -> Output (fully connected)
      hidden4Ids.forEach(h4Id => {
        outputIds.forEach(outputId => {
          edges.push({ id: `e${edgeId++}`, source: h4Id, target: outputId });
        });
      });

      return edges;
    })(),
  },
  {
    id: 'simple-rnn',
    name: 'Simple RNN (Sum)',
    description: 'Simplest RNN example. Sums a sequence of 2 numbers.',
    category: 'other',
    trainingConfig: {
      epochs: 50,
      learningRate: 0.01,
      batchSize: 2,
      lossFunction: 'meanSquaredError',
      optimizer: 'adam',
    },
    dataset: `[0, 0],0
[0, 1],1
[1, 0],1
[1, 1],2
[1, 2],3
[2, 1],3
[2, 2],4
[2, 3],5
[3, 2],5
[3, 3],6
[3, 4],7
[4, 3],7
[4, 4],8
[4, 5],9
[5, 4],9
[5, 5],10
[5, 6],11
[6, 5],11
[6, 6],12
[6, 7],13
[7, 6],13
[7, 7],14
[8, 7],15
[8, 8],16
[8, 9],17
[9, 8],17
[9, 9],18
[9, 10],19
[10, 9],19
[10, 10],20
[10, 11],21
[11, 10],21
[11, 11],22
[11, 12],23
[12, 11],23
[12, 12],24
[12, 13],25
[13, 12],25
[13, 13],26
[13, 14],27
[14, 13],27
[14, 14],28
[14, 15],29
[15, 14],29
[15, 15],30
[15, 16],31`,
    nodes: [
      {
        id: 'input-seq-2',
        type: 'neuron',
        position: { x: 100, y: 200 },
        data: {
          type: 'input',
          label: 'Input Sequence',
          dataMode: 'sequence',
          isSequence: true,
          sequenceLength: 2
        },
      },
      {
        id: 'rnn-node',
        type: 'neuron',
        position: { x: 350, y: 200 },
        data: {
          type: 'recurrent',
          label: 'RNN',
          activation: 'linear',
          returnSequences: false
        },
      },
      {
        id: 'output-sum',
        type: 'neuron',
        position: { x: 600, y: 200 },
        data: {
          type: 'output',
          label: 'Sum',
          activation: 'linear'
        },
      },
    ],
    edges: [
      {
        id: 'e-seq-rnn',
        source: 'input-seq-2',
        target: 'rnn-node',
      },
      {
        id: 'e-rnn-out',
        source: 'rnn-node',
        target: 'output-sum',
      },
    ],
  },
];

