import * as tf from '@tensorflow/tfjs';
import { Node, Edge } from 'reactflow';
import { ActivationFunction } from '../store/useNeuralNetworkStore';

/**
 * Applies connection masks to ensure only specified connections are active
 * This function can be called during training to maintain sparse structure
 * Preserves frozen weights when applying masks
 */
export async function applyConnectionMasks(
  model: tf.Sequential,
  nodes: Node[],
  edges: Edge[]
): Promise<void> {
  // Build connection map: source -> target
  const connectionMap = new Map<string, Set<string>>();
  edges.forEach(edge => {
    if (!connectionMap.has(edge.source)) {
      connectionMap.set(edge.source, new Set());
    }
    connectionMap.get(edge.source)!.add(edge.target);
  });

  // Build layer structure (same logic as buildModelFromGraph)
  const inputNodes = nodes.filter(n => (n.data as any).type === 'input');
  const reverseAdjacencyMap = new Map<string, string[]>();
  edges.forEach(edge => {
    if (!reverseAdjacencyMap.has(edge.target)) {
      reverseAdjacencyMap.set(edge.target, []);
    }
    reverseAdjacencyMap.get(edge.target)!.push(edge.source);
  });

  const layers: string[][] = [];
  layers.push(inputNodes.map(n => n.id));
  const processed = new Set<string>(inputNodes.map(n => n.id));
  let currentLayer = [...inputNodes.map(n => n.id)];

  while (currentLayer.length > 0) {
    const nextLayer: string[] = [];
    currentLayer.forEach(nodeId => {
      const targets = connectionMap.get(nodeId) || new Set();
      targets.forEach(targetId => {
        if (!processed.has(targetId)) {
          const inputs = reverseAdjacencyMap.get(targetId) || [];
          if (inputs.every(inputId => processed.has(inputId))) {
            nextLayer.push(targetId);
            processed.add(targetId);
          }
        }
      });
    });
    if (nextLayer.length > 0) {
      layers.push(nextLayer);
      currentLayer = nextLayer;
    } else {
      break;
    }
  }

  // Apply masks to each layer
  for (let i = 0; i < layers.length - 1; i++) {
    const currentLayerNodes = layers[i];
    const nextLayerNodes = layers[i + 1];
    const layer = model.layers[i];

    const weights = layer.getWeights();
    if (weights.length >= 2) {
      const weightTensor = weights[0];
      const biasTensor = weights[1];

      // Create connection mask
      const maskArray: number[][] = [];
      for (let inputIdx = 0; inputIdx < currentLayerNodes.length; inputIdx++) {
        const sourceNodeId = currentLayerNodes[inputIdx];
        const row: number[] = [];
        for (let outputIdx = 0; outputIdx < nextLayerNodes.length; outputIdx++) {
          const targetNodeId = nextLayerNodes[outputIdx];
          const hasConnection = connectionMap.get(sourceNodeId)?.has(targetNodeId) || false;
          row.push(hasConnection ? 1 : 0);
        }
        maskArray.push(row);
      }

      // Apply mask: multiply weights by mask (0 for non-existent connections)
      // But preserve frozen weights - don't mask them to 0
      const { useNeuralNetworkStore } = await import('../store/useNeuralNetworkStore');
      const store = useNeuralNetworkStore.getState();
      const weightArray = await weightTensor.array() as number[][];
      const newWeightArray = weightArray.map(row => [...row]);
      
      // Preserve frozen weights and apply mask to non-frozen weights
      for (let inputIdx = 0; inputIdx < currentLayerNodes.length; inputIdx++) {
        const sourceNodeId = currentLayerNodes[inputIdx];
        for (let outputIdx = 0; outputIdx < nextLayerNodes.length; outputIdx++) {
          const targetNeuronId = nextLayerNodes[outputIdx];
          const neuron = store.neuronData[targetNeuronId];
          const hasConnection = connectionMap.get(sourceNodeId)?.has(targetNeuronId) || false;
          const isFrozen = neuron?.frozen?.weights;
          
          if (!hasConnection) {
            // No connection - set to 0 (unless frozen, then preserve frozen value)
            if (!isFrozen) {
              newWeightArray[inputIdx][outputIdx] = 0;
            } else if (neuron?.weights && typeof neuron.weights === 'object') {
              const frozenWeight = neuron.weights[sourceNodeId];
              if (frozenWeight !== undefined) {
                newWeightArray[inputIdx][outputIdx] = frozenWeight;
              } else {
                newWeightArray[inputIdx][outputIdx] = 0;
              }
            }
          } else if (isFrozen) {
            // Has connection and is frozen - preserve frozen weight
            if (neuron?.weights && typeof neuron.weights === 'object') {
              const frozenWeight = neuron.weights[sourceNodeId];
              if (frozenWeight !== undefined) {
                newWeightArray[inputIdx][outputIdx] = frozenWeight;
              }
            }
          }
          // If has connection and not frozen, keep the current weight value (mask doesn't change it)
        }
      }
      
      const maskedWeightTensor = tf.tensor2d(newWeightArray);
      const biasTensorClone = biasTensor.clone();


      // Set masked weights (layer.setWeights takes ownership of the tensors)
      layer.setWeights([maskedWeightTensor, biasTensorClone]);

      // Clean up temporary tensors
      // Note: Don't dispose weightTensor, biasTensor, maskedWeightTensor, or biasTensorClone
      // - weightTensor and biasTensor are layer variables (managed by TensorFlow)
      // - maskedWeightTensor and biasTensorClone are now owned by the layer after setWeights()
    }
  }
}

/**
 * Converts React Flow graph to TensorFlow.js Sequential model
 * Respects exact edge connections by masking unused weights to 0
 */
export async function buildModelFromGraph(
  nodes: Node[],
  edges: Edge[],
  neuronData: Record<string, { activation: ActivationFunction }>
): Promise<tf.Sequential> {
  // Identify input, hidden, and output neurons
  const inputNodes = nodes.filter(n => (n.data as any).type === 'input');
  const outputNodes = nodes.filter(n => (n.data as any).type === 'output');
  const hiddenNodes = nodes.filter(n => (n.data as any).type === 'hidden');
  
  if (inputNodes.length === 0) {
    throw new Error('Network must have at least one input neuron');
  }
  if (outputNodes.length === 0) {
    throw new Error('Network must have at least one output neuron');
  }
  
  // Build connection map: source -> target
  const connectionMap = new Map<string, Set<string>>();
  edges.forEach(edge => {
    if (!connectionMap.has(edge.source)) {
      connectionMap.set(edge.source, new Set());
    }
    connectionMap.get(edge.source)!.add(edge.target);
  });

  // Build reverse adjacency map (incoming edges)
  const reverseAdjacencyMap = new Map<string, string[]>();
  edges.forEach(edge => {
    if (!reverseAdjacencyMap.has(edge.target)) {
      reverseAdjacencyMap.set(edge.target, []);
    }
    reverseAdjacencyMap.get(edge.target)!.push(edge.source);
  });
  
  // Determine layer structure based on distance from inputs
  const layers: string[][] = [];
  
  // Layer 0: Input nodes
  layers.push(inputNodes.map(n => n.id));
  
  // Build subsequent layers
  const processed = new Set<string>(inputNodes.map(n => n.id));
  let currentLayer = [...inputNodes.map(n => n.id)];
  
  while (currentLayer.length > 0) {
    const nextLayer: string[] = [];
    
    currentLayer.forEach(nodeId => {
      const targets = connectionMap.get(nodeId) || new Set();
      targets.forEach(targetId => {
        if (!processed.has(targetId)) {
          // Check if all inputs to this node are processed
          const inputs = reverseAdjacencyMap.get(targetId) || [];
          if (inputs.every(inputId => processed.has(inputId))) {
            nextLayer.push(targetId);
            processed.add(targetId);
          }
        }
      });
    });
    
    if (nextLayer.length > 0) {
      layers.push(nextLayer);
      currentLayer = nextLayer;
    } else {
      break;
    }
  }
  
  // Create TensorFlow.js Sequential model
  const model = tf.sequential();
  
  // Add layers and create connection masks
  for (let i = 0; i < layers.length - 1; i++) {
    const currentLayerNodes = layers[i];
    const nextLayerNodes = layers[i + 1];
    
    // Determine activation function for this layer
    // Use the activation of the first neuron in the next layer
    const firstNextNode = nodes.find(n => n.id === nextLayerNodes[0]);
    const activation = firstNextNode 
      ? mapActivationFunction(neuronData[firstNextNode.id]?.activation || 'relu')
      : 'relu';
    
    // Add dense layer
    const layer = tf.layers.dense({
      units: nextLayerNodes.length,
      inputShape: i === 0 ? [currentLayerNodes.length] : undefined,
      activation: activation as any,
    });
    model.add(layer);
  }
  
  // Apply connection masks to ensure only specified connections are active
  await applyConnectionMasks(model, nodes, edges);

  // Try to load saved model weights if they exist and match the current structure
  const { useNeuralNetworkStore } = await import('../store/useNeuralNetworkStore');
  const store = useNeuralNetworkStore.getState();
  if (store.savedModelWeights) {
    const weightsLoaded = await store.loadModelWeights(model);
    if (weightsLoaded) {
      // Re-apply connection masks after loading weights to ensure sparse structure
      await applyConnectionMasks(model, nodes, edges);
    }
  }

  return model;
}

function mapActivationFunction(activation: ActivationFunction): string {
  switch (activation) {
    case 'relu':
      return 'relu';
    case 'sigmoid':
      return 'sigmoid';
    case 'linear':
      return 'linear';
    case 'binaryStep':
      // TensorFlow.js doesn't have a built-in binary step function
      // thresholdedReLU gives 0 for x < 0 and x for x >= 0
      // For true binary step (0 or 1), we'd need a custom activation
      // For now, we'll use thresholdedReLU as an approximation
      return 'thresholdedReLU';
    case 'tanh':
      return 'tanh';
    case 'softmax':
      return 'softmax';
    case 'leakyRelu':
      return 'leakyRelu';
    default:
      return 'relu';
  }
}

/**
 * Validates the network structure
 */
export function validateNetwork(nodes: Node[], edges: Edge[]): { valid: boolean; error?: string } {
  if (nodes.length === 0) {
    return { valid: false, error: 'Network must have at least one neuron' };
  }
  
  const inputNodes = nodes.filter(n => (n.data as any).type === 'input');
  const outputNodes = nodes.filter(n => (n.data as any).type === 'output');
  
  if (inputNodes.length === 0) {
    return { valid: false, error: 'Network must have at least one input neuron' };
  }
  
  if (outputNodes.length === 0) {
    return { valid: false, error: 'Network must have at least one output neuron' };
  }
  
  // Check for cycles (simple check - not exhaustive)
  const visited = new Set<string>();
  const recStack = new Set<string>();
  
  function hasCycle(nodeId: string): boolean {
    if (recStack.has(nodeId)) {
      return true;
    }
    if (visited.has(nodeId)) {
      return false;
    }
    
    visited.add(nodeId);
    recStack.add(nodeId);
    
    const outgoingEdges = edges.filter(e => e.source === nodeId);
    for (const edge of outgoingEdges) {
      if (hasCycle(edge.target)) {
        return true;
      }
    }
    
    recStack.delete(nodeId);
    return false;
  }
  
  for (const node of nodes) {
    if (!visited.has(node.id)) {
      if (hasCycle(node.id)) {
        return { valid: false, error: 'Network contains cycles. Feedforward networks only.' };
      }
    }
  }
  
  return { valid: true };
}

