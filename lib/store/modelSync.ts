import * as tf from '@tensorflow/tfjs';
import { useNeuralNetworkStore } from './useNeuralNetworkStore';

/**
 * Syncs TensorFlow.js model weights and biases to the Zustand store
 * This allows React components to display live updates during training
 */
export async function syncModelToStore(model: tf.Sequential) {
  const store = useNeuralNetworkStore.getState();
  const layers = model.layers;
  const nodes = store.nodes;
  const edges = store.edges;
  
  // Build layer structure (same as modelBuilder)
  const inputNodes = nodes.filter(n => (n.data as any).type === 'input');
  const connectionMap = new Map<string, Set<string>>();
  edges.forEach(edge => {
    if (!connectionMap.has(edge.source)) {
      connectionMap.set(edge.source, new Set());
    }
    connectionMap.get(edge.source)!.add(edge.target);
  });
  
  const reverseAdjacencyMap = new Map<string, string[]>();
  edges.forEach(edge => {
    if (!reverseAdjacencyMap.has(edge.target)) {
      reverseAdjacencyMap.set(edge.target, []);
    }
    reverseAdjacencyMap.get(edge.target)!.push(edge.source);
  });
  
  const layerStructure: string[][] = [];
  layerStructure.push(inputNodes.map(n => n.id));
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
      layerStructure.push(nextLayer);
      currentLayer = nextLayer;
    } else {
      break;
    }
  }
  
  // Process layers sequentially to properly await async operations
  for (let layerIndex = 0; layerIndex < layers.length; layerIndex++) {
    const layer = layers[layerIndex];
    const weights = layer.getWeights();
    if (weights.length >= 2) {
      const weightTensor = weights[0]; // Shape: [inputSize, outputSize]
      const biasTensor = weights[1]; // Shape: [outputSize]
      
      // Get values as arrays
      const weightValues = await weightTensor.array();
      const biasValues = await biasTensor.array();
      
      // Type assertions for tensor arrays
      const weightArray = weightValues as number[][];
      const biasArray = biasValues as number[];
      
      // Get layer structure
      const currentLayerNodes = layerStructure[layerIndex];
      const nextLayerNodes = layerStructure[layerIndex + 1];
      
      if (!currentLayerNodes || !nextLayerNodes) continue;
      
      // Update each output neuron in this layer
      nextLayerNodes.forEach((outputNeuronId, outputIdx) => {
        if (outputIdx >= biasArray.length) return;
        
        const neuron = store.neuronData[outputNeuronId];
        if (!neuron) return;
        
        // Build weight map: source neuron ID -> weight value
        const weightMap: Record<string, number> = {};
        currentLayerNodes.forEach((inputNeuronId, inputIdx) => {
          // Check if connection exists
          if (connectionMap.get(inputNeuronId)?.has(outputNeuronId)) {
            // Weight is at weightArray[inputIdx][outputIdx]
            if (inputIdx < weightArray.length && outputIdx < weightArray[inputIdx].length) {
              weightMap[inputNeuronId] = weightArray[inputIdx][outputIdx];
            }
          }
        });
        
        // Only update non-frozen values
        const updates: any = {};
        
        // Update weights only if not frozen
        if (!neuron.frozen?.weights) {
          updates.weights = weightMap;
        }
        
        // Update bias only if not frozen
        if (!neuron.frozen?.bias) {
          updates.bias = biasArray[outputIdx];
        }
        
        // Only update if there are changes to make
        if (Object.keys(updates).length > 0) {
          store.updateNeuronData(outputNeuronId, updates);
        }
      });
    }
  }
}

/**
 * Gets neuron data for a specific neuron ID
 */
export function getNeuronData(neuronId: string) {
  const store = useNeuralNetworkStore.getState();
  return store.neuronData[neuronId] || null;
}

/**
 * Syncs all weights and biases from the store to the TensorFlow model
 * This ensures manual edits to weights/biases are reflected in the model
 */
export async function syncStoreToModel(model: tf.Sequential) {
  const store = useNeuralNetworkStore.getState();
  const layers = model.layers;
  const nodes = store.nodes;
  
  // Build layer structure
  const inputNodes = nodes.filter((n: any) => (n.data as any).type === 'input');
  const connectionMap = new Map<string, Set<string>>();
  store.edges.forEach(edge => {
    if (!connectionMap.has(edge.source)) {
      connectionMap.set(edge.source, new Set());
    }
    connectionMap.get(edge.source)!.add(edge.target);
  });
  
  const reverseAdjacencyMap = new Map<string, string[]>();
  store.edges.forEach(edge => {
    if (!reverseAdjacencyMap.has(edge.target)) {
      reverseAdjacencyMap.set(edge.target, []);
    }
    reverseAdjacencyMap.get(edge.target)!.push(edge.source);
  });
  
  const layerStructure: string[][] = [];
  layerStructure.push(inputNodes.map(n => n.id));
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
      layerStructure.push(nextLayer);
      currentLayer = nextLayer;
    } else {
      break;
    }
  }
  
  // Process each layer
  for (let layerIndex = 0; layerIndex < layers.length; layerIndex++) {
    const layer = layers[layerIndex];
    const weights = layer.getWeights();
    
    if (weights.length >= 2) {
      const weightTensor = weights[0];
      const biasTensor = weights[1];
      
      // Get current values
      const weightValues = await weightTensor.array();
      const biasValues = await biasTensor.array();
      const weightArray = weightValues as number[][];
      const biasArray = biasValues as number[];
      
      let needsUpdate = false;
      const newWeightArray = weightArray.map(row => [...row]);
      const newBiasArray = [...biasArray];
      
      // Get current and next layer nodes for this layer index
      const currentLayerNodes = layerStructure[layerIndex];
      const nextLayerNodes = layerStructure[layerIndex + 1];
      
      if (!currentLayerNodes || !nextLayerNodes) continue;
      
      // Sync ALL values from store to model
      nextLayerNodes.forEach((outputNeuronId, outputIdx) => {
        if (outputIdx >= biasArray.length) return;
        
        const neuron = store.neuronData[outputNeuronId];
        if (!neuron) return;
        
        // Sync bias from store
        if (neuron.bias !== undefined && newBiasArray[outputIdx] !== neuron.bias) {
          newBiasArray[outputIdx] = neuron.bias;
          needsUpdate = true;
        }
        
        // Sync weights from store
        if (neuron.weights && typeof neuron.weights === 'object') {
          currentLayerNodes.forEach((inputNeuronId, inputIdx) => {
            // Check if connection exists
            if (connectionMap.get(inputNeuronId)?.has(outputNeuronId)) {
              const storeWeight = neuron.weights[inputNeuronId];
              if (storeWeight !== undefined && 
                  inputIdx < newWeightArray.length && 
                  outputIdx < newWeightArray[inputIdx].length &&
                  newWeightArray[inputIdx][outputIdx] !== storeWeight) {
                newWeightArray[inputIdx][outputIdx] = storeWeight;
                needsUpdate = true;
              }
            }
          });
        }
      });
      
      // Update the layer if any values changed
      if (needsUpdate) {
        const newWeightTensor = tf.tensor2d(newWeightArray);
        const newBiasTensor = tf.tensor1d(newBiasArray);
        
        // Set the new weights
        layer.setWeights([newWeightTensor, newBiasTensor]);
        
        // Dispose temporary tensors
        newWeightTensor.dispose();
        newBiasTensor.dispose();
      }
    }
  }
}

/**
 * Restores frozen weights and biases to the TensorFlow model
 * This prevents frozen values from being updated during training
 */
export async function restoreFrozenValues(model: tf.Sequential) {
  const store = useNeuralNetworkStore.getState();
  const layers = model.layers;
  const nodes = store.nodes;
  
  // Process each layer
  for (let layerIndex = 0; layerIndex < layers.length; layerIndex++) {
    const layer = layers[layerIndex];
    const weights = layer.getWeights();
    
    if (weights.length >= 2) {
      const weightTensor = weights[0]; // Shape: [inputSize, outputSize]
      const biasTensor = weights[1]; // Shape: [outputSize]
      
      // Get current values
      const weightValues = await weightTensor.array();
      const biasValues = await biasTensor.array();
      const weightArray = weightValues as number[][];
      const biasArray = biasValues as number[];
      
      let needsUpdate = false;
      const newWeightArray = weightArray.map(row => [...row]);
      const newBiasArray = [...biasArray];
      
      // Build layer structure to map neurons correctly
      const inputNodes = nodes.filter((n: any) => (n.data as any).type === 'input');
      const connectionMap = new Map<string, Set<string>>();
      store.edges.forEach(edge => {
        if (!connectionMap.has(edge.source)) {
          connectionMap.set(edge.source, new Set());
        }
        connectionMap.get(edge.source)!.add(edge.target);
      });
      
      const reverseAdjacencyMap = new Map<string, string[]>();
      store.edges.forEach(edge => {
        if (!reverseAdjacencyMap.has(edge.target)) {
          reverseAdjacencyMap.set(edge.target, []);
        }
        reverseAdjacencyMap.get(edge.target)!.push(edge.source);
      });
      
      const layerStructure: string[][] = [];
      layerStructure.push(inputNodes.map(n => n.id));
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
          layerStructure.push(nextLayer);
          currentLayer = nextLayer;
        } else {
          break;
        }
      }
      
      // Get current and next layer nodes for this layer index
      const currentLayerNodes = layerStructure[layerIndex];
      const nextLayerNodes = layerStructure[layerIndex + 1];
      
      if (!currentLayerNodes || !nextLayerNodes) return;
      
      // Restore frozen values
      nextLayerNodes.forEach((outputNeuronId, outputIdx) => {
        if (outputIdx >= biasArray.length) return;
        
        const neuron = store.neuronData[outputNeuronId];
        if (!neuron) return;
        
        // Restore frozen bias
        if (neuron.frozen?.bias) {
          newBiasArray[outputIdx] = neuron.bias;
          needsUpdate = true;
        }
        
        // Restore frozen weights
        if (neuron.frozen?.weights && neuron.weights && typeof neuron.weights === 'object') {
          currentLayerNodes.forEach((inputNeuronId, inputIdx) => {
            // Check if connection exists and weight is frozen
            if (connectionMap.get(inputNeuronId)?.has(outputNeuronId)) {
              const weight = neuron.weights[inputNeuronId];
              if (weight !== undefined && inputIdx < newWeightArray.length && outputIdx < newWeightArray[inputIdx].length) {
                newWeightArray[inputIdx][outputIdx] = weight;
                needsUpdate = true;
              }
            }
          });
        }
      });
      
      // Update the layer if any frozen values were restored
      if (needsUpdate) {
        const newWeightTensor = tf.tensor2d(newWeightArray);
        const newBiasTensor = tf.tensor1d(newBiasArray);
        
        // Set the new weights
        layer.setWeights([newWeightTensor, newBiasTensor]);
        
        // Dispose temporary tensors
        newWeightTensor.dispose();
        newBiasTensor.dispose();
      }
    }
  }
}

