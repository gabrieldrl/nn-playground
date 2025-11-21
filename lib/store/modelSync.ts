import * as tf from '@tensorflow/tfjs';
import { useNeuralNetworkStore } from './useNeuralNetworkStore';

/**
 * Syncs TensorFlow.js model weights and biases to the Zustand store
 * This allows React components to display live updates during training
 */
export async function syncModelToStore(model: tf.LayersModel) {
  const store = useNeuralNetworkStore.getState();
  const layers = model.layers;
  const edges = store.edges;
  
  // In functional API, layers are flat list but named with node IDs
  // We can just iterate layers and map to neurons directly
  
  for (const layer of layers) {
      const nodeId = layer.name;
      const neuron = store.neuronData[nodeId];
      
      // Skip if not a neuron layer (e.g. merge layers if any) or no corresponding neuron data
      if (!neuron) continue;
      
      // Skip layers with no weights (Input, Flatten)
      const weights = layer.getWeights();
      if (weights.length === 0) continue;
      
      // Dense: [kernel, bias]
      // RNN: [kernel, recurrent_kernel, bias]
      
    if (weights.length >= 2) {
          const kernelTensor = weights[0];
          const biasTensor = weights[weights.length - 1]; // Bias is always last
          
          const kernel = await kernelTensor.array() as number[][];
          const bias = (await biasTensor.array() as number[])[0]; // Bias is scalar [1] -> value
          
          // Map kernel weights back to edges
          // We need to know input order to map kernel rows to source IDs
          const incomingEdges = edges.filter(e => e.target === nodeId);
          incomingEdges.sort((a, b) => a.source.localeCompare(b.source));
          
          const neuronWeights: Record<string, number> = {};
          
          // If input is scalar, kernel is [num_edges, 1]
          incomingEdges.forEach((edge, idx) => {
              // kernel is column vector [n, 1]
              // kernel[idx][0] is the weight
              if (idx < kernel.length) {
                  neuronWeights[edge.source] = kernel[idx][0];
              }
          });
          
          // If RNN, handle recurrent weight
          if (weights.length === 3) {
              const recurrentKernelTensor = weights[1];
              const recurrentKernel = await recurrentKernelTensor.array() as number[][];
              // [1, 1] for simple RNN
              neuronWeights[nodeId] = recurrentKernel[0][0];
            }
        
          // Update store
        const updates: any = {};
        
        // Update weights only if not frozen
        if (!neuron.frozen?.weights) {
              // Merge with existing weights to preserve structure if needed, 
              // but here we rebuilt weights map from scratch based on edges.
              // Just update the values we found.
              updates.weights = { ...neuron.weights, ...neuronWeights };
        }
        
        // Update bias only if not frozen
        if (!neuron.frozen?.bias) {
              updates.bias = bias;
        }
        
        if (Object.keys(updates).length > 0) {
              store.updateNeuronData(nodeId, updates);
        }
    }
  }
}

/**
 * Restores frozen weights and biases in the model from the store
 * This ensures that "frozen" parameters don't get updated by the optimizer
 */
export async function restoreFrozenValues(model: tf.LayersModel) {
  const store = useNeuralNetworkStore.getState();
  
  // Iterate layers and restore frozen values
  for (const layer of model.layers) {
      const nodeId = layer.name;
      const neuron = store.neuronData[nodeId];
      if (!neuron) continue;
      
      // Check if anything is frozen
      // We treat undefined as false (not frozen)
      const isWeightsFrozen = !!neuron.frozen?.weights;
      const isBiasFrozen = !!neuron.frozen?.bias;
      const isRecurrentFrozen = !!neuron.frozen?.recurrentWeights;
      
      // If nothing is frozen, we MUST skip restoration to allow training updates
      if (!isWeightsFrozen && !isBiasFrozen && !isRecurrentFrozen) continue;
      
    const weights = layer.getWeights();
      if (weights.length === 0) continue;
      
      let needsUpdate = false;
      
      // Get current model weights (to modify)
      const kernelTensor = weights[0];
      const biasTensor = weights[weights.length - 1];
      const kernel = await kernelTensor.array() as number[][];
      const bias = await biasTensor.array() as number[];
        
      const newKernel = kernel.map(row => [...row]);
      const newBias = [...bias];
      
      // Restore frozen bias
      if (isBiasFrozen) {
          newBias[0] = neuron.bias;
          needsUpdate = true;
        }
        
      // Restore frozen weights
      if (isWeightsFrozen) {
          const incomingEdges = store.edges.filter(e => e.target === nodeId);
          incomingEdges.sort((a, b) => a.source.localeCompare(b.source));
          
          incomingEdges.forEach((edge, idx) => {
              if (idx < newKernel.length) {
                  const frozenVal = neuron.weights[edge.source];
                  if (frozenVal !== undefined) {
                      newKernel[idx][0] = Array.isArray(frozenVal) ? frozenVal[0] : frozenVal;
                needsUpdate = true;
              }
            }
          });
        }
      
      const newWeightsList = [tf.tensor2d(newKernel), tf.tensor1d(newBias)];
        
      // Restore recurrent weights if RNN
      if (weights.length === 3) {
          const recurrentTensor = weights[1];
          const recurrent = await recurrentTensor.array() as number[][];
          const newRecurrent = recurrent.map(row => [...row]);
          
          // Check if frozen - "Freeze Memory" or "Freeze Weights" might cover this
          // In editor, we grouped them or added specific toggle.
          // Let's use specific flag if available, or fallback to 'weights' if bundled?
          // In Plan we said: Update freezing application to handle RNN-specific weights separately when "Freeze Memory" is selected.
          
          // We added `recurrentWeights` to Frozen interface.
          if (isRecurrentFrozen) {
               const frozenVal = neuron.weights[nodeId]; // Stored self-weight
               if (frozenVal !== undefined) {
                   newRecurrent[0][0] = Array.isArray(frozenVal) ? frozenVal[0] : frozenVal;
                   needsUpdate = true;
            }
          }
          
          // Insert recurrent tensor in middle
          newWeightsList.splice(1, 0, tf.tensor2d(newRecurrent));
        }

      if (needsUpdate) {
          layer.setWeights(newWeightsList);
    }
  }
}

/**
 * Forcefully restores all weights from store to model
 * Used when starting training to ensure model matches UI
 */
export async function restoreAllWeightsFromStore(model: tf.LayersModel) {
    // Just re-use the sync logic but force update everything
    // Actually we can reuse `restoreFrozenValues` logic but ignore frozen flags?
    // Or just reuse the implementation but assume everything "frozen" to store state.
    
  const store = useNeuralNetworkStore.getState();
    for (const layer of model.layers) {
      const nodeId = layer.name;
      const neuron = store.neuronData[nodeId];
      if (!neuron) continue;
      
    const weights = layer.getWeights();
      if (weights.length === 0) continue;
      
      // Get current weights structure
      const kernelTensor = weights[0];
      const kernel = await kernelTensor.array() as number[][];
      
      // Construct new weights from store
      const newKernel = kernel.map(row => [...row]); // shape [n, 1]
      const newBias = [neuron.bias]; // shape [1]
      
      // Input weights
      const incomingEdges = store.edges.filter(e => e.target === nodeId);
      incomingEdges.sort((a, b) => a.source.localeCompare(b.source));
      
      incomingEdges.forEach((edge, idx) => {
          if (idx < newKernel.length) {
              const val = neuron.weights[edge.source];
              if (val !== undefined) newKernel[idx][0] = Array.isArray(val) ? val[0] : val;
          }
      });
      
      const newWeightsList = [tf.tensor2d(newKernel), tf.tensor1d(newBias)];
      
      // Recurrent weights
      if (weights.length === 3) {
          const recurrentTensor = weights[1];
          const recurrent = await recurrentTensor.array() as number[][];
          const newRecurrent = recurrent.map(row => [...row]);
          
          const val = neuron.weights[nodeId];
          if (val !== undefined) newRecurrent[0][0] = Array.isArray(val) ? val[0] : val;
          
          newWeightsList.splice(1, 0, tf.tensor2d(newRecurrent));
      }
      
      layer.setWeights(newWeightsList);
        }
}

// Add a placeholder syncStoreToModel for Functional API since explicit rebuilding is preferred currently
// or implement efficient weight pushing later.
export async function syncStoreToModel(model: tf.LayersModel) {
    await restoreAllWeightsFromStore(model);
      }
