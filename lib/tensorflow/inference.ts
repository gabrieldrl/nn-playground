import * as tf from '@tensorflow/tfjs';
import { Node } from 'reactflow';
import { NeuronData } from '../store/useNeuralNetworkStore';

/**
 * Runs inference on the model with given inputs
 */
export async function runInference(
  model: tf.LayersModel,
  inputs: (number | number[])[],
  inputNodes: Node[],
  neuronData: Record<string, NeuronData>
): Promise<(number | number[])[]> {
  // Construct inputs for multi-input model
  const inputTensors: tf.Tensor[] = [];
  const numInputs = model.inputs.length;
  
  if (inputs.length !== numInputs) {
      throw new Error(`Expected ${numInputs} inputs, got ${inputs.length}`);
  }
  
  for (let i = 0; i < numInputs; i++) {
      const val = inputs[i];
      const node = inputNodes[i];
      const data = neuronData[node.id] || (node.data as any);
      
      const isSequence = data.isSequence ?? data.dataMode === 'sequence';
      const inputType = data.inputType || 'scalar';
      
      // Logic from trainer.ts
      if (Array.isArray(val)) {
          const tensor = tf.tensor(val); // Shape depends on data
          
          // Check if we need to expand dims
          if (isSequence) {
             // Sequence: Expect [batch, time, features]
             // val is [time] (scalar seq) or [time, features] (vector seq)
             // tensor is [time] or [time, features]
             
             // Add batch dim -> [1, time] or [1, time, features]
             const batched = tensor.expandDims(0);
             
             if (batched.rank === 2) {
                 // [1, time] -> [1, time, 1]
                 inputTensors.push(batched.expandDims(2));
             } else {
                 // [1, time, features] - already correct
                 inputTensors.push(batched);
             }
          } else {
              // Vector: Expect [batch, features]
              // val is [features]
              // tensor is [features]
              
              // Add batch dim -> [1, features]
              inputTensors.push(tensor.expandDims(0));
          }
      } else {
          // Scalar input: number -> [1, 1]
          const tensor = tf.tensor2d([val], [1, 1]);
          inputTensors.push(tensor);
      }
  }

  // Predict
  const prediction = model.predict(inputTensors as any);
  
  // Normalize result to Tensor[]
  const predictions = Array.isArray(prediction) ? prediction : [prediction as tf.Tensor];
  
  const results: (number | number[])[] = [];
  
  for (const p of predictions) {
      const res = await p.array();
      // Result is [batch, output_dim] or [batch, time, output_dim]
      // We assume batch=1
      const batchRes = (res as any[])[0]; // scalar or array
      
      results.push(batchRes);
      
      p.dispose();
  }

  // Clean up inputs
  inputTensors.forEach(t => t.dispose());
  
  return results;
}

