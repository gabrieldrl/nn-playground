import * as tf from '@tensorflow/tfjs';

/**
 * Runs inference on the model with given inputs
 */
export async function runInference(
  model: tf.Sequential,
  inputs: number[]
): Promise<number[]> {
  const inputTensor = tf.tensor2d([inputs]);
  const prediction = model.predict(inputTensor) as tf.Tensor;
  const result = await prediction.array();
  
  // Clean up tensors
  inputTensor.dispose();
  prediction.dispose();
  
  // Handle different result shapes
  if (Array.isArray(result)) {
    if (Array.isArray(result[0])) {
      return result[0] as number[];
    } else {
      return [result[0] as number];
    }
  }
  
  return [result as number];
}

