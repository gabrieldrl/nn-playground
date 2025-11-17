/**
 * Splits a dataset into training, validation, and test sets based on stored indices
 */
export function splitDataset(
  inputs: number[][],
  outputs: number[][],
  indices: { train: number[]; validation: number[]; test: number[] }
): {
  train: { inputs: number[][]; outputs: number[][] };
  validation: { inputs: number[][]; outputs: number[][] };
  test: { inputs: number[][]; outputs: number[][] };
} {
  // Use indices to select the correct rows
  const trainInputs = indices.train.map(idx => inputs[idx]);
  const trainOutputs = indices.train.map(idx => outputs[idx]);
  
  const validationInputs = indices.validation.map(idx => inputs[idx]);
  const validationOutputs = indices.validation.map(idx => outputs[idx]);
  
  const testInputs = indices.test.map(idx => inputs[idx]);
  const testOutputs = indices.test.map(idx => outputs[idx]);
  
  return {
    train: {
      inputs: trainInputs,
      outputs: trainOutputs,
    },
    validation: {
      inputs: validationInputs,
      outputs: validationOutputs,
    },
    test: {
      inputs: testInputs,
      outputs: testOutputs,
    },
  };
}

