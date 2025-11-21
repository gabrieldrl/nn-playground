/**
 * Splits a dataset into training, validation, and test sets based on stored indices
 */
export function splitDataset(
  inputs: (number | number[])[][],
  outputs: (number | number[])[][],
  indices: { train: number[]; validation: number[]; test: number[] }
): {
  train: { inputs: (number | number[])[][]; outputs: (number | number[])[][] };
  validation: { inputs: (number | number[])[][]; outputs: (number | number[])[][] };
  test: { inputs: (number | number[])[][]; outputs: (number | number[])[][] };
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

