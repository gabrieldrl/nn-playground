import * as tf from '@tensorflow/tfjs';
import { useNeuralNetworkStore } from '../store/useNeuralNetworkStore';
import { syncModelToStore, restoreFrozenValues } from '../store/modelSync';

export type LossFunction = 'meanSquaredError' | 'meanAbsoluteError' | 'binaryCrossentropy';

interface TrainingOptions {
  epochs: number;
  learningRate: number;
  batchSize: number;
  lossFunction: LossFunction;
  optimizer: 'sgd' | 'adam';
  startEpoch?: number; // Starting epoch number for continuation training
  validationData?: {
    inputs: (number | number[])[][];
    outputs: (number | number[])[][];
  };
}

/**
 * Trains the TensorFlow.js model with real-time weight/bias updates
 */
export async function trainModel(
  model: tf.LayersModel,
  inputs: (number | number[])[][],
  outputs: (number | number[])[][],
  options: TrainingOptions,
  onLog?: (message: string) => void
): Promise<void> {
  const store = useNeuralNetworkStore.getState();
  
  // Helper to convert mixed data (number | number[])[][] to Tensors
  // If input neurons expect sequence, the data at that index will be number[]
  // If they expect scalar, it's number
  // But wait, tf.tensor needs uniform shape? 
  // No, functional API takes a list of tensors, one per input node.
  
  // We need to split `inputs` (rows of data) into column-based arrays for each input node.
  const numInputs = model.inputs.length;
  const inputTensors: tf.Tensor[] = [];
  
  // Assuming inputs[row][col] corresponds to model.inputs[col]
  // We iterate columns first
  for (let col = 0; col < numInputs; col++) {
      // Get the corresponding input layer/node from the model
      // model.inputs[col].name contains the node ID (e.g. "input_1" or "node-id")
      // However, in Functional API, the SymbolicTensor name might be "node-id/Placeholder"
      // We need to map column index to the specific input node in our store to check its type.
      
      // Since we build the model inputs in the same order as `model.inputs`, 
      // and `model.inputs` comes from `finalInputs` in `modelBuilder.ts`,
      // which comes from `orderedInputNodes` (filtered by type='input').
      
      // So col index maps to `store.nodes.filter(type=='input')[col]`
      
      // We need access to node definitions to know if it's a Sequence or Vector
      const inputNodes = store.nodes.filter(n => (n.data as any).type === 'input');
      const node = inputNodes[col];
      const nodeData = store.neuronData[node.id] || (node.data as any);
      
      const isSequenceType = nodeData.isSequence ?? nodeData.dataMode === 'sequence';
      
      // Gather all rows for this column
      const colData = inputs.map(row => row[col]);
  
      // Check if this column contains scalars or arrays (sequences)
      const isArrayData = Array.isArray(colData[0]);
      
      if (isArrayData) {
          // Sequence data: [batch, timesteps, features=1] OR Vector data: [batch, features]
          // colData is [ [1,2,3], [4,5,6] ]
          
          const tensor = tf.tensor(colData as number[][]); 
          
          // Check if we need to expand dims
          // If node is "Time Sequence" (isSequenceType=true), InputLayer expects [batch, time, features]
          // If data is [batch, time] (scalar sequence), we need to expand to [batch, time, 1]
          // If data is [batch, time, features] (vector sequence), it's already 3D.
          
          if (isSequenceType) {
               if (tensor.rank === 2) {
                   inputTensors.push(tensor.expandDims(2));
               } else {
                   inputTensors.push(tensor);
               }
          } else {
              // If node is "Vector" (isSequenceType=false), InputLayer expects [batch, features]
              // Data should be [batch, features] (rank 2).
              // If we have rank 2, good.
              inputTensors.push(tensor);
          }
      } else {
          // Scalar data: [batch, 1]
          // colData is [1, 2, 3]
          const tensor = tf.tensor2d(colData as number[], [colData.length, 1]);
          inputTensors.push(tensor);
      }
  }

  // Do same for outputs
  const numOutputs = model.outputs.length;
  const outputTensors: tf.Tensor[] = [];
  
  for (let col = 0; col < numOutputs; col++) {
      const colData = outputs.map(row => row[col]);
      const isSequence = Array.isArray(colData[0]);
       if (isSequence) {
          const tensor = tf.tensor(colData as number[][]); 
          outputTensors.push(tensor.expandDims(2));
      } else {
          const tensor = tf.tensor2d(colData as number[], [colData.length, 1]);
          outputTensors.push(tensor);
      }
  }

  // Validation data
  let validationTensors: [tf.Tensor[], tf.Tensor[]] | null = null;
  if (options.validationData && options.validationData.inputs.length > 0) {
       const valInputTensors: tf.Tensor[] = [];
       for (let col = 0; col < numInputs; col++) {
          const colData = options.validationData.inputs.map(row => row[col]);
          const isSequence = Array.isArray(colData[0]);
          if (isSequence) {
              valInputTensors.push(tf.tensor(colData as number[][]).expandDims(2));
          } else {
              valInputTensors.push(tf.tensor2d(colData as number[], [colData.length, 1]));
          }
       }
       
       const valOutputTensors: tf.Tensor[] = [];
       for (let col = 0; col < numOutputs; col++) {
          const colData = options.validationData.outputs.map(row => row[col]);
          const isSequence = Array.isArray(colData[0]);
          if (isSequence) {
              valOutputTensors.push(tf.tensor(colData as number[][]).expandDims(2));
          } else {
              valOutputTensors.push(tf.tensor2d(colData as number[], [colData.length, 1]));
          }
       }
       validationTensors = [valInputTensors, valOutputTensors];
  }

  
  // Compile model with fresh optimizer (important: create new optimizer each time)
  // This ensures optimizer state doesn't persist between training runs
  // Map loss function names to TensorFlow.js format (using snake_case for binaryCrossentropy)
  const lossMap: Record<LossFunction, string> = {
    meanSquaredError: 'meanSquaredError',
    meanAbsoluteError: 'meanAbsoluteError',
    binaryCrossentropy: 'binaryCrossentropy', // TensorFlow.js accepts both camelCase and snake_case
  };
  
  // Select optimizer based on options
  const optimizer = options.optimizer === 'adam'
    ? tf.train.adam(options.learningRate)
    : tf.train.sgd(options.learningRate); // 'sgd' uses SGD

  model.compile({
    optimizer: optimizer,
    loss: lossMap[options.lossFunction],
    metrics: [], // Don't specify metrics - loss is tracked automatically
  });
  
  // Capture console logs
  const originalLog = console.log;
  const logs: string[] = [];
  
  console.log = (...args: any[]) => {
    const message = args.map(arg => 
      typeof arg === 'object' ? JSON.stringify(arg) : String(arg)
    ).join(' ');
    logs.push(message);
    if (onLog) {
      onLog(message);
    }
    originalLog(...args);
  };
  
  try {
    // Initialize model with current frozen values before training starts
    await restoreFrozenValues(model);

    
    // Training loop with callbacks for live updates
    const startEpoch = options.startEpoch || 0;

    for (let epoch = 0; epoch < options.epochs; epoch++) {
      // Check if training should be stopped (before training this epoch)
      const currentStore = useNeuralNetworkStore.getState();
      if (currentStore.shouldStopTraining) {
        // Sync model state one final time before stopping
        await restoreFrozenValues(model);
        await syncModelToStore(model);

        store.addTrainingLog({
          epoch: startEpoch + epoch,
          loss: store.currentLoss,
          message: 'Training stopped by user',
        });
        break;
      }
      
      // Train for one epoch
      const fitOptions: tf.ModelFitArgs = {
        epochs: 1,
        batchSize: options.batchSize,
        shuffle: true,
        verbose: 0,
      };
      
      // Add validation data if provided
      if (validationTensors) {
        fitOptions.validationData = validationTensors;
      }
      
      // Note: fit expects Tensors when we pass array of Tensors for multi-input
      // Cast to any to bypass typing strictness on tensor arrays vs single tensor
      const history = await model.fit(inputTensors as any, outputTensors as any, fitOptions);

      const loss = Array.isArray(history.history.loss)
        ? history.history.loss[0] as number
        : history.history.loss as number;

      // Extract validation loss if available
      const valLoss = history.history.val_loss && Array.isArray(history.history.val_loss)
        ? history.history.val_loss[0] as number
        : undefined;
      
      // Calculate progress (0-100)
      const progress = ((epoch + 1) / options.epochs) * 100;
      
      // Update store
      const currentEpochNumber = startEpoch + epoch + 1;
      store.setCurrentEpoch(currentEpochNumber);
      store.setCurrentLoss(loss);
      store.setTrainingProgress(progress);
      store.addTrainingLog({
        epoch: currentEpochNumber,
        loss: loss,
        valLoss: valLoss,
      });
      
      // Restore frozen values before syncing (so frozen values don't get updated)
      await restoreFrozenValues(model);

      // Sync model weights/biases to store
      await syncModelToStore(model);

      // Small delay to allow UI updates
      await new Promise(resolve => setTimeout(resolve, 10));
    }
    
    // Evaluate final loss after all epochs complete
    // This gives us the true final loss after all operations (frozen restore, masking, etc.)
    const evaluation = await model.evaluate(inputTensors as any, outputTensors as any, { batchSize: options.batchSize });
    // evaluation is Scalar | Scalar[] - first element is loss (we compiled with loss: 'meanSquaredError')
    const finalLossTensor = Array.isArray(evaluation) ? evaluation[0] : evaluation;
    const finalLoss = await finalLossTensor.array();
    const finalLossValue = Array.isArray(finalLoss) ? finalLoss[0] as number : finalLoss as number;
    
    // Update store with final loss
    store.setCurrentLoss(finalLossValue);
    
    // Clean up evaluation tensor
    finalLossTensor.dispose();
  } finally {
    // Restore console.log
    console.log = originalLog;
    
    // Clean up tensors
    inputTensors.forEach(t => t.dispose());
    outputTensors.forEach(t => t.dispose());
    
    if (validationTensors) {
       validationTensors[0].forEach(t => t.dispose());
       validationTensors[1].forEach(t => t.dispose());
    }
  }
}

/**
 * Validates dataset against network structure
 */
export function validateDataset(
  inputs: (number | number[])[][],
  outputs: (number | number[])[][],
  inputNeuronCount: number,
  outputNeuronCount: number
): { valid: boolean; error?: string } {
  if (inputs.length === 0 || outputs.length === 0) {
    return { valid: false, error: 'Dataset cannot be empty' };
  }
  
  if (inputs.length !== outputs.length) {
    return { valid: false, error: 'Input and output arrays must have the same length' };
  }
  
  // Check input dimensions
  for (let i = 0; i < inputs.length; i++) {
    if (inputs[i].length !== inputNeuronCount) {
      return { 
        valid: false, 
        error: `Input ${i} has ${inputs[i].length} values, but network expects ${inputNeuronCount} input neurons` 
      };
    }
  }
  
  // Check output dimensions
  for (let i = 0; i < outputs.length; i++) {
    if (outputs[i].length !== outputNeuronCount) {
      return { 
        valid: false, 
        error: `Output ${i} has ${outputs[i].length} values, but network expects ${outputNeuronCount} output neurons` 
      };
    }
  }
  
  return { valid: true };
}

