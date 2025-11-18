import * as tf from '@tensorflow/tfjs';
import { useNeuralNetworkStore } from '../store/useNeuralNetworkStore';
import { syncModelToStore, restoreFrozenValues } from '../store/modelSync';
import { applyConnectionMasks } from './modelBuilder';

export type LossFunction = 'meanSquaredError' | 'meanAbsoluteError' | 'binaryCrossentropy';

interface TrainingOptions {
  epochs: number;
  learningRate: number;
  batchSize: number;
  lossFunction: LossFunction;
  optimizer: 'sgd' | 'adam';
  startEpoch?: number; // Starting epoch number for continuation training
  validationData?: {
    inputs: number[][];
    outputs: number[][];
  };
}

/**
 * Trains the TensorFlow.js model with real-time weight/bias updates
 */
export async function trainModel(
  model: tf.Sequential,
  inputs: number[][],
  outputs: number[][],
  options: TrainingOptions,
  onLog?: (message: string) => void
): Promise<void> {
  const store = useNeuralNetworkStore.getState();
  
  // Convert to tensors
  const inputTensor = tf.tensor2d(inputs);
  const outputTensor = tf.tensor2d(outputs);
  
  // Convert validation data to tensors if provided
  let validationInputTensor: tf.Tensor2D | undefined;
  let validationOutputTensor: tf.Tensor2D | undefined;
  if (options.validationData && options.validationData.inputs.length > 0) {
    validationInputTensor = tf.tensor2d(options.validationData.inputs);
    validationOutputTensor = tf.tensor2d(options.validationData.outputs);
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
        await applyConnectionMasks(model, store.nodes, store.edges);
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
      if (validationInputTensor && validationOutputTensor) {
        fitOptions.validationData = [validationInputTensor, validationOutputTensor];
      }
      
      const history = await model.fit(inputTensor, outputTensor, fitOptions);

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

      // Re-apply connection masks to ensure sparse structure is maintained
      // This ensures non-existent connections stay at 0 during training
      await applyConnectionMasks(model, store.nodes, store.edges);

      // Sync model weights/biases to store
      await syncModelToStore(model);

      // Small delay to allow UI updates
      await new Promise(resolve => setTimeout(resolve, 10));
    }
    
    // Evaluate final loss after all epochs complete
    // This gives us the true final loss after all operations (frozen restore, masking, etc.)
    const evaluation = await model.evaluate(inputTensor, outputTensor, { batchSize: options.batchSize });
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
    inputTensor.dispose();
    outputTensor.dispose();
    if (validationInputTensor) {
      validationInputTensor.dispose();
    }
    if (validationOutputTensor) {
      validationOutputTensor.dispose();
    }
  }
}

/**
 * Validates dataset against network structure
 */
export function validateDataset(
  inputs: number[][],
  outputs: number[][],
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

