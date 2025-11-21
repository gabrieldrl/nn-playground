import * as tf from '@tensorflow/tfjs';
import { BaseLayerHandler, LayerHandlerContext } from './LayerHandler';

export class RecurrentLayerHandler extends BaseLayerHandler {
  build(context: LayerHandlerContext): tf.SymbolicTensor {
    const inputs = context.inputTensors;
    let inputTensor: tf.SymbolicTensor;
    
    if (inputs.length === 0) {
       throw new Error(`Recurrent node ${context.nodeId} has no inputs`);
    } else if (inputs.length === 1) {
      inputTensor = inputs[0];
    } else {
      const concatLayer = tf.layers.concatenate({ axis: -1 });
      inputTensor = concatLayer.apply(inputs) as tf.SymbolicTensor;
    }

    // Recurrent layer (SimpleRNN)
    // units=1 (one neuron)
    // returnSequences defaults to true if not specified, but can be toggled
    const returnSequences = context.nodeData.returnSequences !== false;
    
    const layer = tf.layers.simpleRNN({
      units: 1,
      activation: context.nodeData.activation as any || 'tanh', // RNNs often use tanh/relu
      returnSequences: returnSequences, 
      name: context.nodeId,
      useBias: true
    });

    return layer.apply(inputTensor) as tf.SymbolicTensor;
  }

  getWeightNames(): string[] {
    return ['kernel', 'recurrent_kernel', 'bias'];
  }
}

