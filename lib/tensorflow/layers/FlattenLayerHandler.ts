import * as tf from '@tensorflow/tfjs';
import { BaseLayerHandler, LayerHandlerContext } from './LayerHandler';

export class FlattenLayerHandler extends BaseLayerHandler {
  build(context: LayerHandlerContext): tf.SymbolicTensor {
    const inputs = context.inputTensors;
    let inputTensor: tf.SymbolicTensor;
    
    if (inputs.length === 0) {
       throw new Error(`Flatten node ${context.nodeId} has no inputs`);
    } else if (inputs.length === 1) {
      inputTensor = inputs[0];
    } else {
      const concatLayer = tf.layers.concatenate({ axis: -1 });
      inputTensor = concatLayer.apply(inputs) as tf.SymbolicTensor;
    }

    const layer = tf.layers.flatten({
      name: context.nodeId
    });

    return layer.apply(inputTensor) as tf.SymbolicTensor;
  }
  
  getWeightNames(): string[] {
    return [];
  }
}

