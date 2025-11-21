import * as tf from '@tensorflow/tfjs';
import { BaseLayerHandler, LayerHandlerContext } from './LayerHandler';

export class InputLayerHandler extends BaseLayerHandler {
  build(context: LayerHandlerContext): tf.SymbolicTensor {
    const { nodeData } = context;
    
    // Determine shape based on new inputType/isSequence properties or legacy dataMode
    // Default to scalar input (shape [1])
    let shape = [1];
    
    const isSequence = nodeData.isSequence ?? nodeData.dataMode === 'sequence';
    const type = nodeData.inputType || 'scalar';
    const dim = nodeData.featureCount || 1;
    const len = nodeData.sequenceLength || 1;

    if (isSequence) {
      // Sequence input: [timesteps, features]
      if (type === 'vector') {
          shape = [len, dim];
      } else {
          shape = [len, 1];
      }
    } else {
       // Static input
       if (type === 'vector') {
           shape = [dim];
       } else {
           shape = [1];
       }
    }
    
    const input = tf.input({
        shape,
        name: context.nodeId
    });
    
    return input;
  }
  
  getWeightNames(): string[] {
    return [];
  }
}

