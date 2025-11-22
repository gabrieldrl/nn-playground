import * as tf from '@tensorflow/tfjs';
import { BaseLayerHandler, LayerHandlerContext } from './LayerHandler';
import { NeuronData } from '../../store/useNeuralNetworkStore';
import { Edge } from 'reactflow';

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

  validateNode(nodeData: NeuronData, outgoingEdges: Edge[], inputShape?: number[]): { valid: boolean; error?: string } {
    if (nodeData.outputMode === 'distribute') {
      // Check if we have input shape info
      if (!inputShape || inputShape.length === 0) {
        return { valid: true }; // Cannot validate without input shape
      }

      // Calculate expected total elements (flattened size)
      const totalElements = inputShape.reduce((a, b) => a * b, 1);

      // Check if outgoing connections match expected elements
      if (outgoingEdges.length !== totalElements) {
        return {
          valid: false,
          error: `Flatten layer in 'Distribute' mode requires exactly ${totalElements} outgoing connections (currently ${outgoingEdges.length}).`
        };
      }
    }
    return { valid: true };
  }
}

