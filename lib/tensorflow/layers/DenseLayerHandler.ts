import * as tf from '@tensorflow/tfjs';
import { BaseLayerHandler, LayerHandlerContext } from './LayerHandler';

export class DenseLayerHandler extends BaseLayerHandler {
  build(context: LayerHandlerContext): tf.SymbolicTensor {
    // Combine all inputs
    // If multiple inputs, concatenate them first? 
    // Or assumes inputs are already merged into a single tensor from previous layer step?
    
    // In our architecture, we process node-by-node or layer-by-layer.
    // If we process layer-by-layer (grouping nodes), we assume inputs are a single tensor from previous layer.
    // However, to support arbitrary connections, we might need to concatenate specific inputs.
    
    // For simplicity in this modular refactor, let's assume we are building a graph where 
    // inputs might come from different places.
    
    const inputs = context.inputTensors;
    let inputTensor: tf.SymbolicTensor;
    
    if (inputs.length === 0) {
       throw new Error(`Dense node ${context.nodeId} has no inputs`);
    } else if (inputs.length === 1) {
      inputTensor = inputs[0];
    } else {
      // Concatenate multiple inputs
      // Note: tf.layers.concatenate takes an array of SymbolicTensors directly in apply()
      // when using the functional API builder pattern, but here we are using it as a Layer instance.
      // The apply() method signature for layers can be tricky. 
      // For Concatenate layer, apply() expects an array of SymbolicTensors.
      const concatLayer = tf.layers.concatenate({ axis: -1 });
      inputTensor = concatLayer.apply(inputs) as tf.SymbolicTensor;
    }

    // Dense layer for a single neuron is effectively units=1
    // BUT, if we are grouping nodes into layers for performance, this handler might handle a whole layer.
    // The prompt asks for "Node Handler Pattern", implying per-node handling. 
    // However, creating 1 dense layer per neuron is inefficient.
    // But it allows maximum flexibility. Let's stick to 1 neuron = 1 dense layer (units=1) for true arbitrary graph support 
    // strictly matching the visual graph, unless we optimize later.
    
    // tf.layers.dense has no 'leakyRelu' activation string (it throws "Unknown activation"), so Leaky ReLU
    // is a linear dense followed by a LeakyReLU layer. The weights stay on the dense layer named for the node.
    const isLeakyRelu = context.nodeData.activation === 'leakyRelu';

    const layer = tf.layers.dense({
      units: 1,
      activation: (isLeakyRelu ? 'linear' : context.nodeData.activation) as any, // Cast to any to avoid type strictness issues with custom types
      name: context.nodeId,
      useBias: true
    });

    const output = layer.apply(inputTensor) as tf.SymbolicTensor;
    return isLeakyRelu ? (tf.layers.leakyReLU({ alpha: 0.01 }).apply(output) as tf.SymbolicTensor) : output;
  }
}

