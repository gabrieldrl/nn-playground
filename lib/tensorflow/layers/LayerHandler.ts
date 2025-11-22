import * as tf from '@tensorflow/tfjs';
import { Node, Edge } from 'reactflow';
import { NeuronData } from '../../store/useNeuralNetworkStore';

export interface LayerHandlerContext {
  nodeId: string;
  nodeData: NeuronData;
  inputTensors: tf.SymbolicTensor[]; // Tensors from previous nodes
  edges: Edge[];
  allNodes: Node[];
}

export interface LayerHandler {
  build(context: LayerHandlerContext): tf.SymbolicTensor;
  getWeightNames(): string[]; // Expected weight names for saving/loading
  /**
   * Validates if a connection from this layer (source) to a target layer is valid.
   * @param source Source neuron data (this layer)
   * @param target Target neuron data
   */
  validateConnection?(source: NeuronData, target: NeuronData): { valid: boolean; error?: string };
  validateNode?(nodeData: NeuronData, outgoingEdges: Edge[], inputShape?: number[]): { valid: boolean; error?: string };
}

export abstract class BaseLayerHandler implements LayerHandler {
  abstract build(context: LayerHandlerContext): tf.SymbolicTensor;

  getWeightNames(): string[] {
    return ['kernel', 'bias'];
  }

  validateConnection(source: NeuronData, target: NeuronData): { valid: boolean; error?: string } {
    return { valid: true };
  }

  protected getIncomingEdges(nodeId: string, edges: Edge[]): Edge[] {
    return edges.filter(e => e.target === nodeId);
  }
}

