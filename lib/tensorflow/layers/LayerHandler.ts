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
}

export abstract class BaseLayerHandler implements LayerHandler {
  abstract build(context: LayerHandlerContext): tf.SymbolicTensor;
  
  getWeightNames(): string[] {
    return ['kernel', 'bias'];
  }

  protected getIncomingEdges(nodeId: string, edges: Edge[]): Edge[] {
    return edges.filter(e => e.target === nodeId);
  }
}

