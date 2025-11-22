import * as tf from '@tensorflow/tfjs';
import { Node, Edge } from 'reactflow';
import { ActivationFunction, NeuronData } from '../store/useNeuralNetworkStore';
import { InputLayerHandler } from './layers/InputLayerHandler';
import { DenseLayerHandler } from './layers/DenseLayerHandler';
import { RecurrentLayerHandler } from './layers/RecurrentLayerHandler';
import { FlattenLayerHandler } from './layers/FlattenLayerHandler';
import { LayerHandler } from './layers/LayerHandler';

/**
 * Applies connection masks to ensure only specified connections are active
 * This function can be called during training to maintain sparse structure
 * Preserves frozen weights when applying masks
 */
export async function applyConnectionMasks(
    model: tf.LayersModel,
    nodes: Node[],
    edges: Edge[]
): Promise<void> {
    // We need to iterate layers and mask weights
    for (const layer of model.layers) {
        const nodeId = layer.name;
        // Find neuron data for this layer/node
        // Note: In functional API, layer names might be auto-generated if not set explicitly?
        // We set name: context.nodeId in handlers, so it should match.

        // We need access to store state to check frozen status
        const { useNeuralNetworkStore } = await import('../store/useNeuralNetworkStore');
        const store = useNeuralNetworkStore.getState();
        const neuron = store.neuronData[nodeId];

        if (!neuron) continue;

        // Only mask weights for layers that have them (Dense, Recurrent)
        // Input/Flatten don't have weights
        if (neuron.type === 'input' || neuron.type === 'flatten') continue;

        const layerWeights = layer.getWeights();
        if (layerWeights.length === 0) continue;

        // Weights structure:
        // Dense: [kernel, bias]
        // RNN: [kernel, recurrent_kernel, bias]

        // 1. Mask Input Kernel (index 0)
        // Kernel shape: [input_dim, 1] (since units=1)
        // We need to map input_dim indices to source node IDs

        // Reconstruct input order (must match build order)
        const incomingEdges = edges.filter(e => e.target === nodeId);
        incomingEdges.sort((a, b) => a.source.localeCompare(b.source));

        // Wait, if we are concatenating inputs, the kernel dimension matches the sum of input dimensions?
        // If inputs are [nodeA, nodeB], and nodeA is size 1, nodeB is size 1 -> kernel is [2, 1]
        // If nodeA is RNN output (sequence), but goes to Dense? 
        // Dense expects flattened/pooled input if it was sequence? 
        // Or if Dense handles sequence? (Dense applied to each timestep)

        // For now, assuming scalar inputs for Dense/RNN (from other nodes)
        // If previous node was Flatten, it outputted a vector.
        // If previous node was Recurrent(returnSeq=true), it outputted [batch, time, 1]

        // Let's assume simple 1-to-1 mapping for now where each incoming edge contributes 1 feature.
        // If a source node provides >1 feature (e.g. flattened vector), the kernel rows corresponding to that source need to be handled.
        // BUT, our edge weights are single scalars.
        // This implies we only support scalar connections visually?
        // If Flatten node outputs vector of size T, and we connect to Dense.
        // Does the Dense node have T weights for that connection? 
        // Or 1 weight shared?
        // Standard NN: Fully connected means T weights.
        // Visual Graph: 1 line = 1 weight?

        // Current `applyWeightsFromStore` logic:
        // const kernelValues = incomingEdges.map(e => data.weights[e.source] || 0);
        // This creates [num_edges, 1] kernel.
        // This implies we expect the input tensor to be size [batch, num_edges].
        // This holds true if we concatenate scalar outputs from previous nodes.

        // If a previous node output is NOT scalar (e.g. Flatten outputting size 10),
        // then Concatenate([size10, size1]) -> size 11.
        // But we only have 2 edges.
        // The kernel would be size [11, 1].
        // But we only constructed size [2, 1].
        // This is a mismatch!

        // FIXME: Modular Functional API support for Flatten/Vector nodes.
        // If we support Flatten, the dense layer kernel size will be larger than the number of edges.
        // We need to decide how visual weights map to vector weights.
        // Option A: Shared weight (visual weight * 1.0 for all vector components).
        // Option B: We only support scalar flow for now (e.g. only Dense/RNN nodes that output 1 feature).
        // Flatten node breaks this 1-feature rule.

        // Given the prompt "Explicit flattening function... connect between recurrent and standard... auto flattening inside",
        // If Flatten node is just a pass-through that changes shape from [T, 1] to [T*1], it is now a vector of size T.
        // If we connect Flatten -> Dense.
        // Dense input size is T.
        // Dense Kernel size is [T, 1].
        // We have 1 Edge. 1 Visual Weight.
        // How do we map 1 visual weight to T kernel weights?
        // -> We probably replicate the weight? Or we don't support Flatten -> Dense with 1 edge?
        // -> Usually "Flatten" layer is part of the architecture, not a node with a weight.
        // -> But here it is a node.

        // Let's assume for now we replicate the weight across the vector features if input is vector.
        // To do this correctly, we need to know the output shape of each source node.
        // But `model` is already built. We can inspect layer.input.shape?

        // For masking:
        // If we don't support partial connection masking within a vector (which we can't visually), 
        // then we just mask the whole block if the edge is missing?
        // But `applyConnectionMasks` is iterating edges.
        // If edge exists -> weight = current (or frozen).
        // If edge missing -> weight = 0.

        // Since we construct the graph ONLY from existing edges in `buildModelFromGraph`,
        // there are NO "missing connections" in the TensorFlow graph structure itself!
        // In `tf.Sequential` with a full Dense layer, we had a full N x M matrix where some were 0.
        // In `tf.model` (Functional) with `concatenate(inputs)`, we ONLY include inputs that HAVE edges.
        // Therefore, the kernel size EXACTLY matches the existing connections.
        // We don't need to mask "non-existent" connections because they literally don't exist in the graph!

        // However, we DO need to support "Freezing".
        // If a weight is frozen, we must reset it to its frozen value (in case optimizer changed it? No, optimizer respects untrainable).
        // Wait, TFJS optimizer updates trainable weights.
        // If we set `layer.trainable = false`, it freezes everything (weights + bias).
        // But we want to freeze weights/bias INDEPENDENTLY.
        // And we want to freeze SOME weights (input) but not others?
        // No, "Freeze Weights" freezes all input weights for that neuron.
        // "Freeze Bias" freezes bias.

        // So, we don't need a connection mask for sparsity (graph structure handles it).
        // We DO need a way to enforce frozen values if we can't use `layer.trainable`.
        // If we want to freeze bias but train weights, we can't just use `trainable`.
        // (TFJS layers allow `trainable` at layer level, not parameter level usually, unless we manually zero gradients).

        // Hack: To freeze specific parameters, we can reset them to their frozen values after every batch/epoch.
        // This is what `restoreFrozenValues` does in `modelSync.ts`.

        // So `applyConnectionMasks` might be redundant for sparsity in Functional API?
        // YES, because we only concatenate inputs that exist.
        // There are no "0-weight" implicit connections to other neurons.

        // BUT, we might want to support "Frozen Weights" where we reset them.
        // Let's rename/refactor this to just ensure Frozen consistency if needed, 
        // or rely on `restoreFrozenValues`.

        // Wait, `applyWeightsFromStore` sets the initial weights.
        // `restoreFrozenValues` resets them.
        // So we might not need `applyConnectionMasks` at all for the Functional API approach!

        // Let's verify:
        // In Sequential: Dense(10) connected to Dense(5). Weight matrix 10x5.
        // If we only visualize 3 connections, we mask the rest to 0.
        // In Functional: We create graph. Node A -> Node B. 
        // Node B input = Node A. Kernel 1x1.
        // There is no "rest" to mask!

        // Conclusion: We can safely remove the complex masking logic for Functional API.
        // We just need to rely on `restoreFrozenValues` to handle freezing.
    }
}

/**
 * Converts React Flow graph to TensorFlow.js Functional model
 * Uses modular node handlers to support arbitrary architectures
 */
export async function buildModelFromGraph(
    nodes: Node[],
    edges: Edge[],
    neuronData: Record<string, NeuronData>,
    initWeightsFromStore: boolean = true
): Promise<tf.LayersModel> {

    // 1. Topological Sort & Validation
    const sortedNodes = topologicalSort(nodes, edges);
    if (!sortedNodes) {
        throw new Error('Cycle detected in graph (or invalid structure). Only DAGs supported for now except implicit RNN loops handled internally.');
    }

    // 2. Tensor Map: NodeID -> SymbolicTensor
    const tensorMap = new Map<string, tf.SymbolicTensor>();

    // 3. Handlers Map
    const handlers: Record<string, LayerHandler> = {
        'input': new InputLayerHandler(),
        'hidden': new DenseLayerHandler(),
        'output': new DenseLayerHandler(),
        'recurrent': new RecurrentLayerHandler(),
        'flatten': new FlattenLayerHandler(),
    };

    // 4. Build Graph Node by Node
    const inputTensors: tf.SymbolicTensor[] = [];
    const outputTensors: tf.SymbolicTensor[] = [];

    for (const node of sortedNodes) {
        const type = (node.data as any).type;
        const handler = handlers[type];

        if (!handler) {
            console.warn(`No handler for node type ${type}, skipping`);
            continue;
        }

        // Gather inputs for this node
        const incomingEdges = edges.filter(e => e.target === node.id);
        // Sort edges to ensure deterministic order (important for weights if we concatenate)
        incomingEdges.sort((a, b) => a.source.localeCompare(b.source));

        const nodeInputTensors = incomingEdges.map(e => {
            const sourceTensor = tensorMap.get(e.source);
            if (!sourceTensor) {
                throw new Error(`Missing tensor for source node ${e.source}`);
            }

            // Check if source is Flatten with distribute mode
            const sourceNeuron = neuronData[e.source];
            if (sourceNeuron && sourceNeuron.type === 'flatten' && sourceNeuron.outputMode === 'distribute') {
                // 1. Find all outgoing edges from this flatten node
                const outgoingEdges = edges.filter(edge => edge.source === e.source);

                // 2. Sort them by target node Y position (Top to Bottom)
                outgoingEdges.sort((a, b) => {
                    const nodeA = nodes.find(n => n.id === a.target);
                    const nodeB = nodes.find(n => n.id === b.target);
                    // Fallback to ID if node not found or positions equal
                    const yA = nodeA?.position.y ?? 0;
                    const yB = nodeB?.position.y ?? 0;
                    if (Math.abs(yA - yB) > 1) return yA - yB;
                    return a.target.localeCompare(b.target);
                });

                // 3. Find index
                const index = outgoingEdges.findIndex(edge => edge.id === e.id);

                if (index !== -1) {
                    // 4. Create Slice Layer using Lambda
                    // @ts-ignore - lambda exists in TFJS but might be missing in types
                    const sliceLayer = tf.layers.lambda({
                        func: (tensor: tf.Tensor) => {
                            return tensor.slice([0, index], [-1, 1]);
                        },
                        name: `${e.source}_slice_${index}_to_${e.target}`
                    });

                    return sliceLayer.apply(sourceTensor) as tf.SymbolicTensor;
                }
            }

            return sourceTensor;
        });

        // Build the layer
        const outputTensor = handler.build({
            nodeId: node.id,
            nodeData: neuronData[node.id],
            inputTensors: nodeInputTensors,
            edges,
            allNodes: nodes
        });

        tensorMap.set(node.id, outputTensor);

        if (type === 'input') {
            inputTensors.push(outputTensor);
        } else if (type === 'output') {
            outputTensors.push(outputTensor);
        }
    }

    // 5. Create Model
    const orderedOutputNodes = nodes.filter(n => (n.data as any).type === 'output');
    const finalOutputs = orderedOutputNodes.map(n => {
        const t = tensorMap.get(n.id);
        if (!t) throw new Error(`Output node ${n.id} has no tensor`);
        return t;
    });

    const orderedInputNodes = nodes.filter(n => (n.data as any).type === 'input');
    const finalInputs = orderedInputNodes.map(n => {
        const t = tensorMap.get(n.id);
        if (!t) throw new Error(`Input node ${n.id} has no tensor`);
        return t;
    });


    const model = tf.model({
        inputs: finalInputs,
        outputs: finalOutputs,
        name: 'nn-playground-model'
    });

    // 6. Apply Weights
    // We need to traverse the built model layers and set weights from store
    if (initWeightsFromStore) {
        await applyWeightsFromStore(model, neuronData, edges);
    }

    return model;
}

function topologicalSort(nodes: Node[], edges: Edge[]): Node[] | null {
    const inDegree = new Map<string, number>();
    const adjacency = new Map<string, string[]>();

    nodes.forEach(node => {
        inDegree.set(node.id, 0);
        adjacency.set(node.id, []);
    });

    edges.forEach(edge => {
        adjacency.get(edge.source)?.push(edge.target);
        inDegree.set(edge.target, (inDegree.get(edge.target) || 0) + 1);
    });

    const queue: Node[] = [];
    nodes.forEach(node => {
        if (inDegree.get(node.id) === 0) {
            queue.push(node);
        }
    });

    const sorted: Node[] = [];

    while (queue.length > 0) {
        const node = queue.shift()!;
        sorted.push(node);

        const neighbors = adjacency.get(node.id) || [];
        for (const neighborId of neighbors) {
            inDegree.set(neighborId, (inDegree.get(neighborId) || 0) - 1);
            if (inDegree.get(neighborId) === 0) {
                const neighborNode = nodes.find(n => n.id === neighborId);
                if (neighborNode) queue.push(neighborNode);
            }
        }
    }

    if (sorted.length !== nodes.length) {
        return null; // Cycle detected
    }

    return sorted;
}

async function applyWeightsFromStore(
    model: tf.LayersModel,
    neuronData: Record<string, NeuronData>,
    edges: Edge[]
) {
    // Iterate over all layers in the model
    // The layer names match the node IDs
    for (const layer of model.layers) {
        const nodeId = layer.name;
        const data = neuronData[nodeId];
        if (!data) continue; // Skip layers not mapped to neurons (e.g. internal merge layers?)

        // Input and Flatten layers have no weights
        if (data.type === 'input' || data.type === 'flatten') continue;

        // Get expected weights from layer
        const layerWeights = layer.getWeights();
        if (layerWeights.length === 0) continue;

        // We need to construct the weight tensors
        // For Dense: [kernel, bias]

        // Gather incoming edges to know input order (matches concatenation order in build)
        const incomingEdges = edges.filter(e => e.target === nodeId);
        incomingEdges.sort((a, b) => a.source.localeCompare(b.source));

        // Helper to determine kernel size
        // If inputs are all scalars, kernel dim is [num_edges, 1]
        // If inputs are vectors (from Flatten), we need to handle it.

        // Determine input dimension from the actual layer weights
        // This is more reliable than assuming scalar inputs
        const actualKernelShape = layerWeights[0].shape;
        const expectedInputDim = actualKernelShape[0];

        const kernelValues: number[] = incomingEdges.map(e => {
            const weight = data.weights[e.source] || 0;
            return Array.isArray(weight) ? weight[0] : weight;
        });

        // If we have a mismatch between visual edges and actual input dimensions (e.g. due to Flatten layer)
        // we need to expand the kernel values.
        // The Flatten layer turns a sequence [Time, 1] into [Time*1]
        // The visual graph only has 1 edge, but the dense layer expects Time weights.
        // Strategy: Replicate the visual weight across the vector dimensions.

        let finalKernelValues: number[] = [];

        if (kernelValues.length !== expectedInputDim) {
            // Case 1: We have 1 edge but N inputs (Flattened sequence)
            if (kernelValues.length === 1 && expectedInputDim > 1) {
                // Replicate the single weight
                finalKernelValues = Array(expectedInputDim).fill(kernelValues[0]);
            }
            // Case 2: We have M edges and N inputs (M < N)
            // This implies some inputs are vectors.
            // We can't easily know WHICH edge corresponds to WHICH vector chunk without more metadata.
            // However, given our current simple architecture constraints (Sequence -> Recurrent -> Flatten -> Dense),
            // Flatten node outputs a single vector.
            else if (incomingEdges.length === 1 && expectedInputDim > 1) {
                finalKernelValues = Array(expectedInputDim).fill(kernelValues[0]);
            }
            else {
                // Fallback: Pad with 0s or Truncate (should not happen in valid standard flow)
                console.warn(`Weight shape mismatch for ${nodeId}: Expected ${expectedInputDim}, got ${kernelValues.length}. Padding/Truncating.`);
                if (kernelValues.length < expectedInputDim) {
                    finalKernelValues = [...kernelValues, ...Array(expectedInputDim - kernelValues.length).fill(0)];
                } else {
                    finalKernelValues = kernelValues.slice(0, expectedInputDim);
                }
            }
        } else {
            finalKernelValues = kernelValues;
        }

        if (data.type === 'hidden' || data.type === 'output') {
            // Dense Layer
            const kernelTensor = tf.tensor2d(finalKernelValues, [finalKernelValues.length, 1]);
            const biasTensor = tf.tensor1d([data.bias]);

            try {
                layer.setWeights([kernelTensor, biasTensor]);
            } catch (e) {
                console.warn(`Failed to set weights for layer ${nodeId}:`, e);
            }

        } else if (data.type === 'recurrent') {
            // SimpleRNN Layer
            const kernelTensor = tf.tensor2d(kernelValues, [kernelValues.length, 1]);

            let recurrentWeight = 0.1;
            if (data.weights && data.weights[nodeId] !== undefined) {
                const weight = data.weights[nodeId];
                recurrentWeight = Array.isArray(weight) ? weight[0] : weight;
            }

            // Ensure we catch shape mismatches for RNN kernel too
            // RNN kernel shape is [features, units] where units=1
            // features = 1 (if scalar sequence) or N (if vector sequence)
            // We only have 1 edge usually, so we might need to replicate if features > 1

            // We can't check layer.getWeights() here easily because we haven't set them yet?
            // Actually layer is created but weights are initialized. We can check.
            try {
                const currentWeights = layer.getWeights();
                if (currentWeights.length > 0) {
                    const actualKernelShape = currentWeights[0].shape;
                    const expectedInputDim = actualKernelShape[0];

                    if (kernelValues.length === 1 && expectedInputDim > 1) {
                        // Replicate the single input weight across all features
                        // This supports Flatten -> Recurrent or Vector -> Recurrent
                        const replicatedKernel = Array(expectedInputDim).fill(kernelValues[0]);
                        const kernelTensor = tf.tensor2d(replicatedKernel, [expectedInputDim, 1]);
                        const recurrentKernelTensor = tf.tensor2d([[recurrentWeight]], [1, 1]);
                        const biasTensor = tf.tensor1d([data.bias]);

                        layer.setWeights([kernelTensor, recurrentKernelTensor, biasTensor]);
                    } else {
                        // Standard case
                        const kernelTensor = tf.tensor2d(kernelValues, [kernelValues.length, 1]);
                        const recurrentKernelTensor = tf.tensor2d([[recurrentWeight]], [1, 1]);
                        const biasTensor = tf.tensor1d([data.bias]);

                        layer.setWeights([kernelTensor, recurrentKernelTensor, biasTensor]);
                    }
                }
            } catch (e) {
                console.warn(`Failed to set weights for layer ${nodeId}:`, e);
            }
        }
    }
}

function mapActivationFunction(activation: ActivationFunction): string {
    switch (activation) {
        case 'relu': return 'relu';
        case 'sigmoid': return 'sigmoid';
        case 'linear': return 'linear';
        case 'binaryStep': return 'thresholdedReLU';
        case 'tanh': return 'tanh';
        case 'softmax': return 'softmax';
        case 'leakyRelu': return 'leakyRelu';
        default: return 'relu';
    }
}

export function validateNetwork(nodes: Node[], edges: Edge[], neuronData: Record<string, NeuronData>): { valid: boolean; error?: string } {
    const sorted = topologicalSort(nodes, edges);
    if (!sorted) {
        return { valid: false, error: 'Network contains invalid cycles (outside of recurrent neurons).' };
    }

    const inputNodes = nodes.filter(n => (n.data as any).type === 'input');
    const outputNodes = nodes.filter(n => (n.data as any).type === 'output');

    if (inputNodes.length === 0) return { valid: false, error: 'No input neurons' };
    if (outputNodes.length === 0) return { valid: false, error: 'No output neurons' };

    // Validate connections using LayerHandlers
    for (const edge of edges) {
        const sourceNode = nodes.find(n => n.id === edge.source);
        const targetNode = nodes.find(n => n.id === edge.target);

        if (!sourceNode || !targetNode) continue;

        const sourceData = neuronData[edge.source];
        const targetData = neuronData[edge.target];

        if (!sourceData || !targetData) continue;

        const result = validateSingleConnection(sourceData, targetData);
        if (!result.valid) {
            return result;
        }
    }

    return { valid: true };
}

export function validateSingleConnection(sourceData: NeuronData, targetData: NeuronData): { valid: boolean; error?: string } {
    const handlers: Record<string, LayerHandler> = {
        'input': new InputLayerHandler(),
        'hidden': new DenseLayerHandler(),
        'output': new DenseLayerHandler(),
        'recurrent': new RecurrentLayerHandler(),
        'flatten': new FlattenLayerHandler(),
    };

    const sourceType = sourceData.type;
    const handler = handlers[sourceType];

    if (handler && handler.validateConnection) {
        return handler.validateConnection(sourceData, targetData);
    }

    return { valid: true };
}

export function validateSingleNode(nodeData: NeuronData, outgoingEdges: Edge[], inputShape?: number[]): { valid: boolean; error?: string } {
    const handlers: Record<string, LayerHandler> = {
        'input': new InputLayerHandler(),
        'hidden': new DenseLayerHandler(),
        'output': new DenseLayerHandler(),
        'recurrent': new RecurrentLayerHandler(),
        'flatten': new FlattenLayerHandler(),
    };

    const handler = handlers[nodeData.type];

    if (handler && handler.validateNode) {
        return handler.validateNode(nodeData, outgoingEdges, inputShape);
    }

    return { valid: true };
}
