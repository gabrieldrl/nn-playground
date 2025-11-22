import { Node, Edge } from 'reactflow';
import { NeuronData } from '../store/useNeuralNetworkStore';

export interface ShapeInfo {
    input: number[];
    output: number[];
    description: string;
}

/**
 * Infer the input and output shapes for a specific neuron by traversing the graph backwards.
 */
export function inferShape(
    targetNodeId: string,
    nodes: Node[],
    edges: Edge[],
    neuronData: Record<string, NeuronData>
): ShapeInfo {

    const targetNode = nodes.find(n => n.id === targetNodeId);
    if (!targetNode) return { input: [], output: [], description: 'Node not found' };

    const neuron = neuronData[targetNodeId];
    if (!neuron) return { input: [], output: [], description: 'Neuron data not found' };

    const type = (targetNode.data as any).type || neuron.type;

    // --- 1. BASE CASE: Input Neuron ---
    if (type === 'input') {
        const isSequence = neuron.isSequence ?? neuron.dataMode === 'sequence';
        const len = neuron.sequenceLength || 1;
        const inputType = neuron.inputType || 'scalar';
        const dim = neuron.featureCount || 1;

        let shape: number[] = [];
        let desc = '';

        if (isSequence) {
            if (inputType === 'vector') {
                shape = [len, dim];
                desc = `Sequence of ${len} steps, each with ${dim} features`;
            } else {
                shape = [len, 1];
                desc = `Sequence of ${len} scalar steps`;
            }
        } else {
            if (inputType === 'vector') {
                shape = [dim];
                desc = `Vector of ${dim} features`;
            } else {
                shape = [1];
                desc = `Single scalar value`;
            }
        }
        return { input: shape, output: shape, description: desc };
    }

    // --- 2. RECURSIVE STEP: Gather Inputs ---
    const incomingEdges = edges.filter(e => e.target === targetNodeId);

    // If no inputs, we can't determine much (except for input layer which is handled above)
    if (incomingEdges.length === 0) {
        // Default fallback
        return { input: [0], output: [1], description: 'No inputs connected' };
    }

    // Recursively get output shapes of all source nodes
    const inputShapes = incomingEdges.map(e => {
        return inferShape(e.source, nodes, edges, neuronData).output;
    });

    // --- 3. COMPUTE SHAPE based on Neuron Type ---

    if (type === 'flatten') {
        // Flatten takes [Time, Features] or [Features] and makes it [Time * Features]
        // If we have multiple inputs, Flatten usually concatenates them first?
        // Current logic in FlattenLayerHandler: Concatenate then Flatten.

        // Calculate total elements in input
        let totalElements = 0;

        inputShapes.forEach(shape => {
            const elements = shape.reduce((a, b) => a * b, 1);
            totalElements += elements;
        });

        const isDistribute = neuron.outputMode === 'distribute';

        return {
            input: inputShapes.length === 1 ? inputShapes[0] : [totalElements], // simplified
            output: isDistribute ? [1] : [totalElements],
            description: isDistribute
                ? `Splits vector of size ${totalElements} into ${totalElements} scalar outputs`
                : `Flattens input into vector of size ${totalElements}`
        };
    }

    if (type === 'recurrent') {
        // Recurrent takes [Time, Features]
        // It usually preserves Time dimension.
        // Output is [Time, Units] (Units=1 in our playground)

        // We need to check if inputs are sequences.
        // Assumption: All inputs must be same length sequences? 
        // Or we broadcast static inputs?

        // Let's find the maximum sequence length from inputs
        let maxSeqLen = 1;
        let totalFeatures = 0;

        inputShapes.forEach(shape => {
            if (shape.length >= 2) {
                // [Time, Feats]
                maxSeqLen = Math.max(maxSeqLen, shape[0]);
                totalFeatures += shape[1];
            } else if (shape.length === 1) {
                // [Feats] (Static) -> Treat as [1, Feats] or broadcast?
                // In our simple RNN, static inputs usually mean 1 feature.
                totalFeatures += shape[0];
            }
        });

        const returnSequences = neuron.returnSequences !== false; // Default to true

        if (returnSequences) {
            return {
                input: [maxSeqLen, totalFeatures],
                output: [maxSeqLen, 1], // Currently hardcoded to 1 unit
                description: `Processes sequence of ${maxSeqLen} steps (total ${totalFeatures} features), returns sequence of ${maxSeqLen} steps`
            };
        } else {
            return {
                input: [maxSeqLen, totalFeatures],
                output: [1], // Scalar output (last step)
                description: `Processes sequence of ${maxSeqLen} steps (total ${totalFeatures} features), returns last step only`
            };
        }
    }

    if (type === 'hidden' || type === 'output') {
        // Dense Node.
        // Output is always [1] (Scalar) in our current design.
        // Input depends on connection.

        // Special Check: Did we come from a "Distribute" Flatten node?
        // The recursive output of Flatten(distribute) returns [1].
        // So inputShapes will be correct ([1]).

        // Special Check: Did we come from a "Broadcast" Flatten node?
        // The recursive output of Flatten(broadcast) returns [N].
        // So inputShapes will be [N].

        let totalInputFeatures = 0;
        inputShapes.forEach(shape => {
            // If shape is [Time, Feats], Dense applies to each timestep?
            // Or does it expect flattened input?
            // Standard Dense expects [Batch, InputDim].
            // If input is sequence [T, F], Dense(1) outputs [T, 1] (Time Distributed)?
            // OR does it fail?

            // In our playground, Dense usually follows Flatten, so input is [N].
            // If Dense follows Recurrent directly? Recurrent outputs [T, 1].
            // If we allow Dense after Recurrent, it acts as TimeDistributed Dense.

            if (shape.length > 0) {
                totalInputFeatures += shape[shape.length - 1]; // Last dim is features
            }
        });

        return {
            input: [totalInputFeatures],
            output: [1],
            description: `Standard dense neuron`
        };
    }

    return { input: [], output: [], description: 'Unknown type' };
}

