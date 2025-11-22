import { useEffect } from 'react';
import { useNeuralNetworkStore, ValidationError } from '../lib/store/useNeuralNetworkStore';
import { validateSingleConnection, validateSingleNode } from '../lib/tensorflow/modelBuilder';
import { inferShape } from '../lib/utils/shapeInference';

export function useNetworkValidation() {
    const nodes = useNeuralNetworkStore((state) => state.nodes);
    const edges = useNeuralNetworkStore((state) => state.edges);
    const neuronData = useNeuralNetworkStore((state) => state.neuronData);
    const setValidationErrors = useNeuralNetworkStore((state) => state.setValidationErrors);

    useEffect(() => {
        const errors: ValidationError[] = [];

        // Validate all connections
        edges.forEach((edge) => {
            const sourceData = neuronData[edge.source];
            const targetData = neuronData[edge.target];

            if (sourceData && targetData) {
                const result = validateSingleConnection(sourceData, targetData);
                if (!result.valid && result.error) {
                    errors.push({
                        id: `edge - ${edge.id} `,
                        message: result.error,
                        type: 'error',
                        sourceId: edge.source,
                        targetId: edge.target,
                    });
                }
            }
        });

        // Validate all nodes
        nodes.forEach((node) => {
            const data = neuronData[node.id];
            if (data) {
                // Infer input shape for validation
                const shapeInfo = inferShape(node.id, nodes, edges, neuronData);
                const outgoingEdges = edges.filter(e => e.source === node.id);

                const result = validateSingleNode(data, outgoingEdges, shapeInfo.input);
                if (!result.valid && result.error) {
                    errors.push({
                        id: `node-${node.id}`,
                        message: result.error,
                        type: 'error',
                        sourceId: node.id,
                    });
                }
            }
        });

        // Dead End Validation: Check for nodes not connected to output
        const outputNodes = nodes.filter(n => {
            const data = neuronData[n.id];
            return data && data.type === 'output';
        });

        const connectedToOutput = new Set<string>();
        const queue = [...outputNodes.map(n => n.id)];

        // Initialize with output nodes
        queue.forEach(id => connectedToOutput.add(id));

        // Backward traversal
        while (queue.length > 0) {
            const currentId = queue.shift()!;
            // Find all edges pointing TO this node (target === currentId)
            const incomingEdges = edges.filter(e => e.target === currentId);

            incomingEdges.forEach(edge => {
                if (!connectedToOutput.has(edge.source)) {
                    connectedToOutput.add(edge.source);
                    queue.push(edge.source);
                }
            });
        }

        // Check for disconnected nodes
        nodes.forEach(node => {
            if (!connectedToOutput.has(node.id)) {
                errors.push({
                    id: `dead-end-${node.id}`,
                    message: "Neuron is not connected to the output layer.",
                    type: 'error',
                    sourceId: node.id
                });
            }
        });

        // Update store
        setValidationErrors(errors);
    }, [nodes, edges, neuronData, setValidationErrors]);
}
