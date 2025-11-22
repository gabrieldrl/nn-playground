'use client';

import React, { useCallback } from 'react';
import ReactFlow, {
  Node,
  Edge,
  addEdge,
  Background,
  Controls,
  MiniMap,
  Connection,
  NodeTypes,
  ReactFlowProvider,
  NodeChange,
  EdgeChange,
  applyNodeChanges,
  applyEdgeChanges,
  Handle,
  Position,
} from 'reactflow';
import { ArrowDown, ArrowUp, MoreHorizontal, RefreshCw, Minimize2 } from 'lucide-react';
import 'reactflow/dist/style.css';
import { useNeuralNetworkStore } from '../lib/store/useNeuralNetworkStore';
import { useNetworkValidation } from '../hooks/useNetworkValidation';
import ProblemsPanel from './ProblemsPanel';

// Custom neuron node component
const NeuronNode = ({ data, selected }: { data: any; selected?: boolean }) => {
  const hovered = data.hovered;
  const borderWidth = data.borderWidth || '2px';
  const typeColors: Record<string, string> = {
    input: 'border-blue-500',
    hidden: 'border-purple-500',
    output: 'border-green-500',
    recurrent: 'border-orange-500',
    flatten: 'border-gray-500',
  };

  const getIcon = () => {
    switch (data.type) {
      case 'input':
        return <ArrowDown className="w-5 h-5 text-black" />;
      case 'hidden':
        return <MoreHorizontal className="w-5 h-5 text-black" />;
      case 'output':
        return <ArrowUp className="w-5 h-5 text-black" />;
      case 'recurrent':
        return <RefreshCw className="w-5 h-5 text-black" />;
      case 'flatten':
        return <Minimize2 className="w-5 h-5 text-black" />;
      default:
        return <MoreHorizontal className="w-5 h-5 text-black" />;
    }
  };

  return (
    <div
      className={`w-16 h-16 bg-white ${typeColors[data.type] || 'border-gray-500'} ${selected ? 'ring-2 ring-blue-400 ring-offset-2' : ''} ${hovered && !selected ? 'ring-2 ring-black ring-offset-2' : ''} flex items-center justify-center relative`}
      style={{ borderWidth: borderWidth }}
    >
      {/* Input handle (left side) - show for hidden, output, recurrent, and flatten neurons */}
      {(data.type === 'hidden' || data.type === 'output' || data.type === 'recurrent' || data.type === 'flatten') && (
        <Handle
          type="target"
          position={Position.Left}
          className="w-3 h-3 bg-white border-2 border-gray-400"
        />
      )}

      {getIcon()}

      {/* Output handle (right side) - show for input, hidden, recurrent, and flatten neurons */}
      {(data.type === 'input' || data.type === 'hidden' || data.type === 'recurrent' || data.type === 'flatten') && (
        <Handle
          type="source"
          position={Position.Right}
          className="w-3 h-3 bg-white border-2 border-gray-400"
        />
      )}
    </div>
  );
};

const nodeTypes: NodeTypes = {
  neuron: NeuronNode,
};

function NetworkCanvasInner() {
  const {
    nodes: storeNodes,
    edges: storeEdges,
    setNodes,
    setEdges,
    addNode,
    addEdge: addStoreEdge,
    selectNeuron,
    neuronData,
    architectureChanged,
  } = useNeuralNetworkStore();

  // Tooltip state
  const [hoveredNodeId, setHoveredNodeId] = React.useState<string | null>(null);
  const [hoveredEdgeId, setHoveredEdgeId] = React.useState<string | null>(null);
  const [mousePosition, setMousePosition] = React.useState<{ x: number; y: number }>({ x: 0, y: 0 });

  // Handle ReactFlow node changes and sync to store
  const handleNodesChange = useCallback(
    (changes: NodeChange[]) => {
      const updatedNodes = applyNodeChanges(changes, storeNodes);
      setNodes(updatedNodes);
    },
    [storeNodes, setNodes]
  );

  // Handle ReactFlow edge changes and sync to store
  const handleEdgesChange = useCallback(
    (changes: EdgeChange[]) => {
      const updatedEdges = applyEdgeChanges(changes, storeEdges);
      setEdges(updatedEdges);
    },
    [storeEdges, setEdges]
  );

  // Enable network validation
  useNetworkValidation();

  const onConnect = useCallback(
    (params: Connection) => {
      if (!params.source || !params.target) return;
      // Check if edge already exists to prevent duplicates
      const edgeExists = storeEdges.some(
        e => e.source === params.source && e.target === params.target
      );
      if (edgeExists) return;

      // addEdge from ReactFlow creates a new edge with proper ID
      const newEdges = addEdge(params, storeEdges);
      // Update edges in store (setEdges will also update neuron data)
      setEdges(newEdges);
    },
    [storeEdges, setEdges]
  );

  const onNodeClick = useCallback(
    (_event: React.MouseEvent, node: Node) => {
      selectNeuron(node.id);
    },
    [selectNeuron]
  );

  const onNodeMouseEnter = useCallback(
    (_event: React.MouseEvent, node: Node) => {
      setHoveredNodeId(node.id);
    },
    []
  );

  const onNodeMouseLeave = useCallback(() => {
    setHoveredNodeId(null);
  }, []);

  const onEdgeMouseEnter = useCallback(
    (_event: React.MouseEvent, edge: Edge) => {
      setHoveredEdgeId(edge.id);
    },
    []
  );

  const onEdgeMouseLeave = useCallback(() => {
    setHoveredEdgeId(null);
  }, []);

  const onMouseMove = useCallback((event: React.MouseEvent) => {
    setMousePosition({ x: event.clientX, y: event.clientY });
  }, []);

  // Update node selection and hover state
  const selectedNeuronId = useNeuralNetworkStore((state) => state.selectedNeuronId);
  const hoveredNeuronId = useNeuralNetworkStore((state) => state.hoveredNeuronId);

  // Calculate bias values for visual styling
  const nodesWithBiasStyling = React.useMemo(() => {
    // Get all bias values (absolute) for scaling
    const biasValues = Object.values(neuronData)
      .map(n => Math.abs(n.bias))
      .filter(b => b > 0);

    const maxBias = biasValues.length > 0 ? Math.max(...biasValues) : 1;
    const referenceBias = Math.max(maxBias, 1); // Minimum 1 to avoid division by zero

    return storeNodes.map(node => {
      const neuron = neuronData[node.id];
      const bias = neuron ? Math.abs(neuron.bias) : 0;

      // Scale border width from 2px (base) to 4px (100% more = 2px * 2)
      let borderWidth = 2; // Base thickness
      if (bias > 0) {
        const normalized = Math.min(bias / referenceBias, 1); // Cap at 1
        borderWidth = 2 + (normalized * 2); // Scale from 2px to 4px
      }

      return {
        ...node,
        selected: node.id === selectedNeuronId,
        data: {
          ...node.data,
          hovered: node.id === hoveredNeuronId,
          borderWidth: `${borderWidth}px`,
        },
      };
    });
  }, [storeNodes, selectedNeuronId, hoveredNeuronId, neuronData]);

  // Calculate edge weights and normalize them for visual styling
  const edgesWithWeights = React.useMemo(() => {
    // First, get weight value for each edge
    const edgeWeights: Map<string, number> = new Map();

    storeEdges.forEach(edge => {
      const targetNeuron = neuronData[edge.target];
      if (!targetNeuron || !targetNeuron.weights || typeof targetNeuron.weights !== 'object') {
        edgeWeights.set(edge.id, 0);
        return;
      }

      // Look up weight by source neuron ID
      const weight = targetNeuron.weights[edge.source];
      if (weight !== undefined) {
        edgeWeights.set(edge.id, Math.abs(Array.isArray(weight) ? weight[0] : weight)); // Use absolute value for thickness
      } else {
        edgeWeights.set(edge.id, 0);
      }
    });

    // Normalize weights: find min and max, then scale to 1-5px stroke width
    const weightValues = Array.from(edgeWeights.values()).filter(w => w > 0);

    if (weightValues.length === 0) {
      // No weights, return edges with default styling
      return storeEdges.map(edge => ({
        ...edge,
        style: {
          strokeWidth: 1,
          stroke: '#666',
        },
      }));
    }

    const maxWeight = Math.max(...weightValues);

    // Use absolute scaling: map weight magnitude to stroke width
    // We'll use a reference point (maxWeight) and scale proportionally
    // This ensures weights are visually proportional to their actual values
    const referenceWeight = Math.max(maxWeight, 1); // Use max weight as reference, minimum 1

    // Create edges with styled stroke width
    return storeEdges.map(edge => {
      const weight = edgeWeights.get(edge.id) || 0;

      // Scale based on absolute weight value relative to the maximum
      // This gives proportional thickness: larger weights = thicker lines
      let strokeWidth = 1;
      if (weight > 0) {
        // Normalize weight to 0-1 range based on reference, then scale to 1-5px
        const normalized = Math.min(weight / referenceWeight, 1); // Cap at 1
        strokeWidth = 1 + (normalized * 4); // Scale from 1 to 5px
      }

      return {
        ...edge,
        style: {
          strokeWidth: strokeWidth,
          stroke: '#666',
        },
      };
    });
  }, [storeEdges, neuronData]);

  const handleAddNeuron = useCallback(
    (type: 'input' | 'hidden' | 'output' | 'recurrent' | 'flatten') => {
      // Generate 4-digit hex ID
      const hexId = Math.floor(Math.random() * 0x10000).toString(16).padStart(4, '0');
      const id = `${type}-${hexId}`;
      const newNode: Node = {
        id,
        type: 'neuron',
        position: {
          x: Math.random() * 400 + 100,
          y: Math.random() * 400 + 100,
        },
        data: {
          type,
          label: `${type.charAt(0).toUpperCase() + type.slice(1)} Neuron`,
        },
      };
      addNode(newNode);
    },
    [addNode]
  );

  // Calculate total parameters
  const totalParameters = React.useMemo(() => {
    let total = 0;
    Object.values(neuronData).forEach((neuron) => {
      // Input neurons don't have weights or biases
      if (neuron.type !== 'input') {
        // Count weights (one per incoming connection)
        total += Object.keys(neuron.weights).length;
        // Count bias (1 per neuron)
        total += 1;
      }
    });
    return total;
  }, [neuronData]);

  return (
    <div className="w-full h-full flex flex-col">
      <div className="p-2 border-b bg-gray-50 flex items-center justify-between">
        <div className="flex gap-2">
          <button
            onClick={() => handleAddNeuron('input')}
            className="px-3 py-2 bg-white border-2 border-blue-500 text-black text-sm font-medium hover:bg-blue-50 flex items-center gap-2"
          >
            <ArrowDown className="w-4 h-4" />
            Input
          </button>
          <button
            onClick={() => handleAddNeuron('hidden')}
            className="px-3 py-2 bg-white border-2 border-purple-500 text-black text-sm font-medium hover:bg-purple-50 flex items-center gap-2"
          >
            <MoreHorizontal className="w-4 h-4" />
            Hidden
          </button>
          <button
            onClick={() => handleAddNeuron('recurrent')}
            className="px-3 py-2 bg-white border-2 border-orange-500 text-black text-sm font-medium hover:bg-orange-50 flex items-center gap-2"
          >
            <RefreshCw className="w-4 h-4" />
            Recurrent
          </button>
          <button
            onClick={() => handleAddNeuron('flatten')}
            className="px-3 py-2 bg-white border-2 border-gray-500 text-black text-sm font-medium hover:bg-gray-50 flex items-center gap-2"
          >
            <Minimize2 className="w-4 h-4" />
            Flatten
          </button>
          <button
            onClick={() => handleAddNeuron('output')}
            className="px-3 py-2 bg-white border-2 border-green-500 text-black text-sm font-medium hover:bg-green-50 flex items-center gap-2"
          >
            <ArrowUp className="w-4 h-4" />
            Output
          </button>
        </div>

        <div className="flex items-center gap-4">
          {architectureChanged && (
            <div className="px-1 h-6 flex items-center bg-white border-2 border-red-500 text-xs text-black font-medium">
              Model architecture changed. Retrain network to run predictions.
            </div>
          )}

          {totalParameters > 0 && (
            <div className="text-sm font-medium text-black">
              {totalParameters.toLocaleString()} parameter{totalParameters !== 1 ? 's' : ''}
            </div>
          )}
        </div>
      </div>
      <div className="flex-1 relative" onMouseMove={onMouseMove}>
        <ReactFlow
          nodes={nodesWithBiasStyling}
          edges={edgesWithWeights}
          onNodesChange={handleNodesChange}
          onEdgesChange={handleEdgesChange}
          onConnect={onConnect}
          onNodeClick={onNodeClick}
          onNodeMouseEnter={onNodeMouseEnter}
          onNodeMouseLeave={onNodeMouseLeave}
          onEdgeMouseEnter={onEdgeMouseEnter}
          onEdgeMouseLeave={onEdgeMouseLeave}
          nodeTypes={nodeTypes}
          fitView
        >
          <Background />
          <Controls />
          <MiniMap />
        </ReactFlow>

        {/* Node Tooltip */}
        {hoveredNodeId && (() => {
          const node = storeNodes.find(n => n.id === hoveredNodeId);
          if (!node) return null;
          const neuronType = (node.data as any)?.type || 'unknown';
          const neuron = neuronData[hoveredNodeId];
          const bias = neuron?.bias ?? 0;

          // Only show bias for non-input neurons
          const showBias = neuronType !== 'input';

          return (
            <div
              className="fixed bg-white border border-black shadow-lg px-3 py-2 text-sm text-black z-50 pointer-events-none"
              style={{
                left: `${mousePosition.x + 10}px`,
                top: `${mousePosition.y + 10}px`,
              }}
            >
              <div className="font-medium capitalize">{neuronType}</div>
              <div className="text-xs text-gray-600 font-mono">{hoveredNodeId}</div>
              {showBias && (
                <div className="text-xs text-gray-600 font-mono mt-1">
                  Bias: {bias.toFixed(6)}
                </div>
              )}
            </div>
          );
        })()}

        {/* Edge Tooltip */}
        {hoveredEdgeId && (() => {
          const edge = storeEdges.find(e => e.id === hoveredEdgeId);
          if (!edge) return null;

          const sourceNode = storeNodes.find(n => n.id === edge.source);
          const targetNode = storeNodes.find(n => n.id === edge.target);
          const targetNeuron = neuronData[edge.target];

          if (!sourceNode || !targetNode) return null;

          const sourceType = (sourceNode.data as any)?.type || 'unknown';
          const targetType = (targetNode.data as any)?.type || 'unknown';

          // Get weight value
          const rawWeight = targetNeuron?.weights && typeof targetNeuron.weights === 'object'
            ? targetNeuron.weights[edge.source] ?? 0
            : 0;
          const weight = Array.isArray(rawWeight) ? rawWeight[0] : rawWeight;

          const getTypeIcon = (type: string) => {
            switch (type) {
              case 'input':
                return <ArrowDown className="w-3 h-3 text-black" />;
              case 'hidden':
                return <MoreHorizontal className="w-3 h-3 text-black" />;
              case 'output':
                return <ArrowUp className="w-3 h-3 text-black" />;
              default:
                return <MoreHorizontal className="w-3 h-3 text-black" />;
            }
          };

          return (
            <div
              className="fixed bg-white border border-black shadow-lg px-3 py-2 text-sm text-black z-50 pointer-events-none"
              style={{
                left: `${mousePosition.x + 10}px`,
                top: `${mousePosition.y + 10}px`,
              }}
            >
              <div className="flex items-center gap-2">
                <div className="flex items-center gap-1">
                  {getTypeIcon(sourceType)}
                  <span className="text-xs font-mono">{edge.source}</span>
                </div>
                <span className="text-gray-400">→</span>
                <div className="flex items-center gap-1">
                  {getTypeIcon(targetType)}
                  <span className="text-xs font-mono">{edge.target}</span>
                </div>
              </div>
              <div className="text-xs text-gray-600 font-mono mt-1">
                Weight: {weight.toFixed(6)}
              </div>
            </div>
          );
        })()}
        <ProblemsPanel />
      </div>
    </div>
  );
}

export default function NetworkCanvas() {
  return (
    <ReactFlowProvider>
      <NetworkCanvasInner />
    </ReactFlowProvider>
  );
}

