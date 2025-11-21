'use client';

import React, { useState } from 'react';
import { Settings, X, Lock, Trash2, ArrowDown, ArrowUp, MoreHorizontal, ChevronUp, ChevronDown, Share2, List, Hash, Clock } from 'lucide-react';
import { useNeuralNetworkStore, ActivationFunction } from '../lib/store/useNeuralNetworkStore';
import DropdownMenu, { DropdownMenuItem } from './DropdownMenu';
import Button from './Button';
import Input from './Input';
import { ReLUIcon, SigmoidIcon, LinearIcon, BinaryStepIcon, TanhIcon, SoftmaxIcon, LeakyReluIcon } from './ActivationIcons';

import { inferShape } from '../lib/utils/shapeInference';

export default function NeuronEditor() {
  const { selectedNeuronId, neuronData, nodes, edges, updateNeuronData, clearNeuronConfig, freezeNeuronConfig, setHoveredNeuron } = useNeuralNetworkStore();
  const [isMathematicalFlowExpanded, setIsMathematicalFlowExpanded] = useState(false);

  // Calculate dynamic shapes using the robust inference utility
  // Always call hooks at the top level, regardless of whether a neuron is selected
  const shapeInfo = React.useMemo(() => {
     if (!selectedNeuronId || !neuronData[selectedNeuronId]) {
         return { input: [], output: [], description: '' };
     }
     const info = inferShape(selectedNeuronId, nodes, edges, neuronData);
        return {
         input: `[${info.input.join(', ')}]`,
         output: `[${info.output.join(', ')}]`,
         desc: info.description
     };
  }, [selectedNeuronId, nodes, edges, neuronData]);

  if (!selectedNeuronId || !neuronData[selectedNeuronId]) {
    return (
      <div className="p-4 text-black text-center">
        Select a neuron to edit its properties
      </div>
    );
  }

  const neuron = neuronData[selectedNeuronId];
  const node = nodes.find(n => n.id === selectedNeuronId);
  const neuronType = (node?.data as any)?.type || neuron.type;
  const isInputNeuron = neuronType === 'input';
  const isFlattenNeuron = neuronType === 'flatten';
  const isRecurrentNeuron = neuronType === 'recurrent';
  
  const handleActivationChange = (activation: ActivationFunction) => {
    updateNeuronData(selectedNeuronId, { activation });
  };

  const handleBiasChange = (bias: number) => {
    if (neuron.frozen?.bias) return; // Don't allow editing frozen bias
    updateNeuronData(selectedNeuronId, { bias });
  };

  const handleWeightChange = (sourceNeuronId: string, value: number) => {
    if (neuron.frozen?.weights) return; // Don't allow editing frozen weights
    const newWeights = { ...neuron.weights };
    newWeights[sourceNeuronId] = value;
    updateNeuronData(selectedNeuronId, { weights: newWeights });
  };

  const handleClear = (what: 'bias' | 'weights' | 'all') => {
    clearNeuronConfig(selectedNeuronId, what);
  };

  const handleFreeze = (what: 'bias' | 'weights' | 'recurrentWeights' | 'all') => {
    // Call store function - using existing signature for now, but will need to update store if we want explicit recurrent weights support
    // For now we can handle recurrent weights toggle locally if needed or overload 'weights'
    if (what === 'recurrentWeights') {
        // Manually toggle recurrent weights frozen state
        updateNeuronData(selectedNeuronId, {
            frozen: {
                ...neuron.frozen,
                recurrentWeights: !neuron.frozen?.recurrentWeights
            }
        });
        return;
    }
    freezeNeuronConfig(selectedNeuronId, what as 'bias' | 'weights' | 'all');
  };

  const clearMenuItems: DropdownMenuItem[] = [
    {
      label: 'Clear Bias',
      onClick: () => handleClear('bias'),
    },
    {
      label: 'Clear Weights',
      onClick: () => handleClear('weights'),
    },
    {
      label: 'Clear All',
      onClick: () => handleClear('all'),
      separator: true,
      className: 'font-medium',
      icon: <Trash2 className="w-4 h-4" />,
      destructive: 'red',
    },
  ];

  const freezeMenuItems: DropdownMenuItem[] = [
    {
      label: neuron.frozen?.bias ? 'Unfreeze Bias' : 'Freeze Bias',
      onClick: () => handleFreeze('bias'),
      active: neuron.frozen?.bias,
      showCheckmark: true,
    },
    {
      label: neuron.frozen?.weights ? 'Unfreeze Weights (Input)' : 'Freeze Weights (Input)',
      onClick: () => handleFreeze('weights'),
      active: neuron.frozen?.weights,
      showCheckmark: true,
    },
  ];

  // Add Recurrent Weights toggle if applicable
  if (neuronType === 'recurrent') {
    freezeMenuItems.push({
        label: neuron.frozen?.recurrentWeights ? 'Unfreeze Memory' : 'Freeze Memory',
        onClick: () => handleFreeze('recurrentWeights'),
        active: neuron.frozen?.recurrentWeights,
        showCheckmark: true,
    });
  }

  // Add "All" option at the end
  freezeMenuItems.push({
      label: (neuron.frozen?.bias && neuron.frozen?.weights && (neuronType !== 'recurrent' || neuron.frozen?.recurrentWeights)) ? 'Unfreeze All' : 'Freeze All',
      onClick: () => {
          handleFreeze('all');
          if (neuronType === 'recurrent') {
               const allFrozen = neuron.frozen?.bias && neuron.frozen?.weights && neuron.frozen?.recurrentWeights;
               // Toggle based on collective state
               updateNeuronData(selectedNeuronId, {
                frozen: {
                    ...neuron.frozen,
                    recurrentWeights: !allFrozen
                }
            });
          }
      },
      active: neuron.frozen?.bias && neuron.frozen?.weights && (neuronType !== 'recurrent' || neuron.frozen?.recurrentWeights),
      showCheckmark: true,
      separator: true,
      className: 'font-medium',
      icon: <Lock className="w-4 h-4" />,
      destructive: 'blue',
  });
  
  // Calculate dynamic shapes using the robust inference utility
  /* REMOVED: Moved to top level */
  
  return (
    <div className="p-4 space-y-4">
      <div>
        <h2 className="text-lg font-semibold mb-2 text-black">Neuron Properties</h2>
        <div className="text-sm text-black mb-4">
          ID: {neuron.id}
        </div>
        <div className="text-xs text-gray-600 mb-4 capitalize">
          Type: {neuronType}
        </div>
        
        {/* Shape Information */}
        <div className="mb-4 p-2 bg-gray-50 border border-gray-200 rounded text-xs font-mono space-y-1">
            <div className="flex justify-between">
                <span className="text-gray-600">Input Shape:</span>
                <span className="text-black font-semibold">{shapeInfo.input}</span>
            </div>
            <div className="flex justify-between">
                <span className="text-gray-600">Output Shape:</span>
                <span className="text-black font-semibold">{shapeInfo.output}</span>
            </div>
            <div className="pt-1 text-gray-500 border-t border-gray-200 mt-1 italic">
                {shapeInfo.desc}
            </div>
        </div>
      </div>
      
      {/* Input Neuron Options */}
      {isInputNeuron && (
        <div className="space-y-4 mb-4">
            {/* Input Type Toggle */}
            <div>
                 <label className="block text-sm font-medium mb-2 text-black">Input Type</label>
                 <div className="grid grid-cols-2 gap-2">
                    <button
                        onClick={() => updateNeuronData(selectedNeuronId, { inputType: 'scalar', featureCount: 1 })}
                        className={`px-3 py-2 border-2 text-xs font-medium flex flex-col items-center gap-1 ${
                            (neuron.inputType || 'scalar') === 'scalar'
                            ? 'border-black bg-black text-white' 
                            : 'border-gray-300 bg-white text-black hover:bg-gray-50'
                        }`}
                    >
                        <Hash className="w-4 h-4" />
                        Scalar
                    </button>
                    <button
                        onClick={() => updateNeuronData(selectedNeuronId, { inputType: 'vector', featureCount: Math.max(2, neuron.featureCount || 2) })}
                        className={`px-3 py-2 border-2 text-xs font-medium flex flex-col items-center gap-1 ${
                            neuron.inputType === 'vector'
                            ? 'border-black bg-black text-white' 
                            : 'border-gray-300 bg-white text-black hover:bg-gray-50'
                        }`}
                    >
                        <List className="w-4 h-4" />
                        Vector
                    </button>
                 </div>
            </div>

            {/* Vector Dimension Input */}
            {neuron.inputType === 'vector' && (
                <div>
                    <label className="block text-sm font-medium mb-2 text-black">
                        Vector Size (Features)
                    </label>
                    <Input
                        value={neuron.featureCount || 2}
                        onChange={(value) => updateNeuronData(selectedNeuronId, { featureCount: Math.max(1, Math.floor(value)) })}
                        min={1}
                        step="1"
                    />
                    <div className="text-xs text-gray-600 mt-1">
                        Number of features per input sample/step.
                    </div>
                </div>
            )}

            {/* Sequence Toggle */}
            <div>
                 <label className="block text-sm font-medium mb-2 text-black">Data Mode</label>
                 <div className="grid grid-cols-2 gap-2">
                    <button
                        onClick={() => updateNeuronData(selectedNeuronId, { isSequence: false, sequenceLength: 1, dataMode: 'single' })}
                        className={`px-3 py-2 border-2 text-xs font-medium flex flex-col items-center gap-1 ${
                            !neuron.isSequence && neuron.dataMode !== 'sequence'
                            ? 'border-black bg-black text-white' 
                            : 'border-gray-300 bg-white text-black hover:bg-gray-50'
                        }`}
                    >
                        <Hash className="w-4 h-4" />
                        Single Item
                    </button>
                    <button
                        onClick={() => updateNeuronData(selectedNeuronId, { isSequence: true, sequenceLength: Math.max(2, neuron.sequenceLength || 3), dataMode: 'sequence' })}
                        className={`px-3 py-2 border-2 text-xs font-medium flex flex-col items-center gap-1 ${
                            neuron.isSequence || neuron.dataMode === 'sequence'
                            ? 'border-black bg-black text-white' 
                            : 'border-gray-300 bg-white text-black hover:bg-gray-50'
                        }`}
                    >
                        <Clock className="w-4 h-4" />
                        Time Sequence
                    </button>
                 </div>
            </div>

            {/* Sequence Length Input */}
            {(neuron.isSequence || neuron.dataMode === 'sequence') && (
                <div>
                    <label className="block text-sm font-medium mb-2 text-black">
                        Sequence Length (Time Steps)
                    </label>
                    <Input
                        value={neuron.sequenceLength || 3}
                        onChange={(value) => updateNeuronData(selectedNeuronId, { sequenceLength: Math.max(1, Math.floor(value)) })}
                        min={1}
                        step="1"
                    />
                    <div className="text-xs text-gray-600 mt-1">
                        Number of time steps in each input sample.
                    </div>
                </div>
            )}
        </div>
      )}

      {/* Recurrent Neuron Options */}
      {isRecurrentNeuron && (
        <div className="space-y-4 mb-4">
             <div>
                 <label className="block text-sm font-medium mb-2 text-black">Output Sequence Mode</label>
                 <div className="grid grid-cols-2 gap-2">
                    <button
                        onClick={() => updateNeuronData(selectedNeuronId, { returnSequences: true })}
                        className={`px-3 py-2 border-2 text-xs font-medium flex flex-col items-center gap-1 ${
                            neuron.returnSequences !== false // Default to true
                            ? 'border-black bg-black text-white' 
                            : 'border-gray-300 bg-white text-black hover:bg-gray-50'
                        }`}
                    >
                        <List className="w-4 h-4" />
                        Return Sequence
                    </button>
                    <button
                        onClick={() => updateNeuronData(selectedNeuronId, { returnSequences: false })}
                        className={`px-3 py-2 border-2 text-xs font-medium flex flex-col items-center gap-1 ${
                            neuron.returnSequences === false
                            ? 'border-black bg-black text-white' 
                            : 'border-gray-300 bg-white text-black hover:bg-gray-50'
                        }`}
                    >
                        <Share2 className="w-4 h-4" />
                        Return Last
                    </button>
                 </div>
                 <div className="text-xs text-gray-600 mt-1">
                    {neuron.returnSequences !== false
                        ? "Output the full sequence (all time steps)." 
                        : "Output only the final state (last time step)."}
                 </div>
            </div>
        </div>
      )}

      {/* Flatten Neuron Options */}
      {isFlattenNeuron && (
        <div className="mb-4">
             <label className="block text-sm font-medium mb-2 text-black">Output Mode</label>
             <div className="grid grid-cols-2 gap-2">
                <button
                    onClick={() => updateNeuronData(selectedNeuronId, { outputMode: 'broadcast' })}
                    className={`px-3 py-2 border-2 text-xs font-medium flex flex-col items-center gap-1 ${
                        neuron.outputMode !== 'distribute' 
                        ? 'border-black bg-black text-white' 
                        : 'border-gray-300 bg-white text-black hover:bg-gray-50'
                    }`}
                >
                    <List className="w-4 h-4" />
                    Broadcast (Vector)
                </button>
                <button
                    onClick={() => updateNeuronData(selectedNeuronId, { outputMode: 'distribute' })}
                    className={`px-3 py-2 border-2 text-xs font-medium flex flex-col items-center gap-1 ${
                        neuron.outputMode === 'distribute' 
                        ? 'border-black bg-black text-white' 
                        : 'border-gray-300 bg-white text-black hover:bg-gray-50'
                    }`}
                >
                    <Share2 className="w-4 h-4" />
                    Distribute (Scalar)
                </button>
             </div>
             <div className="text-xs text-gray-600 mt-1">
                {neuron.outputMode === 'distribute' 
                    ? "Splits the vector elements to connected neurons one-by-one." 
                    : "Sends the full vector to all connected neurons."}
             </div>
        </div>
      )}
      
      {/* Mathematical Visualization */}
      {!isInputNeuron && !isFlattenNeuron && !isRecurrentNeuron && (
        <div className="border-2 border-gray-500 bg-white">
          <button
            onClick={() => setIsMathematicalFlowExpanded(!isMathematicalFlowExpanded)}
            className="w-full px-4 py-3 flex items-center justify-between text-sm font-medium text-black hover:bg-gray-50"
          >
            <span>The Maths</span>
            {isMathematicalFlowExpanded ? (
              <ChevronUp className="w-4 h-4" />
            ) : (
              <ChevronDown className="w-4 h-4" />
            )}
          </button>

          {isMathematicalFlowExpanded && (
            <div className="px-4 pb-4 space-y-6">

          {/* Stage 1: Linear Combination */}
          <div className="mb-6">
            <h4 className="text-sm font-medium mb-3 text-black">Linear Combination</h4>
            <div>
              <div className="flex items-center gap-2 mb-2">
                <span className="font-mono text-lg text-black">y =</span>
                {(() => {
                  // Get incoming edges and sort by source ID for consistent display
                  const incomingEdges = edges
                    .filter(e => e.target === selectedNeuronId)
                    .sort((a, b) => a.source.localeCompare(b.source));

                  // Get all weight values for logarithmic scaling
                  const allWeights = Object.values(neuron.weights);
                  const weightMagnitudes = allWeights.map(w => Math.abs(Array.isArray(w) ? w[0] : w)).filter(w => w > 0);
                  const maxWeightMagnitude = weightMagnitudes.length > 0 ? Math.max(...weightMagnitudes) : 1;

                  return incomingEdges.map((edge, index) => {
                    const sourceNeuronId = edge.source;
                    const weight = neuron.weights[sourceNeuronId] ?? 0;
                    const weightMagnitude = Math.abs(Array.isArray(weight) ? weight[0] : weight);

                    // Find source neuron node
                    const sourceNode = nodes.find(n => n.id === sourceNeuronId);
                    const sourceType = (sourceNode?.data as any)?.type || 'hidden';

                    // Get color based on source neuron type
                    const getTypeColor = (type: string) => {
                      switch (type) {
                        case 'input':
                          return 'text-blue-600';
                        case 'hidden':
                          return 'text-purple-600';
                        case 'output':
                          return 'text-green-600';
                        default:
                          return 'text-gray-600';
                      }
                    };

                    // Get border color based on source neuron type
                    const getBorderColor = (type: string) => {
                      switch (type) {
                        case 'input':
                          return 'border-blue-600';
                        case 'hidden':
                          return 'border-purple-600';
                        case 'output':
                          return 'border-green-600';
                        default:
                          return 'border-gray-600';
                      }
                    };

                    // Calculate logarithmic border thickness for weight visualization
                    // Use log scale to handle wide range of weight values
                    const logScale = weightMagnitude > 0 ? Math.log(weightMagnitude + 1) / Math.log(maxWeightMagnitude + 1) : 0;
                    const borderWidth = Math.max(1, Math.min(4, 1 + (logScale * 3))); // 1px to 4px

                    return (
                      <React.Fragment key={sourceNeuronId}>
                        {index > 0 && <span className="text-black">+</span>}
                        <div className="flex items-center gap-1">
                          {/* Weight visualization as square div */}
                          <div
                            className="inline-flex items-center justify-center border-2 border-black bg-white text-xs font-mono p-1"
                            style={{
                              width: '24px',
                              height: '24px',
                              borderWidth: `${borderWidth}px`,
                              borderColor: '#000' // Always black - magnitude shown by thickness
                            }}
                            title={`Weight: ${(Array.isArray(weight) ? weight[0] : weight).toFixed(6)}`}
                          >
                            w
                          </div>
                          {/* Dot product symbol */}
                          <span className="text-black font-mono text-2xl font-bold mx-0">·</span>
                          {/* Colored x variable with outline */}
                          <div
                            className={`inline-flex items-center justify-center font-mono text-sm border-2 ${getBorderColor(sourceType)} bg-white px-1 py-0.5 cursor-pointer hover:bg-gray-50`}
                            onMouseEnter={() => setHoveredNeuron(sourceNeuronId)}
                            onMouseLeave={() => setHoveredNeuron(null)}
                          >
                            x<sub className="text-xs">{sourceNeuronId.slice(-4)}</sub>
                          </div>
                        </div>
                      </React.Fragment>
                    );
                  });
                })()}
                <span className="text-black">+</span>
                <div
                  className="inline-flex items-center justify-center font-mono text-sm border-2 border-gray-600 bg-white px-1 py-0.5"
                  style={{
                    width: '24px',
                    height: '24px'
                  }}
                >
                  b
                </div>
              </div>
              <div className="text-xs text-gray-600">
                Each x variable is colored by the neuron type feeding this neuron.
                Weight magnitude is visualized as border thickness.
              </div>
            </div>
          </div>

          {/* Stage 2: Activation Function */}
          <div>
            <h4 className="text-sm font-medium mb-3 text-black">Activation Function</h4>
            <div>
              <div className="font-mono text-lg text-black mb-2">
                y = {(() => {
                  switch (neuron.activation) {
                    case 'relu':
                      return 'max(0, y)';
                    case 'leakyRelu':
                      return 'max(0.01y, y)';
                    case 'sigmoid':
                      return '1 / (1 + e⁻ʸ)';
                    case 'linear':
                      return 'y';
                    case 'binaryStep':
                      return '0 if y < 0, 1 if y ≥ 0';
                    case 'tanh':
                      return 'tanh(y) = (eʸ - e⁻ʸ) / (eʸ + e⁻ʸ)';
                    case 'softmax':
                      return 'eʸⁱ / Σⱼeʸʲ';
                    default:
                      return 'f(y)';
                  }
                })()}
              </div>
              <div className="text-xs text-gray-600">
                The activation function transforms the linear combination output y into the final neuron output.
              </div>
            </div>
          </div>
            </div>
          )}
        </div>
      )}

      {!isInputNeuron && !isFlattenNeuron && (
        <>
          <div>
            <label className="block text-sm font-medium mb-2 text-black">Activation Function</label>
            <div className="w-full">
              <DropdownMenu
                trigger={
                  <Button
                    variant="gray"
                    textAlign="left"
                    fullWidth={true}
                    icon={
                      neuron.activation === 'relu' ? <ReLUIcon className="w-4 h-4" /> :
                      neuron.activation === 'sigmoid' ? <SigmoidIcon className="w-4 h-4" /> :
                      neuron.activation === 'linear' ? <LinearIcon className="w-4 h-4" /> :
                      neuron.activation === 'binaryStep' ? <BinaryStepIcon className="w-4 h-4" /> :
                      neuron.activation === 'tanh' ? <TanhIcon className="w-4 h-4" /> :
                      neuron.activation === 'softmax' ? <SoftmaxIcon className="w-4 h-4" /> :
                      neuron.activation === 'leakyRelu' ? <LeakyReluIcon className="w-4 h-4" /> :
                      null
                    }
                  >
                    {neuron.activation.charAt(0).toUpperCase() + neuron.activation.slice(1)}
                  </Button>
                }
                  items={[
                    {
                      label: 'ReLU',
                      onClick: () => handleActivationChange('relu'),
                      active: neuron.activation === 'relu',
                      showCheckmark: false,
                      icon: <ReLUIcon className="w-4 h-4" />,
                      description: (
                        <>
                          <div className="font-mono mb-1">f(x) = max(0, x)</div>
                          <div>Rectified Linear Unit. Outputs x if x &gt; 0, otherwise 0. Common default choice for hidden layers.</div>
                        </>
                      ),
                    },
                    {
                      label: 'Leaky ReLU',
                      onClick: () => handleActivationChange('leakyRelu'),
                      active: neuron.activation === 'leakyRelu',
                      showCheckmark: false,
                      icon: <LeakyReluIcon className="w-4 h-4" />,
                      description: (
                        <>
                          <div className="font-mono mb-1">f(x) = max(0.01x, x)</div>
                          <div>Leaky version of ReLU. Allows small negative slope (0.01x) instead of flat 0. Helps prevent dead neurons.</div>
                        </>
                      ),
                    },
                    {
                      label: 'Sigmoid',
                      onClick: () => handleActivationChange('sigmoid'),
                      active: neuron.activation === 'sigmoid',
                      showCheckmark: false,
                      icon: <SigmoidIcon className="w-4 h-4" />,
                      description: (
                        <>
                          <div className="font-mono mb-1">f(x) = 1 / (1 + e⁻ˣ)</div>
                          <div>Squashes output to range (0, 1). Often used for binary classification output layers.</div>
                        </>
                      ),
                    },
                    {
                      label: 'Linear',
                      onClick: () => handleActivationChange('linear'),
                      active: neuron.activation === 'linear',
                      showCheckmark: false,
                      icon: <LinearIcon className="w-4 h-4" />,
                      description: (
                        <>
                          <div className="font-mono mb-1">f(x) = x</div>
                          <div>Identity function. Outputs the input unchanged. Useful for regression output layers.</div>
                        </>
                      ),
                    },
                    {
                      label: 'Binary Step',
                      onClick: () => handleActivationChange('binaryStep'),
                      active: neuron.activation === 'binaryStep',
                      showCheckmark: false,
                      icon: <BinaryStepIcon className="w-4 h-4" />,
                      description: (
                        <>
                          <div className="font-mono mb-1">f(x) = 0 if x &lt; 0, 1 if x ≥ 0</div>
                          <div>Step function. Outputs 0 for negative inputs, 1 for non-negative inputs. Note: uses thresholded ReLU internally which works almost identically.</div>
                        </>
                      ),
                    },
                    {
                      label: 'Tanh',
                      onClick: () => handleActivationChange('tanh'),
                      active: neuron.activation === 'tanh',
                      showCheckmark: false,
                      icon: <TanhIcon className="w-4 h-4" />,
                      description: (
                        <>
                          <div className="font-mono mb-1">f(x) = tanh(x) = (eˣ - e⁻ˣ) / (eˣ + e⁻ˣ)</div>
                          <div>Hyperbolic tangent. Squashes output to range (-1, 1). Zero-centered and often preferred over sigmoid.</div>
                        </>
                      ),
                    },
                    {
                      label: 'Softmax',
                      onClick: () => handleActivationChange('softmax'),
                      active: neuron.activation === 'softmax',
                      showCheckmark: false,
                      icon: <SoftmaxIcon className="w-4 h-4" />,
                      description: (
                        <>
                          <div className="font-mono mb-1">f(xᵢ) = eˣⁱ / Σⱼeˣʲ</div>
                          <div>Converts logits to probabilities that sum to 1. Typically used in output layers for multi-class classification.</div>
                        </>
                      ),
                    },
                  ]}
                position="bottom"
                align="start"
                menuClassName="w-full"
                containerClassName="w-full"
              />
            </div>
          </div>
          
          <div>
            <label className="block text-sm font-medium mb-2 text-black">
              Input Count: {neuron.inputCount}
            </label>
            <div className="text-xs text-black mb-2">
              Number of incoming connections
            </div>
          </div>
          
          <div>
            <label className="block text-sm font-medium mb-2 text-black">
              Bias {neuron.frozen?.bias && <span className="text-blue-600 text-xs">(Frozen)</span>}
            </label>
            <Input
              value={neuron.bias}
              onChange={handleBiasChange}
              disabled={neuron.frozen?.bias}
              step="0.001"
            />
          </div>
        </>
      )}
      
      {!isInputNeuron && !isFlattenNeuron && (
        <div>
          <label className="block text-sm font-medium mb-2 text-black">
            Weights ({Object.keys(neuron.weights).filter(id => id !== selectedNeuronId).length})
            {neuron.frozen?.weights && <span className="text-blue-600 text-xs ml-2">(Frozen)</span>}
          </label>
          <div className="space-y-2 max-h-64 overflow-y-auto">
            {(() => {
              // Get incoming edges and sort by source ID for consistent display
              const incomingEdges = edges
                .filter(e => e.target === selectedNeuronId)
                .sort((a, b) => a.source.localeCompare(b.source));
              
              return incomingEdges.map((edge) => {
                const sourceNeuronId = edge.source;
                const weight = neuron.weights[sourceNeuronId] ?? 0;
                
                // Find the source neuron node to get its type
                const sourceNode = nodes.find(n => n.id === sourceNeuronId);
                const sourceType = (sourceNode?.data as any)?.type || 'hidden';
                
                // Get color and icon based on neuron type
                const getTypeColor = (type: string) => {
                  switch (type) {
                    case 'input':
                      return 'border-blue-500';
                    case 'hidden':
                      return 'border-purple-500';
                    case 'output':
                      return 'border-green-500';
                    default:
                      return 'border-gray-500';
                  }
                };
                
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
                  <div key={sourceNeuronId} className="flex items-center gap-2">
                    <div
                      className={`flex items-center gap-1 px-2 py-1 border-2 ${getTypeColor(sourceType)} bg-white cursor-pointer hover:bg-gray-50`}
                      onMouseEnter={() => setHoveredNeuron(sourceNeuronId)}
                      onMouseLeave={() => setHoveredNeuron(null)}
                    >
                      {getTypeIcon(sourceType)}
                      <span className="text-xs text-black font-mono">
                        {sourceNeuronId}
                      </span>
                    </div>
                    <Input
                      value={Array.isArray(weight) ? weight[0] : weight}
                      onChange={(value) => handleWeightChange(sourceNeuronId, value)}
                      disabled={neuron.frozen?.weights}
                      step="0.001"
                      className="flex-1 text-sm"
                    />
                  </div>
                );
              });
            })()}
          </div>
        </div>
      )}

      {/* Recurrent Weight (Memory) - Specific to Recurrent Neurons */}
      {neuronType === 'recurrent' && (
        <div className="mt-4">
           <label className="block text-sm font-medium mb-2 text-black">
            Memory Weight
            {neuron.frozen?.recurrentWeights && <span className="text-blue-600 text-xs ml-2">(Frozen)</span>}
          </label>
          <div className="flex items-center gap-2">
             <div
                className={`flex items-center gap-1 px-2 py-1 border-2 border-orange-500 bg-white cursor-default`}
              >
                <span className="text-xs text-black font-mono">
                   Self
                </span>
              </div>
              <Input
                value={(() => {
                  const weight = neuron.weights[selectedNeuronId];
                  return weight !== undefined ? (Array.isArray(weight) ? weight[0] : weight) : 0.1;
                })()} // Default to 0.1 if not set
                onChange={(value) => handleWeightChange(selectedNeuronId, value)}
                disabled={neuron.frozen?.recurrentWeights}
                step="0.001"
                className="flex-1 text-sm"
              />
          </div>
           <div className="text-xs text-gray-600 mt-1">
              Controls how much of the previous state is remembered.
           </div>
        </div>
      )}
      
          {/* Clear and Freeze Config Buttons - Bottom */}
          {!isInputNeuron && !isFlattenNeuron && (
            <div className="pt-4 border-t space-y-2">
              {/* Clear Config Button */}
              <div>
                <DropdownMenu
                  trigger={
                    <Button
                      icon={<Settings className="w-4 h-4" />}
                      variant="gray"
                      textAlign="left"
                      fullWidth={false}
                    >
                      Clear Config
                    </Button>
                  }
                  items={clearMenuItems}
                  position="top"
                  align="start"
                />
              </div>

              {/* Freeze Config Button */}
              <div>
                <DropdownMenu
                  trigger={
                    <Button
                      icon={<Lock className="w-4 h-4" />}
                      variant="gray"
                      textAlign="left"
                      fullWidth={false}
                    >
                      Freeze Config
                    </Button>
                  }
                  items={freezeMenuItems}
                  position="top"
                  align="start"
                />
              </div>
            </div>
          )}
    </div>
  );
}

