'use client';

import React from 'react';
import { Settings, X, Lock, Trash2, ArrowDown, ArrowUp, MoreHorizontal } from 'lucide-react';
import { useNeuralNetworkStore, ActivationFunction } from '../lib/store/useNeuralNetworkStore';
import DropdownMenu, { DropdownMenuItem } from './DropdownMenu';
import Button from './Button';
import Input from './Input';
import { ReLUIcon, SigmoidIcon, LinearIcon, BinaryStepIcon, TanhIcon, SoftmaxIcon, LeakyReluIcon } from './ActivationIcons';

export default function NeuronEditor() {
  const { selectedNeuronId, neuronData, nodes, edges, updateNeuronData, clearNeuronConfig, freezeNeuronConfig, setHoveredNeuron } = useNeuralNetworkStore();
  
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

  const handleFreeze = (what: 'bias' | 'weights' | 'all') => {
    freezeNeuronConfig(selectedNeuronId, what);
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
      label: neuron.frozen?.weights ? 'Unfreeze Weights' : 'Freeze Weights',
      onClick: () => handleFreeze('weights'),
      active: neuron.frozen?.weights,
      showCheckmark: true,
    },
    {
      label: (neuron.frozen?.bias && neuron.frozen?.weights) ? 'Unfreeze All' : 'Freeze All',
      onClick: () => handleFreeze('all'),
      active: neuron.frozen?.bias && neuron.frozen?.weights,
      showCheckmark: true,
      separator: true,
      className: 'font-medium',
      icon: <Lock className="w-4 h-4" />,
      destructive: 'blue',
    },
  ];
  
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
      </div>
      
      {!isInputNeuron && (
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
      
      {!isInputNeuron && (
        <div>
          <label className="block text-sm font-medium mb-2 text-black">
            Weights ({Object.keys(neuron.weights).length})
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
                      value={weight}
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
      
          {/* Clear and Freeze Config Buttons - Bottom */}
          {!isInputNeuron && (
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

