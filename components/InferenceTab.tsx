'use client';

import React, { useState } from 'react';
import { Play } from 'lucide-react';
import { useNeuralNetworkStore } from '../lib/store/useNeuralNetworkStore';
import { runInference } from '../lib/tensorflow/inference';
import Input from './Input';
import Button from './Button';

export default function InferenceTab() {
  const {
    nodes,
    model,
  } = useNeuralNetworkStore();
  
  const inputNodes = nodes.filter(n => (n.data as any).type === 'input');
  const [inputs, setInputs] = useState<number[]>(Array(inputNodes.length).fill(0));
  const [outputs, setOutputs] = useState<number[] | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  
  React.useEffect(() => {
    setInputs(Array(inputNodes.length).fill(0));
    setOutputs(null);
  }, [inputNodes.length]);
  
  const handleInputChange = (index: number, value: number) => {
    const newInputs = [...inputs];
    newInputs[index] = value;
    setInputs(newInputs);
  };
  
  const handlePredict = async () => {
    if (!model) {
      setError('Model not trained yet. Please train the model first.');
      return;
    }
    
    if (inputs.length !== inputNodes.length) {
      setError(`Expected ${inputNodes.length} inputs, got ${inputs.length}`);
      return;
    }
    
    setError(null);
    setIsRunning(true);
    
    try {
      const result = await runInference(model, inputs);
      setOutputs(result);
    } catch (err: any) {
      setError(err.message || 'Prediction failed');
    } finally {
      setIsRunning(false);
    }
  };
  
  if (inputNodes.length === 0) {
    return (
      <div className="p-4 text-center text-black">
        Please create a network with input neurons first.
      </div>
    );
  }
  
  return (
    <div className="p-4 space-y-4">
      <div>
        <h2 className="text-lg font-semibold mb-2 text-black">Inference</h2>
        <div className="text-sm text-black mb-4">
          Enter input values and run prediction
        </div>
      </div>
      
      <div>
        <label className="block text-sm font-medium mb-2 text-black">Input Values</label>
        <div className="space-y-2">
          {inputNodes.map((node, index) => (
            <div key={node.id}>
              <label className="block text-xs text-black mb-1">
                Input {index + 1}:
              </label>
              <Input
                value={inputs[index]}
                onChange={(value) => handleInputChange(index, value)}
                step="0.001"
              />
            </div>
          ))}
        </div>
      </div>
      
      {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded text-sm text-red-800">
          {error}
        </div>
      )}
      
      <Button
        onClick={handlePredict}
        disabled={isRunning || !model}
        variant="green"
        textAlign="center"
        fullWidth={true}
        icon={<Play className="w-4 h-4" />}
      >
        {isRunning ? 'Running...' : 'Run Prediction'}
      </Button>
      
      {outputs !== null && (
        <div>
          <h3 className="text-sm font-medium mb-2 text-black">Output</h3>
          <div className="bg-white border-2 border-gray-500 p-3 space-y-2">
            {outputs.map((output, index) => (
              <div key={index} className="text-sm text-black">
                Output {index + 1}: <span className="font-mono font-semibold">{output.toFixed(6)}</span>
              </div>
            ))}
          </div>
        </div>
      )}
      
      {!model && (
        <div className="p-3 bg-yellow-50 border border-yellow-200 rounded text-sm text-yellow-800">
          Model not trained yet. Please train the model in the Training tab first.
        </div>
      )}
    </div>
  );
}

