'use client';

import React, { useState, useEffect, useMemo } from 'react';
import { Play, Trash2, TestTube, ArrowDown, ArrowUp } from 'lucide-react';
import * as tf from '@tensorflow/tfjs';
import { useNeuralNetworkStore, ActivationFunction } from '../lib/store/useNeuralNetworkStore';
import { runInference } from '../lib/tensorflow/inference';
import { syncStoreToModel } from '../lib/store/modelSync';
import Input from './Input';
import Button from './Button';
import DropdownMenu from './DropdownMenu';
import { MSEIcon, MAEIcon } from './LossFunctionIcons';
import { splitDataset } from '../lib/utils/datasetSplit';

type InferenceLossFunction = 'mse' | 'squaredError' | 'mae';

function calculateLoss(predicted: number[], expected: number[], lossFunction: InferenceLossFunction): number {
  if (predicted.length !== expected.length) return 0;
  
  switch (lossFunction) {
    case 'mse':
      // Mean Squared Error
      const mse = predicted.reduce((sum, p, i) => sum + Math.pow(p - expected[i], 2), 0) / predicted.length;
      return mse;
    case 'squaredError':
      // Sum of Squared Errors (not mean)
      const sse = predicted.reduce((sum, p, i) => sum + Math.pow(p - expected[i], 2), 0);
      return sse;
    case 'mae':
      // Mean Absolute Error
      const mae = predicted.reduce((sum, p, i) => sum + Math.abs(p - expected[i]), 0) / predicted.length;
      return mae;
    default:
      return 0;
  }
}

export default function InferenceTab() {
  const {
    nodes,
    edges,
    model,
    neuronData,
    savedModelWeights,
    inferenceHistory,
    addInferenceHistory,
    clearInferenceHistory,
    inferenceLossFunction,
    setInferenceLossFunction,
    setModel,
    parsedDataset,
    datasetIndices,
    useDatasetSplit,
  } = useNeuralNetworkStore();
  
  const inputNodes = nodes.filter(n => (n.data as any).type === 'input');
  const outputNodes = nodes.filter(n => (n.data as any).type === 'output');

  // Calculate column structure for rendering (similar to DatasetTab)
  const columnStructure = useMemo(() => {
    const structure: {
      header: string;
      nodeId: string;
      nodeIndex: number; // Index in the inputs/outputs array
      subIndex: number; // Index within the array value (or -1 for scalar)
      isInput: boolean;
    }[] = [];

    // Inputs
    inputNodes.forEach((node, idx) => {
      const data = neuronData?.[node.id] || (node.data as any);
      
      const isSequence = data.isSequence ?? data.dataMode === 'sequence';
      const inputType = data.inputType || 'scalar';
      
      const sequenceLength = isSequence ? (data.sequenceLength || 1) : 1;
      const vectorSize = inputType === 'vector' ? (data.featureCount || 1) : 1;

      for (let t = 0; t < sequenceLength; t++) {
        for (let f = 0; f < vectorSize; f++) {
            let header = node.id;
            if (isSequence) header += `[t=${t}]`;
            if (inputType === 'vector') header += `[f=${f}]`;
            
            structure.push({
                header,
                nodeId: node.id,
                nodeIndex: idx,
                subIndex: (sequenceLength === 1 && vectorSize === 1) ? -1 : (t * vectorSize + f),
                isInput: true
            });
        }
      }
    });

    // Outputs - For now assuming scalars for output nodes, or simple mapping
    // In future if outputs become vector/sequences, this loop needs update similar to inputs
    outputNodes.forEach((node, idx) => {
        // Check if output node expects sequence/vector (currently rare in this app, but good for future proofing)
        // Assuming scalar outputs for now to match simple output node definition
        // If we want to support sequence output, we need to know the expected length.
        // Currently output nodes don't have sequence length config usually.
        // But if it follows a returnSequences=true RNN, it implies sequence output.
        // Let's stick to simple scalar outputs for now unless we see data suggesting otherwise.
        
        // Actually, let's check the actual output value if available to infer structure? 
        // No, structure should be static.
        
        structure.push({
            header: node.id,
            nodeId: node.id,
            nodeIndex: idx,
            subIndex: -1,
            isInput: false
        });
    });

    return structure;
  }, [inputNodes, outputNodes, neuronData]);

  // Split structure into inputs and outputs for separate rendering
  const inputColumns = columnStructure.filter(c => c.isInput);
  const outputColumns = columnStructure.filter(c => !c.isInput);

  const [inputs, setInputs] = useState<(number | number[])[]>(Array(inputNodes.length).fill(0));
  const [expectedOutputs, setExpectedOutputs] = useState<(number | number[])[]>(Array(outputNodes.length).fill(0));
  const [outputs, setOutputs] = useState<(number | number[])[] | null>(null);
  
  const [isRunning, setIsRunning] = useState(false);
  const [isRunningTest, setIsRunningTest] = useState(false);
  const [testResult, setTestResult] = useState<{ loss: number; sampleCount: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  
  // Track editing state for inputs and expected outputs
  // Key: `${type}-${colIndex}` where type is 'input' or 'expected'
  const [editingCell, setEditingCell] = useState<{
    type: 'input' | 'expected';
    colIndex: number;
    value: string;
  } | null>(null);

  // Reset when nodes change
  React.useEffect(() => {
    // Only reset if length changed to avoid clearing user input on minor updates
    if (inputs.length !== inputNodes.length) {
        setInputs(inputNodes.map(node => {
             const data = neuronData?.[node.id] || (node.data as any);
             const isSequence = data.isSequence ?? data.dataMode === 'sequence';
             const inputType = data.inputType || 'scalar';
             const len = isSequence ? (data.sequenceLength || 1) : 1;
             const dim = inputType === 'vector' ? (data.featureCount || 1) : 1;
             const size = len * dim;
             return size > 1 ? Array(size).fill(0) : 0;
        }));
    }
    if (expectedOutputs.length !== outputNodes.length) {
        setExpectedOutputs(Array(outputNodes.length).fill(0));
    }
    setOutputs(null);
  }, [inputNodes.length, outputNodes.length]);

  // Try to rebuild model from saved weights when component mounts or savedModelWeights changes
  React.useEffect(() => {
    const rebuildModelIfNeeded = async () => {
      if (!model && savedModelWeights && savedModelWeights.length > 0) {
        try {
          await ensureModelExists();
        } catch (error) {
          console.error('InferenceTab: Failed to auto-rebuild model:', error);
        }
      }
    };

    rebuildModelIfNeeded();
  }, [model, savedModelWeights, nodes, edges, neuronData]);
  
  const ensureModelExists = async (): Promise<tf.LayersModel> => {
    if (model) {
      return model;
    }
    if (savedModelWeights) {
      try {
        const { buildModelFromGraph } = await import('../lib/tensorflow/modelBuilder');
        const rebuiltModel = await buildModelFromGraph(nodes, edges, neuronData);
        rebuiltModel.compile({
          optimizer: 'adam',
          loss: 'meanSquaredError',
        });
        setModel(rebuiltModel as any);
        return rebuiltModel;
      } catch (error) {
        throw new Error(`Failed to rebuild model: ${error instanceof Error ? error.message : String(error)}`);
      }
    }
    throw new Error('Model not trained yet. Please train the model first.');
  };

  const handleCellChange = (type: 'input' | 'expected', colIndex: number, value: string) => {
    setEditingCell({ type, colIndex, value });
  };

  const commitCellChange = () => {
    if (!editingCell) return;
    const { type, colIndex, value } = editingCell;
    const cols = type === 'input' ? inputColumns : outputColumns;
    const colDef = cols[colIndex];
    const targetState = type === 'input' ? inputs : expectedOutputs;
    const setTargetState = type === 'input' ? setInputs : setExpectedOutputs;

    if (!colDef) return;

    const { nodeIndex, subIndex } = colDef;
    const parsedValue = value === '' || value === '-' ? 0 : parseFloat(value);
    const finalValue = isNaN(parsedValue) ? 0 : parsedValue;

    const newState = [...targetState];
    const currentVal = newState[nodeIndex];

    if (subIndex >= 0) {
        // Array value
        let arr = Array.isArray(currentVal) ? [...currentVal] : [];
        // Ensure size
        if (arr.length <= subIndex) {
             // Pad if needed, though initialization should handle this
             const newArr = Array(subIndex + 1).fill(0);
             arr.forEach((v, i) => newArr[i] = v);
             arr = newArr;
        }
        arr[subIndex] = finalValue;
        newState[nodeIndex] = arr;
    } else {
        // Scalar value
        newState[nodeIndex] = finalValue;
    }

    setTargetState(newState);
    setEditingCell(null);
  };

  const getCellValue = (type: 'input' | 'expected' | 'actual', colIndex: number) => {
    const cols = type === 'input' ? inputColumns : outputColumns;
    const colDef = cols[colIndex];
    if (!colDef) return '';

    let source: (number | number[])[] | null = null;
    if (type === 'input') source = inputs;
    else if (type === 'expected') source = expectedOutputs;
    else if (type === 'actual') source = outputs;

    if (!source) return '';

    const { nodeIndex, subIndex } = colDef;
    const val = source[nodeIndex];

    if (subIndex >= 0) {
        if (Array.isArray(val) && val.length > subIndex) {
            return val[subIndex];
        }
        return 0;
    } else {
        // Handle case where val is a single-element array (common from TFJS outputs)
        if (Array.isArray(val) && val.length === 1 && typeof val[0] === 'number') {
            return val[0];
        }
        return typeof val === 'number' ? val : 0;
    }
  };

  const handlePredict = async () => {
    let inferenceModel: tf.LayersModel;
    try {
      inferenceModel = await ensureModelExists();
    } catch (error) {
      setError(error instanceof Error ? error.message : String(error));
      return;
    }
    
    setError(null);
    setIsRunning(true);

    try {
      // Note: We updated runInference to take inputNodes and neuronData
      const result = await runInference(inferenceModel, inputs, inputNodes, neuronData);
      setOutputs(result);
      
      // Calculate loss if possible
      // We need to flatten expected outputs and actual outputs to match structure for simple loss calc
      // Or calculate element-wise.
      // For now, let's use a simplified approach: flatten everything to scalar arrays and compare.
      
      let loss: number | undefined;
      
      // Helper to flatten complex structure
      const flatten = (arr: (number | number[])[]) => {
         const flat: number[] = [];
         arr.forEach(v => {
             if (Array.isArray(v)) flat.push(...v);
             else flat.push(v);
         });
         return flat;
      };
      
      const flatPredicted = flatten(result);
      const flatExpected = flatten(expectedOutputs);
      
      // Only calculate loss if we have some non-zero expected values
      const hasExpected = expectedOutputs.some(v => (Array.isArray(v) ? v.some(x => x !== 0) : v !== 0));

      if (hasExpected && flatPredicted.length === flatExpected.length) {
          loss = calculateLoss(flatPredicted, flatExpected, inferenceLossFunction);
      }
      
      addInferenceHistory({
        type: 'prediction',
        inputs: [...inputs] as any,
        outputs: [...result] as any,
        expectedOutputs: [...expectedOutputs] as any,
        loss: loss,
        lossFunction: inferenceLossFunction,
      });
    } catch (err: any) {
      setError(err.message || 'Prediction failed');
    } finally {
      setIsRunning(false);
    }
  };
  
  const handleRunTest = async () => {
    let inferenceModel: tf.LayersModel;
    try {
      inferenceModel = await ensureModelExists();
    } catch (error) {
      setError(error instanceof Error ? error.message : String(error));
      return;
    }
    
    if (!parsedDataset || !useDatasetSplit || !datasetIndices || datasetIndices.test.length === 0) {
      setError('No test set available. Please configure dataset split.');
      return;
    }
    
    setError(null);
    setIsRunningTest(true);
    setTestResult(null);
    
    try {
      const testSplit = splitDataset(parsedDataset.inputs, parsedDataset.outputs, datasetIndices);
      const testInputs = testSplit.test.inputs as (number | number[])[][];
      const testOutputs = testSplit.test.outputs as (number | number[])[][];
      
      if (testInputs.length === 0) {
        setError('Test set is empty.');
        setIsRunningTest(false);
        return;
      }
      
      // Construct tensors (borrowing logic from trainer/inference)
      const inputTensors: tf.Tensor[] = [];
      const outputTensors: tf.Tensor[] = [];
      const numInputs = inferenceModel.inputs.length;
      const numOutputs = inferenceModel.outputs.length;

      for (let col = 0; col < numInputs; col++) {
          const colData = testInputs.map(row => row[col]);
          const node = inputNodes[col];
          const data = neuronData[node.id] || (node.data as any);
          const isSequence = data.isSequence ?? data.dataMode === 'sequence';
          
          // Check if colData[0] is array
          if (Array.isArray(colData[0])) {
             const tensor = tf.tensor(colData as number[][]);
             if (isSequence && tensor.rank === 2) {
                 inputTensors.push(tensor.expandDims(2));
             } else {
                 inputTensors.push(tensor);
             }
          } else {
             inputTensors.push(tf.tensor2d(colData as number[], [colData.length, 1]));
          }
      }
      
      for (let col = 0; col < numOutputs; col++) {
          const colData = testOutputs.map(row => row[col]);
          // Assuming outputs are scalar for now, or simple logic
           if (Array.isArray(colData[0])) {
              outputTensors.push(tf.tensor(colData as number[][]).expandDims(2));
          } else {
              outputTensors.push(tf.tensor2d(colData as number[], [colData.length, 1]));
          }
      }

      const evaluation = inferenceModel.evaluate(
        inputTensors as any,
        outputTensors as any,
        { batchSize: 32 }
      );
      
      let loss: number;
      if (Array.isArray(evaluation)) {
        loss = (await evaluation[0].array()) as number;
        evaluation.forEach(t => t.dispose());
      } else {
        loss = (await evaluation.array()) as number;
        evaluation.dispose();
      }
      
      inputTensors.forEach(t => t.dispose());
      outputTensors.forEach(t => t.dispose());
      
      setTestResult({ loss, sampleCount: testInputs.length });

      addInferenceHistory({
        type: 'testEvaluation',
        averageLoss: loss,
        sampleCount: testInputs.length,
        lossFunction: inferenceLossFunction,
      });
    } catch (err: any) {
      setError(err.message || 'Test evaluation failed');
    } finally {
      setIsRunningTest(false);
    }
  };
  
  const hasTestSet = useDatasetSplit && datasetIndices && datasetIndices.test.length > 0 && parsedDataset !== null;
  
  if (inputNodes.length === 0) {
    return (
      <div className="p-4 text-center text-black">
        Please create a network with input neurons first.
      </div>
    );
  }
  
  return (
    <div className="p-4 space-y-6">
      <div>
        <h2 className="text-lg font-semibold mb-2 text-black">Inference</h2>
        <div className="text-sm text-black mb-4">
          Enter input values manually to test the network.
        </div>
      </div>
      
      {/* Input Grid */}
      <div>
        <label className="block text-sm font-medium mb-2 text-black">Inputs</label>
        <div className="overflow-x-auto border-2 border-gray-500 bg-white">
            <div className="flex">
                {inputColumns.map((col, idx) => (
                    <div key={idx} className="flex-1 min-w-[80px]">
                        <div className="bg-gray-100 px-3 py-2 border-b-2 border-r-2 border-gray-300 text-xs font-medium text-black last:border-r-0">
                             <span className="border-b border-purple-500 border-b-[1.5px]">
                                <ArrowDown className="w-3 h-3 inline mr-1 text-black align-text-bottom" />
                                {col.header}
                             </span>
                        </div>
                        <div className="p-0 border-r-2 border-gray-200 last:border-r-0">
                            <input
                                type="number"
                                className="w-full px-3 py-2 border-0 text-sm font-mono focus:outline-none focus:bg-blue-50 text-black"
                                value={editingCell?.type === 'input' && editingCell?.colIndex === idx ? editingCell.value : getCellValue('input', idx)}
                                onChange={(e) => handleCellChange('input', idx, e.target.value)}
                                onBlur={commitCellChange}
                                onKeyDown={(e) => { if(e.key === 'Enter') commitCellChange(); }}
                            />
                        </div>
                    </div>
                ))}
            </div>
        </div>
      </div>
      
      {/* Expected Output Grid */}
      <div>
        <label className="block text-sm font-medium mb-2 text-black">Expected Outputs <span className="text-gray-500 font-normal">(Optional)</span></label>
        <div className="overflow-x-auto border-2 border-gray-500 bg-white">
            <div className="flex">
                {outputColumns.map((col, idx) => (
                    <div key={idx} className="flex-1 min-w-[80px]">
                        <div className="bg-gray-100 px-3 py-2 border-b-2 border-r-2 border-gray-300 text-xs font-medium text-black last:border-r-0">
                             <span className="border-b border-blue-500 border-b-[1.5px]">
                                <ArrowUp className="w-3 h-3 inline mr-1 text-black align-text-bottom" />
                                {col.header}
                             </span>
                        </div>
                        <div className="p-0 border-r-2 border-gray-200 last:border-r-0">
                            <input
                                type="number"
                                className="w-full px-3 py-2 border-0 text-sm font-mono focus:outline-none focus:bg-blue-50 text-black"
                                value={editingCell?.type === 'expected' && editingCell?.colIndex === idx ? editingCell.value : getCellValue('expected', idx)}
                                onChange={(e) => handleCellChange('expected', idx, e.target.value)}
                                onBlur={commitCellChange}
                                onKeyDown={(e) => { if(e.key === 'Enter') commitCellChange(); }}
                            />
                        </div>
                    </div>
                ))}
            </div>
        </div>
      </div>

      <div>
        <div className="flex items-center gap-4 mb-4">
            <Button
                onClick={handlePredict}
                disabled={isRunning || isRunningTest || !model}
                variant="green"
                textAlign="center"
                fullWidth={false}
                icon={<Play className="w-4 h-4" />}
            >
                {isRunning ? 'Running...' : 'Run Prediction'}
            </Button>
            
             <div className="flex items-center gap-2">
                <span className="text-sm text-black">Loss Function:</span>
                <DropdownMenu
                    trigger={
                        <button className="text-xs font-medium px-2 py-1 bg-gray-100 hover:bg-gray-200 rounded border border-gray-300 text-black">
                            {inferenceLossFunction === 'mse' ? 'MSE' : inferenceLossFunction === 'mae' ? 'MAE' : 'SE'}
                        </button>
                    }
                    items={[
                        { label: 'Mean Squared Error', onClick: () => setInferenceLossFunction('mse') },
                        { label: 'Mean Absolute Error', onClick: () => setInferenceLossFunction('mae') },
                        { label: 'Squared Error', onClick: () => setInferenceLossFunction('squaredError') },
                    ]}
                />
            </div>
        </div>

        {error && (
            <div className="p-3 mb-4 bg-red-50 border border-red-200 rounded text-sm text-red-800">
            {error}
            </div>
        )}
      </div>
      
      {/* Predicted Output Display */}
      {outputs && (
        <div>
             <h3 className="text-sm font-medium mb-2 text-black">Predicted Output</h3>
             <div className="overflow-x-auto border-2 border-gray-500 bg-white mb-4">
                <div className="flex">
                    {outputColumns.map((col, idx) => (
                        <div key={idx} className="flex-1 min-w-[80px]">
                            <div className="bg-gray-100 px-3 py-2 border-b-2 border-r-2 border-gray-300 text-xs font-medium text-black last:border-r-0">
                                {col.header}
                            </div>
                            <div className="px-3 py-2 border-r-2 border-gray-200 last:border-r-0 text-sm font-mono font-bold text-black">
                                {Number(getCellValue('actual', idx)).toFixed(5)}
                            </div>
                        </div>
                    ))}
                </div>
            </div>
            
            {/* Loss Display */}
             {inferenceHistory.length > 0 && (() => {
                const lastEntry = inferenceHistory[inferenceHistory.length - 1];
                if (lastEntry.type !== 'prediction') return null;
                
                return (
                    <div className="text-sm text-black mt-2">
                        {lastEntry.loss !== undefined ? (
                            <>Loss: <span className="font-mono font-bold">{lastEntry.loss.toFixed(6)}</span></>
                        ) : (
                            <span className="text-gray-500 italic">Cannot calculate loss without expected output</span>
                        )}
                    </div>
                );
             })()}
        </div>
      )}
      
      {/* Test Set Button */}
      {hasTestSet && (
         <div className="pt-4 border-t border-gray-200">
            <Button
                onClick={handleRunTest}
                disabled={isRunning || isRunningTest || !model}
                variant="blue"
                textAlign="center"
                fullWidth={false}
                icon={<TestTube className="w-4 h-4" />}
            >
                {isRunningTest ? 'Evaluating...' : `Evaluate on Test Set (${datasetIndices?.test.length || 0} samples)`}
            </Button>
            
            {testResult && (
                <div className="mt-3 p-3 bg-white border-2 border-gray-500 rounded-none text-sm text-black">
                    Test Loss ({inferenceLossFunction.toUpperCase()}): <span className="font-mono font-bold">{testResult.loss.toFixed(6)}</span>
                </div>
            )}
         </div>
      )}

      {/* History */}
      {inferenceHistory.length > 0 && (
        <div className="pt-4 border-t border-gray-200">
           <div className="flex items-center justify-between mb-2">
            <h3 className="text-sm font-medium text-black">History</h3>
            <button onClick={clearInferenceHistory} className="text-xs text-red-600 hover:underline">Clear</button>
           </div>
           <div className="space-y-2 max-h-60 overflow-y-auto text-xs">
               {inferenceHistory.slice().reverse().map(entry => (
                   <div key={entry.id} className="border-b pb-2">
                       {entry.type === 'prediction' ? (
                           <div>
                               <div className="font-mono text-gray-600 mb-1">
                                   Input: [{entry.inputs.map(v => Array.isArray(v) ? JSON.stringify(v) : v.toFixed(2)).join(', ')}]
                               </div>
                               <div className="font-mono text-black">
                                   Output: [{entry.outputs.map(v => Array.isArray(v) ? JSON.stringify(v) : v.toFixed(2)).join(', ')}]
                               </div>
                           </div>
                       ) : (
                           <div className="text-black font-mono">
                               Test Eval: Loss {entry.averageLoss.toFixed(5)}
                           </div>
                       )}
                   </div>
               ))}
           </div>
        </div>
      )}
    </div>
  );
}