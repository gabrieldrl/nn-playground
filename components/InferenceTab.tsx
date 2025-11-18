'use client';

import React, { useState, useEffect } from 'react';
import { Play, Trash2, TestTube } from 'lucide-react';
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
  const [inputs, setInputs] = useState<number[]>(Array(inputNodes.length).fill(0));
  const [expectedOutputs, setExpectedOutputs] = useState<number[]>(Array(outputNodes.length).fill(0));
  const [outputs, setOutputs] = useState<number[] | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [isRunningTest, setIsRunningTest] = useState(false);
  const [testResult, setTestResult] = useState<{ loss: number; sampleCount: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  
  React.useEffect(() => {
    setInputs(Array(inputNodes.length).fill(0));
    setExpectedOutputs(Array(outputNodes.length).fill(0));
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
          // Don't throw here, just log the error
        }
      }
    };

    rebuildModelIfNeeded();
  }, [model, savedModelWeights, nodes, edges, neuronData]); // Include dependencies
  
  const handleInputChange = (index: number, value: number) => {
    const newInputs = [...inputs];
    newInputs[index] = value;
    setInputs(newInputs);
  };
  
  const handleExpectedOutputChange = (index: number, value: number) => {
    const newExpected = [...expectedOutputs];
    newExpected[index] = value;
    setExpectedOutputs(newExpected);
  };
  
  const ensureModelExists = async (): Promise<tf.Sequential> => {
    if (model) {
      return model;
    }

    // Try to rebuild model from saved weights
    if (savedModelWeights) {
      try {
        const { buildModelFromGraph } = await import('../lib/tensorflow/modelBuilder');

        // Transform neuronData to the format expected by buildModelFromGraph
        const activationData: Record<string, { activation: ActivationFunction }> = {};
        Object.keys(neuronData).forEach(nodeId => {
          activationData[nodeId] = { activation: neuronData[nodeId].activation };
        });

        // buildModelFromGraph will automatically load saved weights if they exist
        const rebuiltModel = await buildModelFromGraph(nodes, edges, activationData);

        // Compile the model for inference (needed even though we're not training)
        rebuiltModel.compile({
          optimizer: 'adam', // Optimizer doesn't matter for inference
          loss: 'meanSquaredError', // Loss function doesn't matter for inference
        });

        setModel(rebuiltModel);
        return rebuiltModel;
      } catch (error) {
        console.error('InferenceTab: Failed to rebuild model:', error);
        throw new Error(`Failed to rebuild model from saved weights: ${error instanceof Error ? error.message : String(error)}`);
      }
    }

    throw new Error('Model not trained yet. Please train the model first.');
  };

  const handlePredict = async () => {
    let inferenceModel: tf.Sequential;
    try {
      inferenceModel = await ensureModelExists();
    } catch (error) {
      setError(error instanceof Error ? error.message : String(error));
      return;
    }
    
    if (inputs.length !== inputNodes.length) {
      setError(`Expected ${inputNodes.length} inputs, got ${inputs.length}`);
      return;
    }
    
    setError(null);
    setIsRunning(true);

    try {
      // Sync store weights/biases to model before inference
      // This ensures manual edits are reflected in predictions
      await syncStoreToModel(inferenceModel);

      const result = await runInference(inferenceModel, inputs);
      setOutputs(result);
      
      // Calculate loss if expected outputs are provided
      let loss: number | undefined;
      const hasExpectedOutputs = expectedOutputs.some((v: number) => v !== 0) || expectedOutputs.length > 0;
      if (hasExpectedOutputs && expectedOutputs.length === result.length) {
        loss = calculateLoss(result, expectedOutputs, inferenceLossFunction);
      }
      
      // Add to history
      addInferenceHistory({
        type: 'prediction',
        inputs: [...inputs],
        outputs: [...result],
        expectedOutputs: hasExpectedOutputs ? [...expectedOutputs] : undefined,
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
    let inferenceModel: tf.Sequential;
    try {
      inferenceModel = await ensureModelExists();
    } catch (error) {
      setError(error instanceof Error ? error.message : String(error));
      return;
    }
    
    if (!parsedDataset) {
      setError('No dataset available. Please define a dataset first.');
      return;
    }
    
    if (!useDatasetSplit || !datasetIndices || datasetIndices.test.length === 0) {
      setError('No test set available. Please enable dataset split and ensure test set is configured.');
      return;
    }
    
    setError(null);
    setIsRunningTest(true);
    setTestResult(null);
    
    try {
      // Sync store weights/biases to model before inference
      await syncStoreToModel(inferenceModel);
      
      // Get test set data
      const testSplit = splitDataset(parsedDataset.inputs, parsedDataset.outputs, datasetIndices);
      const testInputs = testSplit.test.inputs;
      const testOutputs = testSplit.test.outputs;
      
      if (testInputs.length === 0) {
        setError('Test set is empty.');
        setIsRunningTest(false);
        return;
      }
      
      // Run inference on all test samples and calculate losses
      const losses: number[] = [];
      
      for (let i = 0; i < testInputs.length; i++) {
        const predicted = await runInference(inferenceModel, testInputs[i]);
        const expected = testOutputs[i];
        
        if (predicted.length === expected.length) {
          const loss = calculateLoss(predicted, expected, inferenceLossFunction);
          losses.push(loss);
        }
      }
      
      // Calculate average loss
      const averageLoss = losses.reduce((sum, loss) => sum + loss, 0) / losses.length;
      
      setTestResult({
        loss: averageLoss,
        sampleCount: testInputs.length,
      });

      // Add to history
      addInferenceHistory({
        type: 'testEvaluation',
        averageLoss: averageLoss,
        sampleCount: testInputs.length,
        lossFunction: inferenceLossFunction,
        individualLosses: losses,
      });
    } catch (err: any) {
      setError(err.message || 'Test evaluation failed');
    } finally {
      setIsRunningTest(false);
    }
  };
  
  // Check if test set is available
  const hasTestSet = useDatasetSplit && datasetIndices && datasetIndices.test.length > 0 && parsedDataset !== null;
  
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
      
      <div>
        <label className="block text-sm font-medium mb-2 text-black">Expected Outputs (Optional, for loss calculation)</label>
        <div className="space-y-2">
          {outputNodes.map((node, index) => (
            <div key={node.id}>
              <label className="block text-xs text-black mb-1">
                Expected Output {index + 1}:
              </label>
              <Input
                value={expectedOutputs[index]}
                onChange={(value) => handleExpectedOutputChange(index, value)}
                step="0.001"
              />
            </div>
          ))}
        </div>
      </div>
      
      <div>
        <label className="block text-sm font-medium mb-2 text-black">Loss Function</label>
        <DropdownMenu
          trigger={
            <Button
              variant="gray"
              textAlign="left"
              fullWidth={true}
              icon={
                inferenceLossFunction === 'mse' ? <MSEIcon className="w-4 h-4" /> :
                inferenceLossFunction === 'mae' ? <MAEIcon className="w-4 h-4" /> :
                null
              }
            >
              {inferenceLossFunction === 'mse' ? 'Mean Squared Error (MSE)' :
               inferenceLossFunction === 'squaredError' ? 'Squared Error' :
               'Mean Absolute Error (MAE)'}
            </Button>
          }
          items={[
            {
              label: 'Mean Squared Error (MSE)',
              onClick: () => setInferenceLossFunction('mse'),
              active: inferenceLossFunction === 'mse',
              showCheckmark: false,
              icon: <MSEIcon className="w-8 h-8" />,
              description: 'MSE = (1/n) Σ(yᵢ - ŷᵢ)²',
            },
            {
              label: 'Squared Error',
              onClick: () => setInferenceLossFunction('squaredError'),
              active: inferenceLossFunction === 'squaredError',
              showCheckmark: false,
              description: 'SE = Σ(yᵢ - ŷᵢ)² (sum, not mean)',
            },
            {
              label: 'Mean Absolute Error (MAE)',
              onClick: () => setInferenceLossFunction('mae'),
              active: inferenceLossFunction === 'mae',
              showCheckmark: false,
              icon: <MAEIcon className="w-8 h-8" />,
              description: 'MAE = (1/n) Σ|yᵢ - ŷᵢ|',
            },
          ]}
          position="bottom"
          align="start"
          menuClassName="w-full"
          containerClassName="w-full"
        />
      </div>
      
      {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded text-sm text-red-800">
          {error}
        </div>
      )}
      
      <div className="space-y-2">
        <Button
          onClick={handlePredict}
          disabled={isRunning || isRunningTest || !model}
          variant="green"
          textAlign="center"
          fullWidth={true}
          icon={<Play className="w-4 h-4" />}
        >
          {isRunning ? 'Running...' : 'Run Prediction'}
        </Button>
        
        {hasTestSet && (
          <Button
            onClick={handleRunTest}
            disabled={isRunning || isRunningTest || !model}
            variant="blue"
            textAlign="center"
            fullWidth={true}
            icon={<TestTube className="w-4 h-4" />}
          >
            {isRunningTest ? 'Evaluating...' : `Run Test (${datasetIndices?.test.length || 0})`}
          </Button>
        )}
      </div>
      
      {testResult !== null && (
        <div>
          <h3 className="text-sm font-medium mb-2 text-black">Test Set Evaluation</h3>
          <div className="bg-white border-2 border-gray-500 p-3 space-y-2">
            <div className="text-sm text-black">
              <span className="text-gray-600">Test Loss ({inferenceLossFunction === 'mse' ? 'MSE' : inferenceLossFunction === 'squaredError' ? 'SE' : 'MAE'}):</span>{' '}
              <span className="font-mono font-semibold">{testResult.loss.toFixed(6)}</span>
            </div>
            <div className="text-xs text-gray-600">
              Evaluated on {testResult.sampleCount} test sample{testResult.sampleCount !== 1 ? 's' : ''}
            </div>
          </div>
        </div>
      )}
      
      {outputs !== null && (
        <div>
          <h3 className="text-sm font-medium mb-2 text-black">Output</h3>
          <div className="bg-white border-2 border-gray-500 p-3 space-y-2">
            {outputs.map((output, index) => (
              <div key={index} className="text-sm text-black">
                Output {index + 1}: <span className="font-mono font-semibold">{output.toFixed(6)}</span>
              </div>
            ))}
            {expectedOutputs.some(v => v !== 0) && expectedOutputs.length === outputs.length && (
              <>
                <hr className="border-gray-300" />
                <div className="text-sm text-black">
                  <span className="text-gray-600">
                    {inferenceLossFunction === 'mse' ? 'Mean Squared Error (MSE)' :
                     inferenceLossFunction === 'squaredError' ? 'Squared Error (SE)' :
                     'Mean Absolute Error (MAE)'}:
                  </span>{' '}
                  <span className="font-mono font-semibold">
                    {calculateLoss(outputs, expectedOutputs, inferenceLossFunction).toFixed(6)}
                  </span>
                </div>
              </>
            )}
          </div>
        </div>
      )}
      
      {inferenceHistory.length > 0 && (
        <div>
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-sm font-medium text-black">Inference History</h3>
            <Button
              onClick={clearInferenceHistory}
              variant="red"
              textAlign="center"
              fullWidth={false}
              icon={<Trash2 className="w-4 h-4" />}
            >
              Clear
            </Button>
          </div>
          <div className="bg-white border-2 border-gray-500 p-3 space-y-3 max-h-96 overflow-y-auto">
            {inferenceHistory.slice().reverse().map((entry) => (
              <div key={entry.id} className="border-b border-gray-300 pb-2 last:border-b-0 last:pb-0">
                {entry.type === 'prediction' ? (
                  <>
                    <div className="text-xs text-black font-mono">
                      <span className="text-gray-600">Input:</span> [{entry.inputs.map(v => v.toFixed(3)).join(', ')}]
                      {' → '}
                      <span className="text-gray-600">Output:</span> [{entry.outputs.map(v => v.toFixed(3)).join(', ')}]
                    </div>
                    {entry.loss !== undefined && (
                      <div className="text-xs text-black mt-1">
                        <span className="text-gray-600">Loss ({entry.lossFunction === 'mse' ? 'MSE' : entry.lossFunction === 'squaredError' ? 'SE' : 'MAE'}):</span>{' '}
                        <span className="font-mono font-semibold">{entry.loss.toFixed(6)}</span>
                      </div>
                    )}
                  </>
                ) : entry.type === 'testEvaluation' ? (
                  <>
                    <div className="text-xs text-black font-mono">
                      <span className="text-blue-600 font-semibold">Test Evaluation</span>
                      {' - '}
                      <span className="text-gray-600">Average Loss ({entry.lossFunction === 'mse' ? 'MSE' : entry.lossFunction === 'squaredError' ? 'SE' : 'MAE'}):</span>{' '}
                      <span className="font-mono font-semibold">{entry.averageLoss.toFixed(6)}</span>
                    </div>
                    <div className="text-xs text-gray-600 mt-1">
                      Evaluated on {entry.sampleCount} test sample{entry.sampleCount !== 1 ? 's' : ''}
                    </div>
                  </>
                ) : null}
              </div>
            ))}
          </div>
        </div>
      )}
      
      {!model && (
        <div className="p-3 bg-yellow-50 border border-yellow-200 rounded text-sm text-yellow-800">
          Unable to load model. Please check the Training tab for any issues.
        </div>
      )}
    </div>
  );
}
