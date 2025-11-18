'use client';

import React, { useState, useRef, useEffect } from 'react';
import { useNeuralNetworkStore } from '../lib/store/useNeuralNetworkStore';
import { buildModelFromGraph, validateNetwork } from '../lib/tensorflow/modelBuilder';
import { trainModel, validateDataset } from '../lib/tensorflow/trainer';
import { syncModelToStore, restoreFrozenValues, restoreAllWeightsFromStore } from '../lib/store/modelSync';
import { splitDataset } from '../lib/utils/datasetSplit';
import * as tf from '@tensorflow/tfjs';
import { Bot, MoreVertical, ChevronDown, ChevronUp, Square } from 'lucide-react';
import Input from './Input';
import Button from './Button';
import DropdownMenu, { DropdownMenuItem } from './DropdownMenu';
import { MSEIcon, MAEIcon, BinaryCrossentropyIcon, ADAMIcon, SGDIcon } from './LossFunctionIcons';
import Checkbox from './Checkbox';
import LossChart from './LossChart';

export default function TrainingTab() {
  const {
    nodes,
    edges,
    neuronData,
    savedModelWeights,
    parsedDataset,
    datasetSplit,
    datasetIndices,
    useDatasetSplit,
    isTraining,
    setIsTraining,
    shouldStopTraining,
    setShouldStopTraining,
    trainingLogs,
    clearTrainingLogs,
    setModel,
    currentEpoch,
    currentLoss,
    trainingProgress,
    setTrainingProgress,
    addTrainingLog,
    trainingConfig,
    setTrainingConfig,
    autoscrollLogs,
    setAutoscrollLogs,
    calculateDatasetIndices,
    architectureChanged,
    setArchitectureChanged,
  } = useNeuralNetworkStore();
  
  const [error, setError] = useState<string | null>(null);
  const logsEndRef = useRef<HTMLDivElement>(null);
  const [isTrainingStructureExpanded, setIsTrainingStructureExpanded] = useState(false);
  const [randomizeWeightsBeforeTraining, setRandomizeWeightsBeforeTraining] = useState(false);
  
  // Auto-scroll to bottom when logs update and autoscroll is enabled
  useEffect(() => {
    if (autoscrollLogs && logsEndRef.current) {
      logsEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [trainingLogs, autoscrollLogs]);
  
  const handleEpochsChange = (value: number) => {
    setTrainingConfig({
      ...trainingConfig,
      epochs: Math.max(1, Math.floor(value)),
    });
  };
  
  const handleLearningRateChange = (value: number) => {
    setTrainingConfig({
      ...trainingConfig,
      learningRate: Math.max(0.0001, value),
    });
  };
  
  const handleBatchSizeChange = (value: number) => {
    setTrainingConfig({
      ...trainingConfig,
      batchSize: Math.max(1, Math.floor(value)),
    });
  };
  
  const handleLossFunctionChange = (lossFunction: 'meanSquaredError' | 'meanAbsoluteError' | 'binaryCrossentropy') => {
    setTrainingConfig({
      ...trainingConfig,
      lossFunction,
    });
  };
  
  const handleOptimizerChange = (optimizer: 'sgd' | 'adam') => {
    setTrainingConfig({
      ...trainingConfig,
      optimizer,
    });
  };
  
  const inputNodes = nodes.filter(n => (n.data as any).type === 'input');
  const outputNodes = nodes.filter(n => (n.data as any).type === 'output');
  
  const canTrain = nodes.length > 0 && parsedDataset !== null && !isTraining;
  
  const handleStopTraining = () => {
    setShouldStopTraining(true);
  };
  
  const handleTrain = async (continueTraining = false) => {
    setError(null);

    if (!continueTraining) {
      clearTrainingLogs();
    } else {
      // Add log entry for continuation
      addTrainingLog({
        epoch: currentEpoch,
        loss: currentLoss,
        message: '--- New Training Session (Continuing) ---'
      });
    }

    setShouldStopTraining(false); // Reset stop flag when starting new training
    
    // Validate network
    const networkValidation = validateNetwork(nodes, edges);
    if (!networkValidation.valid) {
      setError(networkValidation.error || 'Invalid network structure');
      return;
    }
    
    // Validate dataset
    if (!parsedDataset) {
      setError('Please define a dataset first');
      return;
    }
    
    const datasetValidation = validateDataset(
      parsedDataset.inputs,
      parsedDataset.outputs,
      inputNodes.length,
      outputNodes.length
    );
    
    if (!datasetValidation.valid) {
      setError(datasetValidation.error || 'Invalid dataset');
      return;
    }
    
    try {
      setIsTraining(true);


      // Dispose old model if it exists
      const oldModel = useNeuralNetworkStore.getState().model;
      if (oldModel) {
        oldModel.dispose();
        setModel(null);
      }

      // Reset training state only if not continuing
      if (!continueTraining) {
        useNeuralNetworkStore.getState().setCurrentEpoch(0);
        useNeuralNetworkStore.getState().setCurrentLoss(0);
        setTrainingProgress(0);
        setArchitectureChanged(false); // Clear architecture changed flag when starting training
      }
      
      // Build fresh model from scratch
      const model = await buildModelFromGraph(nodes, edges, neuronData);

      setModel(model);

      // If not randomizing weights, restore current weights from store
      if (!randomizeWeightsBeforeTraining) {
        console.log('Restoring weights from store...');
        await restoreAllWeightsFromStore(model);
        console.log('Weights restored successfully');
        addTrainingLog({ epoch: 0, loss: 0, message: 'Restored current weights (no randomization)' });

        // Skip syncModelToStore since weights are already synced from store to model
        console.log('Skipping model-to-store sync since weights were just restored');

        // Skip restoreFrozenValues since all weights (including frozen) were just restored
        console.log('Skipping frozen values restoration since all weights were restored');
      } else {
        addTrainingLog({ epoch: 0, loss: 0, message: 'Model initialized with random weights' });

        // Sync randomly initialized model weights to store
        console.log('Syncing randomly initialized model to store...');
        await syncModelToStore(model);
        console.log('Model synced to store successfully');

        // Restore frozen values in the model (reads from store and sets them in the model)
        // This ensures frozen weights/biases in the model match what's in the store
        await restoreFrozenValues(model);
      }
      
      addTrainingLog({ epoch: 0, loss: 0, message: 'Model built successfully' });
      
      let trainInputs: number[][];
      let trainOutputs: number[][];
      let validationInputs: number[][] = [];
      let validationOutputs: number[][] = [];
      let testInputs: number[][] = [];
      let testOutputs: number[][] = [];
      
      if (useDatasetSplit) {
        // Ensure dataset indices are calculated
        if (!datasetIndices) {
          calculateDatasetIndices();
          // Get updated state
          const updatedState = useNeuralNetworkStore.getState();
          if (!updatedState.datasetIndices) {
            setError('Failed to calculate dataset indices. Please check your dataset.');
            setIsTraining(false);
            return;
          }
        }
        
        // Use current indices (either existing or newly calculated)
        const indices = datasetIndices || useNeuralNetworkStore.getState().datasetIndices;
        if (!indices) {
          setError('Dataset indices not available. Please check your dataset.');
          setIsTraining(false);
          return;
        }
        
        // Split dataset into train/validation/test using stored indices
        const split = splitDataset(parsedDataset.inputs, parsedDataset.outputs, indices);
        
        // Validate that we have training data
        if (split.train.inputs.length === 0) {
          setError('Training dataset is empty. Please adjust the dataset split.');
          setIsTraining(false);
          return;
        }
        
        trainInputs = split.train.inputs;
        trainOutputs = split.train.outputs;
        validationInputs = split.validation.inputs;
        validationOutputs = split.validation.outputs;
        testInputs = split.test.inputs;
        testOutputs = split.test.outputs;


        addTrainingLog({
          epoch: 0,
          loss: 0,
          message: `Dataset split: ${split.train.inputs.length} training, ${split.validation.inputs.length} validation, ${split.test.inputs.length} test samples`
        });
      } else {
        // Use all data for training
        trainInputs = parsedDataset.inputs;
        trainOutputs = parsedDataset.outputs;
        
        addTrainingLog({
          epoch: 0,
          loss: 0,
          message: `Using all ${trainInputs.length} samples for training`
        });
      }
      
      // Train model
      const optimizerValue = trainingConfig.optimizer;
      await trainModel(
        model,
        trainInputs,
        trainOutputs,
        {
          epochs: trainingConfig.epochs,
          learningRate: trainingConfig.learningRate,
          batchSize: trainingConfig.batchSize,
          lossFunction: trainingConfig.lossFunction,
          startEpoch: continueTraining ? currentEpoch : 0,
          optimizer: optimizerValue,
          validationData: validationInputs.length > 0 ? {
            inputs: validationInputs,
            outputs: validationOutputs,
          } : undefined,
        },
        (message) => {
          const currentState = useNeuralNetworkStore.getState();
          addTrainingLog({ epoch: currentState.currentEpoch, loss: currentState.currentLoss, message });
        }
      );
      
      // Evaluate on test set if available
      if (testInputs.length > 0) {
        const testEvaluation = await model.evaluate(
          tf.tensor2d(testInputs),
          tf.tensor2d(testOutputs),
          { batchSize: trainingConfig.batchSize }
        );
        const testLossTensor = Array.isArray(testEvaluation) ? testEvaluation[0] : testEvaluation;
        const testLoss = await testLossTensor.array();
        const testLossValue = Array.isArray(testLoss) ? testLoss[0] as number : testLoss as number;
        testLossTensor.dispose();
        tf.tensor2d(testInputs).dispose();
        tf.tensor2d(testOutputs).dispose();
        
        addTrainingLog({ 
          epoch: trainingConfig.epochs, 
          loss: testLossValue, 
          message: `Test Loss (Eval): ${testLossValue.toFixed(6)}` 
        });
      }
      
      // Get final loss from store (it's been updated by trainModel after evaluation)
      const finalState = useNeuralNetworkStore.getState();
      const finalEpoch = continueTraining ? finalState.currentEpoch : trainingConfig.epochs;
      addTrainingLog({
        epoch: finalEpoch,
        loss: finalState.currentLoss,
        message: `Training completed - Final Loss (Eval): ${finalState.currentLoss.toFixed(6)}`
      });

      // Save the trained model weights for persistence
      if (model) {
        await finalState.saveModelWeights(model);
        addTrainingLog({
          epoch: finalEpoch,
          loss: finalState.currentLoss,
          message: 'Model weights saved for persistence'
        });
      }
    } catch (err: any) {
      setError(err.message || 'Training failed');
      addTrainingLog({ epoch: currentEpoch, loss: currentLoss, message: `Error: ${err.message}` });
      
      // Dispose model on error to ensure clean state
      const errorModel = useNeuralNetworkStore.getState().model;
      if (errorModel) {
        errorModel.dispose();
        setModel(null);
      }
    } finally {
      setIsTraining(false);
    }
  };

  const handleFlushAndTrain = async () => {
    // Clear saved model weights first
    useNeuralNetworkStore.getState().clearSavedModelWeights();

    // Then proceed with normal training (which will initialize with random weights)
    await handleTrain();
  };

  return (
    <div className="p-4 space-y-4">
      <div>
        <h2 className="text-lg font-semibold mb-2 text-black">Training</h2>
        {!canTrain && (
          <div className="text-sm text-black mb-4">
            {!parsedDataset ? 'Please define a dataset first' : 'Ready to train'}
          </div>
        )}
      </div>
      
      <div className="grid grid-cols-3 gap-4">
        <div>
          <label className="block text-sm font-medium mb-2 text-black">Epochs</label>
          <Input
            value={trainingConfig.epochs}
            onChange={handleEpochsChange}
            disabled={isTraining}
            step="1"
          />
        </div>
        
        <div>
          <label className="block text-sm font-medium mb-2 text-black">Learning Rate</label>
          <Input
            value={trainingConfig.learningRate}
            onChange={handleLearningRateChange}
            disabled={isTraining}
            step="0.001"
          />
        </div>
        
        <div>
          <label className="block text-sm font-medium mb-2 text-black">Batch Size</label>
          <Input
            value={trainingConfig.batchSize}
            onChange={handleBatchSizeChange}
            disabled={isTraining}
            step="1"
          />
        </div>
      </div>
      
      <div>
        <label className="block text-sm font-medium mb-2 text-black">Optimizer</label>
        <DropdownMenu
          trigger={
            <Button
              variant="gray"
              textAlign="left"
              fullWidth={true}
              icon={trainingConfig.optimizer === 'adam' ? <ADAMIcon className="w-4 h-4" /> : <SGDIcon className="w-4 h-4" />}
            >
              {trainingConfig.optimizer === 'adam' ? 'ADAM' : 'SGD'}
            </Button>
          }
          items={[
            {
              label: 'SGD',
              onClick: () => handleOptimizerChange('sgd'),
              active: trainingConfig.optimizer === 'sgd',
              showCheckmark: false,
              icon: <SGDIcon className="w-8 h-8" />,
              description: 'Uses Stochastic Gradient Descent (SGD) with a fixed learning rate.',
            },
            {
              label: 'ADAM',
              onClick: () => handleOptimizerChange('adam'),
              active: trainingConfig.optimizer === 'adam',
              showCheckmark: false,
              icon: <ADAMIcon className="w-8 h-8" />,
              description: 'Adaptive Moment Estimation (ADAM). An adaptive learning rate optimizer that uses momentum to adjust the learning rate for each parameter based on the history of gradients.',
            },
          ]}
          position="bottom"
          align="start"
          menuClassName="w-full"
          containerClassName="w-full"
        />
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
                trainingConfig.lossFunction === 'meanSquaredError' ? <MSEIcon className="w-8 h-8" /> :
                trainingConfig.lossFunction === 'meanAbsoluteError' ? <MAEIcon className="w-8 h-8" /> :
                trainingConfig.lossFunction === 'binaryCrossentropy' ? <BinaryCrossentropyIcon className="w-8 h-8" /> :
                null
              }
            >
              {trainingConfig.lossFunction === 'meanSquaredError' && 'Mean Squared Error (MSE)'}
              {trainingConfig.lossFunction === 'meanAbsoluteError' && 'Mean Absolute Error (MAE)'}
              {trainingConfig.lossFunction === 'binaryCrossentropy' && 'Binary Crossentropy'}
            </Button>
          }
          items={[
            {
              label: 'Mean Squared Error (MSE)',
              onClick: () => handleLossFunctionChange('meanSquaredError'),
              active: trainingConfig.lossFunction === 'meanSquaredError',
              showCheckmark: false,
              icon: <MSEIcon className="w-8 h-8" />,
              description: (
                <>
                  <div className="font-mono mb-1">MSE = (1/n) Σ(yᵢ - ŷᵢ)²</div>
                  <div>Used for regression problems. Penalises large errors more than small ones.</div>
                </>
              ),
            },
            {
              label: 'Mean Absolute Error (MAE)',
              onClick: () => handleLossFunctionChange('meanAbsoluteError'),
              active: trainingConfig.lossFunction === 'meanAbsoluteError',
              showCheckmark: false,
              icon: <MAEIcon className="w-8 h-8" />,
              description: (
                <>
                  <div className="font-mono mb-1">MAE = (1/n) Σ|yᵢ - ŷᵢ|</div>
                  <div>Used for regression problems. Treats all errors equally regardless of magnitude.</div>
                </>
              ),
            },
            {
              label: 'Binary Crossentropy',
              onClick: () => handleLossFunctionChange('binaryCrossentropy'),
              active: trainingConfig.lossFunction === 'binaryCrossentropy',
              showCheckmark: false,
              icon: <BinaryCrossentropyIcon className="w-8 h-8" />,
              description: (
                <>
                  <div className="font-mono mb-1">BCE = -(1/n) Σ[yᵢ·log(ŷᵢ) + (1-yᵢ)·log(1-ŷᵢ)]</div>
                  <div>Used for binary classification problems. Works best with sigmoid activation on output.</div>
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
          
          {/* Training Visualization */}
          {parsedDataset && (
            <div className="border-2 border-gray-500 bg-white">
              <button
                onClick={() => setIsTrainingStructureExpanded(!isTrainingStructureExpanded)}
                className="w-full px-4 py-3 flex items-center justify-between text-sm font-medium text-black hover:bg-gray-50"
              >
                <span>Training Structure</span>
                {isTrainingStructureExpanded ? (
                  <ChevronUp className="w-4 h-4" />
                ) : (
                  <ChevronDown className="w-4 h-4" />
                )}
              </button>
              
              {isTrainingStructureExpanded && (
                <div className="px-4 pb-4">
                  {/* Epoch Visualization */}
                  <div className="space-y-2">
                {/* Epoch 1 */}
                <div className="border-2 border-black p-3">
                  <div className="text-xs font-medium text-black mb-2">Epoch 1</div>
                  <div className="space-y-2">
                    {(() => {
                      const totalSamples = parsedDataset.inputs.length;
                      const batchSize = trainingConfig.batchSize;
                      const numBatches = Math.ceil(totalSamples / batchSize);
                      const batches: number[] = [];
                      
                      for (let i = 0; i < numBatches; i++) {
                        const startIdx = i * batchSize;
                        const endIdx = Math.min(startIdx + batchSize, totalSamples);
                        batches.push(endIdx - startIdx);
                      }
                      
                      return batches.map((batchSampleCount, idx) => (
                        <div
                          key={idx}
                          className="border-2 border-gray-500 p-2 bg-gray-50"
                        >
                          <div className="text-xs text-black">
                            Batch {idx + 1}: {batchSampleCount} sample{batchSampleCount !== 1 ? 's' : ''}
                          </div>
                        </div>
                      ));
                    })()}
                  </div>
                </div>
                
                {/* Vertical dots */}
                {trainingConfig.epochs > 1 && (
                  <div className="flex justify-center py-2">
                    <div className="flex flex-col items-center gap-1">
                      <div className="w-1 h-1 bg-black rounded-full" />
                      <div className="w-1 h-1 bg-black rounded-full" />
                      <div className="w-1 h-1 bg-black rounded-full" />
                    </div>
                  </div>
                )}
                
                {/* Epoch N */}
                {trainingConfig.epochs > 1 && (
                  <div className="border-2 border-black p-3">
                    <div className="text-xs font-medium text-black">Epoch {trainingConfig.epochs}</div>
                  </div>
                )}
                  </div>
                </div>
              )}
            </div>
          )}
          
          {error && (
        <div className="p-3 bg-red-50 border border-red-200 rounded text-sm text-red-800">
          {error}
        </div>
      )}

      {/* Randomize Weights Toggle */}
      <div className="flex items-center justify-end">
        <Checkbox
          checked={randomizeWeightsBeforeTraining}
          onChange={setRandomizeWeightsBeforeTraining}
          label="Randomise (non frozen) weights before training"
        />
      </div>

      <div className="relative">
        {isTraining ? (
          <Button
            onClick={handleStopTraining}
            variant="red"
            textAlign="center"
            fullWidth={true}
            icon={<Square className="w-4 h-4" />}
          >
            Stop Training
          </Button>
        ) : savedModelWeights && savedModelWeights.length > 0 ? (
          <div className="space-y-2">
            <Button
              onClick={() => handleTrain(true)}
              disabled={!canTrain}
              variant="blue"
              textAlign="center"
              fullWidth={true}
              icon={<Bot className="w-4 h-4" />}
            >
              Continue Training
            </Button>
            <Button
              onClick={handleFlushAndTrain}
              disabled={!canTrain}
              variant="purple"
              textAlign="center"
              fullWidth={true}
              icon={<Bot className="w-4 h-4" />}
            >
              Flush Model & Train
            </Button>
          </div>
        ) : (
          <Button
            onClick={handleTrain}
            disabled={!canTrain}
            variant="blue"
            textAlign="center"
            fullWidth={true}
            icon={<Bot className="w-4 h-4" />}
          >
            Train Model
          </Button>
        )}
      </div>
      
      {isTraining && (
        <div className="space-y-2">
          <div className="text-sm font-medium text-black">
            Epoch: {currentEpoch} / {trainingConfig.epochs}
          </div>
          <div className="text-sm text-black">
            Current Loss: {currentLoss.toFixed(6)}
          </div>
        </div>
      )}
      
      {/* Loss Curve Chart */}
      {trainingLogs.length > 0 && (() => {
        // Calculate improvement for warning messages
        const epochLogs = trainingLogs.filter(log => log.epoch > 0 && log.loss !== undefined);
        let improvement: number | null = null;
        let isOverfitting = false;
        
        if (epochLogs.length >= 2) {
          // Check if validation loss is available
          const hasValidationLoss = epochLogs.some(log => log.valLoss !== undefined);
          
          if (hasValidationLoss) {
            // Use validation loss to detect overfitting
            const firstValLoss = epochLogs.find(log => log.valLoss !== undefined)?.valLoss;
            const lastValLoss = epochLogs.filter(log => log.valLoss !== undefined).pop()?.valLoss;
            
            if (firstValLoss !== undefined && lastValLoss !== undefined && firstValLoss > 0) {
              const valImprovement = ((lastValLoss - firstValLoss) / firstValLoss) * 100;
              // If validation loss increased significantly (more than 10%), it's overfitting
              if (valImprovement > 10) {
                isOverfitting = true;
              }
              // Use validation loss for improvement calculation
              improvement = valImprovement;
            }
          } else {
            // No validation loss, use training loss
            const firstLoss = epochLogs[0].loss;
            const lastLoss = epochLogs[epochLogs.length - 1].loss;
            if (firstLoss !== 0) {
              improvement = ((lastLoss - firstLoss) / firstLoss) * 100;
            }
          }
        }
        
        return (
          <>
            <LossChart logs={trainingLogs} />
            
            {/* Warning Messages */}
            {improvement !== null && !isTraining && (
              <div className="border-2 border-gray-500 p-4 bg-white">
                {isOverfitting ? (
                  <div className="text-sm text-red-600 font-medium">
                    ⚠️ Possible overfitting occurring
                  </div>
                ) : improvement > 0 ? (
                  <div className="text-sm text-red-600 font-medium">
                    ⚠️ Possible overfitting occurring
                  </div>
                ) : Math.abs(improvement) < 0.1 ? (
                  <div className="text-sm text-red-600 font-medium">
                    ⚠️ Possible network error. Try chaning the learning rate. 
                  </div>
                ) : null}
              </div>
            )}
          </>
        );
      })()}
      
      <div>
        <div className="flex items-center justify-between mb-2">
          <h3 className="text-sm font-medium text-black">Training Logs</h3>
          <Checkbox
            checked={autoscrollLogs}
            onChange={setAutoscrollLogs}
            label="Autoscroll"
          />
        </div>
        <div className="bg-gray-900 text-green-400 p-3 rounded font-mono text-xs max-h-64 overflow-y-auto">
          {trainingLogs.length === 0 ? (
            <div className="text-gray-500">No logs yet...</div>
          ) : (
            <>
              {trainingLogs.map((log, idx) => (
                <div key={idx} className="mb-1">
                  {log.message ? (
                    <span>{log.message}</span>
                  ) : log.epoch > 0 ? (
                    <span>
                      Epoch {log.epoch}: Loss = {log.loss.toFixed(6)}
                      {log.valLoss !== undefined && `, Val Loss = ${log.valLoss.toFixed(6)}`}
                    </span>
                  ) : null}
                </div>
              ))}
              <div ref={logsEndRef} />
            </>
          )}
        </div>
      </div>
    </div>
  );
}

