import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import { Node, Edge } from 'reactflow';
import * as tf from '@tensorflow/tfjs';
import { LossFunction } from '../tensorflow/trainer';

/**
 * Starting value for a new connection: Glorot-uniform on the neuron's fan-in (plus its bias).
 * A tiny range (e.g. +/-0.05) leaves tanh/ReLU units in their flat region, so networks sit on a
 * loss plateau instead of learning.
 */
function initialWeight(fanIn: number): number {
  const limit = Math.sqrt(6 / (fanIn + 1));
  return (Math.random() * 2 - 1) * limit;
}

/**
 * Helper function to calculate dataset indices based on split percentages
 * @param topToBottom - If true, use sequential indices (top to bottom). If false, shuffle indices.
 */
function calculateIndices(
  totalSamples: number,
  split: { train: number; validation: number; test: number },
  topToBottom: boolean
): { train: number[]; validation: number[]; test: number[] } {
  // Create array of all indices
  let allIndices = Array.from({ length: totalSamples }, (_, i) => i);

  // Shuffle if not top to bottom
  if (!topToBottom) {
    // Fisher-Yates shuffle
    for (let i = allIndices.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [allIndices[i], allIndices[j]] = [allIndices[j], allIndices[i]];
    }
  }

  // Calculate split indices
  const trainEnd = Math.floor((split.train / 100) * totalSamples);
  const validationEnd = trainEnd + Math.floor((split.validation / 100) * totalSamples);

  return {
    train: allIndices.slice(0, trainEnd),
    validation: allIndices.slice(trainEnd, validationEnd),
    test: allIndices.slice(validationEnd),
  };
}

export type ActivationFunction = 'relu' | 'sigmoid' | 'linear' | 'binaryStep' | 'tanh' | 'softmax' | 'leakyRelu';
export type NeuronType = 'input' | 'hidden' | 'output' | 'recurrent' | 'flatten';

export interface NeuronData {
  id: string;
  type: NeuronType;
  activation: ActivationFunction;
  weights: Record<string, number | number[]>; // Weight map: source neuron ID -> weight value or array of weights
  bias: number;
  inputCount: number; // Number of incoming connections
  frozen: {
    bias: boolean;
    weights: boolean;
    recurrentWeights?: boolean;
  };
  // Specific to Recurrent Neurons
  // Specific to data handling
  dataMode?: 'single' | 'sequence'; // @deprecated - use inputType and isSequence instead? Keeping for compat for now
  inputType?: 'scalar' | 'vector';
  featureCount?: number; // Dimensions for vector input
  isSequence?: boolean;
  sequenceLength?: number;
  returnSequences?: boolean; // Specific to Recurrent Neurons: return full sequence or just last state
  // Output distribution mode (specifically for Flatten/Vector nodes)
  outputMode?: 'broadcast' | 'distribute';
}

export interface TrainingLog {
  epoch: number;
  loss: number;
  valLoss?: number; // Validation loss, if available
  message?: string;
}

export interface ValidationError {
  id: string;
  message: string;
  type: 'error' | 'warning';
  sourceId?: string;
  targetId?: string;
}

interface NeuralNetworkStore {
  // Network architecture
  nodes: Node[];
  edges: Edge[];

  // Validation state
  validationErrors: ValidationError[];

  // Selected neuron for editing
  selectedNeuronId: string | null;

  // Hovered neuron (for visual highlighting without selection)
  hoveredNeuronId: string | null;

  // Neuron data (weights, biases, etc.)
  neuronData: Record<string, NeuronData>;

  // TensorFlow.js model
  model: tf.Sequential | null;

  // Architecture change tracking
  architectureChanged: boolean;

  // Persisted model weights (serialized for localStorage)
  savedModelWeights: Array<{
    layerIndex: number;
    weights: number[][];
    biases: number[];
  }> | null;

  // Training state
  isTraining: boolean;
  shouldStopTraining: boolean;
  trainingLogs: TrainingLog[];
  currentEpoch: number;
  currentLoss: number;
  trainingProgress: number; // 0-100

  // Dataset
  csvData: string;
  parsedDataset: { inputs: (number | number[])[][]; outputs: (number | number[])[][] } | null;
  datasetSplit: {
    train: number;
    validation: number;
    test: number;
  };
  datasetIndices: {
    train: number[];
    validation: number[];
    test: number[];
  } | null;
  topToBottom: boolean;
  useDatasetSplit: boolean;

  // Training configuration
  trainingConfig: {
    epochs: number;
    learningRate: number;
    batchSize: number;
    lossFunction: LossFunction;
    optimizer: 'sgd' | 'adam';
  };

  // UI preferences
  autoscrollLogs: boolean;

  // Inference history
  inferenceHistory: Array<{
    id: string;
    type: 'prediction' | 'testEvaluation';
    timestamp: number;
  } & ({
    type: 'prediction';
    inputs: number[];
    outputs: number[];
    expectedOutputs?: number[];
    loss?: number;
    lossFunction: 'mse' | 'squaredError' | 'mae';
  } | {
    type: 'testEvaluation';
    averageLoss: number;
    sampleCount: number;
    lossFunction: 'mse' | 'squaredError' | 'mae';
    individualLosses?: number[];
  })>;
  inferenceLossFunction: 'mse' | 'squaredError' | 'mae';

  // Actions
  setNodes: (nodes: Node[]) => void;
  setEdges: (edges: Edge[]) => void;
  addNode: (node: Node) => void;
  addEdge: (edge: Edge) => void;
  selectNeuron: (neuronId: string | null) => void;
  setHoveredNeuron: (neuronId: string | null) => void;
  updateNeuronData: (neuronId: string, data: Partial<NeuronData>) => void;
  clearNeuronConfig: (neuronId: string, what: 'bias' | 'weights' | 'all') => void;
  freezeNeuronConfig: (neuronId: string, what: 'bias' | 'weights' | 'all') => void;
  setModel: (model: tf.Sequential | null) => void;
  setArchitectureChanged: (changed: boolean) => void;
  setIsTraining: (isTraining: boolean) => void;
  setShouldStopTraining: (shouldStop: boolean) => void;
  addTrainingLog: (log: TrainingLog) => void;
  clearTrainingLogs: () => void;
  setCurrentEpoch: (epoch: number) => void;
  setCurrentLoss: (loss: number) => void;
  setTrainingProgress: (progress: number) => void;
  setCsvData: (csv: string) => void;
  setParsedDataset: (dataset: { inputs: (number | number[])[][]; outputs: (number | number[])[][] } | null) => void;
  setDatasetSplit: (split: { train: number; validation: number; test: number }) => void;
  setDatasetIndices: (indices: { train: number[]; validation: number[]; test: number[] } | null) => void;
  setTopToBottom: (topToBottom: boolean) => void;
  setUseDatasetSplit: (useDatasetSplit: boolean) => void;
  calculateDatasetIndices: () => void;
  shuffleDataset: () => void;
  setTrainingConfig: (config: { epochs: number; learningRate: number; batchSize: number; lossFunction: LossFunction; optimizer: 'sgd' | 'adam' }) => void;
  setAutoscrollLogs: (autoscroll: boolean) => void;
  addInferenceHistory: (entry: { type: 'prediction'; inputs: number[]; outputs: number[]; expectedOutputs?: number[]; loss?: number; lossFunction: 'mse' | 'squaredError' | 'mae' } | { type: 'testEvaluation'; averageLoss: number; sampleCount: number; lossFunction: 'mse' | 'squaredError' | 'mae'; individualLosses?: number[] }) => void;
  clearInferenceHistory: () => void;
  setInferenceLossFunction: (lossFunction: 'mse' | 'squaredError' | 'mae') => void;
  reset: () => void;
  clearNeurons: () => void;
  clearWeightsAndBiases: () => void;
  saveModelWeights: (model: tf.Sequential) => void;
  loadModelWeights: (model: tf.Sequential) => Promise<boolean>;
  clearSavedModelWeights: () => void;
  clearDataset: () => void;
  setValidationErrors: (errors: ValidationError[]) => void;
}

export const useNeuralNetworkStore = create<NeuralNetworkStore>()(
  persist(
    (set) => ({
      // Initial state
      nodes: [],
      edges: [],
      selectedNeuronId: null,
      hoveredNeuronId: null,
      neuronData: {},
      model: null,
      architectureChanged: false,
      savedModelWeights: null,
      isTraining: false,
      shouldStopTraining: false,
      trainingLogs: [],
      currentEpoch: 0,
      currentLoss: 0,
      trainingProgress: 0,
      csvData: '',
      parsedDataset: null,
      datasetSplit: {
        train: 70,
        validation: 15,
        test: 15,
      },
      datasetIndices: null,
      topToBottom: false,
      useDatasetSplit: true,
      trainingConfig: {
        epochs: 50,
        learningRate: 0.01,
        batchSize: 12,
        lossFunction: 'meanSquaredError',
        optimizer: 'sgd',
      },
      autoscrollLogs: true,
      inferenceHistory: [],
      inferenceLossFunction: 'mse',
      validationErrors: [],

      // Actions
      setValidationErrors: (errors) => set({ validationErrors: errors }),
      setNodes: (nodes) => set({ nodes }),
      setEdges: (edges) => set((state) => {
        // Update neuron data based on new edges
        const neuronData = { ...state.neuronData };

        // Recalculate input counts and weights for all neurons
        Object.keys(neuronData).forEach(neuronId => {
          const incomingEdges = edges.filter(e => e.target === neuronId);
          const inputCount = incomingEdges.length;
          const currentNeuron = neuronData[neuronId];

          // Build weight map: preserve existing weights by source ID, initialize new ones
          const weights: Record<string, number | number[]> = {};
          incomingEdges.forEach(edge => {
            // If weight exists for this source, preserve it
            if (currentNeuron.weights && typeof currentNeuron.weights === 'object' && edge.source in currentNeuron.weights) {
              weights[edge.source] = currentNeuron.weights[edge.source];
            } else {
              // Initialize new weight
              weights[edge.source] = initialWeight(inputCount);
            }
          });

          neuronData[neuronId] = {
            ...currentNeuron,
            inputCount,
            weights,
            // Ensure frozen object exists
            frozen: currentNeuron.frozen || { bias: false, weights: false },
          };
        });

        return { edges, neuronData };
      }),
      addNode: (node) => set((state) => ({
        nodes: [...state.nodes, node],
        neuronData: {
          ...state.neuronData,
          [node.id]: {
            id: node.id,
            type: (node.data as any).type || 'hidden',
            activation: 'relu',
            outputMode: (node.data as any).type === 'flatten' ? 'broadcast' : undefined,
            inputType: (node.data as any).inputType || ((node.data as any).type === 'input' ? 'scalar' : undefined),
            featureCount: (node.data as any).featureCount || 1,
            isSequence: (node.data as any).isSequence || (node.data as any).dataMode === 'sequence' || false,
            sequenceLength: (node.data as any).sequenceLength || 1,
            weights: {},
            bias: 0,
            inputCount: 0,
            frozen: {
              bias: false,
              weights: false,
            },
          },
        },
        model: null, // Invalidate model when structure changes
        architectureChanged: true, // Mark that architecture has changed
        savedModelWeights: null, // Clear saved weights when structure changes
      })),
      addEdge: (edge) => set((state) => {
        const newEdges = [...state.edges, edge];
        // Update input count for target neuron
        const targetId = edge.target;
        const neuronData = { ...state.neuronData };
        if (neuronData[targetId]) {
          const currentNeuron = neuronData[targetId];
          const newInputCount = newEdges.filter(e => e.target === targetId).length;

          // Preserve existing weights, add new one for this edge if it doesn't exist
          const weights = { ...currentNeuron.weights };
          if (!(edge.source in weights)) {
            // Only add new weight if not frozen, or if frozen but this is a new connection
            if (!currentNeuron.frozen?.weights) {
              weights[edge.source] = initialWeight(newInputCount);
            } else {
              weights[edge.source] = 0; // Initialize to 0 if frozen
            }
          }

          neuronData[targetId] = {
            ...currentNeuron,
            inputCount: newInputCount,
            weights,
            frozen: currentNeuron.frozen || { bias: false, weights: false },
          };
        }
        return {
          edges: newEdges,
          neuronData,
          model: null, // Invalidate model when structure changes
          architectureChanged: true, // Mark that architecture has changed
          savedModelWeights: null, // Clear saved weights when structure changes
        };
      }),
      selectNeuron: (neuronId) => set({ selectedNeuronId: neuronId }),
      setHoveredNeuron: (neuronId) => set({ hoveredNeuronId: neuronId }),
      updateNeuronData: (neuronId, data) => set((state) => ({
        neuronData: {
          ...state.neuronData,
          [neuronId]: {
            ...state.neuronData[neuronId],
            ...data,
          },
        },
      })),
      clearNeuronConfig: (neuronId, what) => set((state) => {
        const neuron = state.neuronData[neuronId];
        if (!neuron) return state;

        const updates: Partial<NeuronData> = {};
        if (what === 'bias' || what === 'all') {
          updates.bias = 0;
        }
        if (what === 'weights' || what === 'all') {
          // Clear all weights (set to 0)
          const clearedWeights: Record<string, number> = {};
          Object.keys(neuron.weights).forEach(sourceId => {
            clearedWeights[sourceId] = 0;
          });
          updates.weights = clearedWeights;
        }

        return {
          neuronData: {
            ...state.neuronData,
            [neuronId]: {
              ...neuron,
              ...updates,
            },
          },
        };
      }),
      freezeNeuronConfig: (neuronId, what) => set((state) => {
        const neuron = state.neuronData[neuronId];
        if (!neuron) return state;

        const frozen = { ...neuron.frozen };

        // Handle freeze logic
        if (what === 'all') {
          // Freeze/Unfreeze all: if both are frozen, unfreeze both; otherwise freeze both
          const bothFrozen = frozen.bias && frozen.weights;
          frozen.bias = !bothFrozen;
          frozen.weights = !bothFrozen;
        } else if (what === 'bias') {
          // Toggle bias
          frozen.bias = !frozen.bias;
        } else if (what === 'weights') {
          // Toggle weights
          frozen.weights = !frozen.weights;
        }

        return {
          neuronData: {
            ...state.neuronData,
            [neuronId]: {
              ...neuron,
              frozen,
            },
          },
        };
      }),
      setModel: (model) => set({ model }),
      setArchitectureChanged: (changed) => set({ architectureChanged: changed }),
      setIsTraining: (isTraining) => set({ isTraining, shouldStopTraining: false }), // Reset stop flag when starting/stopping
      setShouldStopTraining: (shouldStop) => set({ shouldStopTraining: shouldStop }),
      addTrainingLog: (log) => set((state) => ({
        trainingLogs: [...state.trainingLogs, log],
      })),
      clearTrainingLogs: () => set({ trainingLogs: [] }),
      setCurrentEpoch: (epoch) => set({ currentEpoch: epoch }),
      setCurrentLoss: (loss) => set({ currentLoss: loss }),
      setTrainingProgress: (progress) => set({ trainingProgress: Math.max(0, Math.min(100, progress)) }),
      setCsvData: (csv) => set((state) => {
        // Automatically parse CSV when setting it
        let parsedDataset: { inputs: (number | number[])[][]; outputs: (number | number[])[][] } | null = null;

        if (csv.trim()) {
          try {
            const lines = csv.trim().split('\n').filter(line => line.trim());
            const parsed: { inputs: (number | number[])[][]; outputs: (number | number[])[][] } = {
              inputs: [],
              outputs: [],
            };

            // Get input and output node counts
            const inputNodes = state.nodes.filter(n => (n.data as any).type === 'input');
            const outputNodes = state.nodes.filter(n => (n.data as any).type === 'output');
            const expectedLength = inputNodes.length + outputNodes.length;

            // Only parse if we have a valid network structure
            if (inputNodes.length > 0 && outputNodes.length > 0) {
              for (const line of lines) {
                // Parse CSV line, handling both numbers and array strings like "[1, 2, 3]"
                const values: (number | number[])[] = [];
                let current = '';
                let inArray = false;

                for (let i = 0; i < line.length; i++) {
                  const char = line[i];
                  if (char === '[') {
                    inArray = true;
                    current += char;
                  } else if (char === ']') {
                    inArray = false;
                    current += char;
                  } else if (char === ',' && !inArray) {
                    // Split on comma only if not inside an array
                    if (current.trim().startsWith('[')) {
                      try {
                        values.push(JSON.parse(current.trim()));
                      } catch (e) {
                        values.push(0); // Fallback
                      }
                    } else {
                      values.push(parseFloat(current.trim()));
                    }
                    current = '';
                  } else {
                    current += char;
                  }
                }
                // Push the last value
                if (current.trim().startsWith('[')) {
                  try {
                    values.push(JSON.parse(current.trim()));
                  } catch (e) {
                    values.push(0); // Fallback
                  }
                } else {
                  values.push(parseFloat(current.trim()));
                }

                if (values.length !== expectedLength) {
                  continue; // Skip rows that don't match expected format
                }

                parsed.inputs.push(values.slice(0, inputNodes.length));
                parsed.outputs.push(values.slice(inputNodes.length));
              }

              if (parsed.inputs.length > 0) {
                parsedDataset = parsed;
              }
            }
          } catch (error) {
            parsedDataset = null;
          }
        }

        return { csvData: csv, parsedDataset };
      }),
      setParsedDataset: (dataset) => set({ parsedDataset: dataset }),
      setDatasetSplit: (split) => set((state) => {
        // Recalculate indices when split changes
        const newState = { datasetSplit: split };
        if (state.parsedDataset) {
          const totalSamples = state.parsedDataset.inputs.length;
          if (totalSamples > 0) {
            const indices = calculateIndices(totalSamples, split, state.topToBottom);
            return { ...newState, datasetIndices: indices };
          }
        }
        return newState;
      }),
      setDatasetIndices: (indices) => set({ datasetIndices: indices }),
      setTopToBottom: (topToBottom) => set((state) => {
        // Recalculate indices when topToBottom changes
        if (state.parsedDataset && state.useDatasetSplit) {
          const totalSamples = state.parsedDataset.inputs.length;
          if (totalSamples > 0) {
            const indices = calculateIndices(totalSamples, state.datasetSplit, topToBottom);
            return { topToBottom, datasetIndices: indices };
          }
        }
        return { topToBottom };
      }),
      setUseDatasetSplit: (useDatasetSplit) => set((state) => {
        // If enabling split, calculate indices. If disabling, clear indices.
        if (useDatasetSplit && state.parsedDataset) {
          const totalSamples = state.parsedDataset.inputs.length;
          if (totalSamples > 0) {
            const indices = calculateIndices(totalSamples, state.datasetSplit, state.topToBottom);
            return { useDatasetSplit, datasetIndices: indices };
          }
        }
        return { useDatasetSplit, datasetIndices: null };
      }),
      calculateDatasetIndices: () => set((state) => {
        if (!state.parsedDataset) {
          return { datasetIndices: null };
        }
        const totalSamples = state.parsedDataset.inputs.length;
        if (totalSamples === 0) {
          return { datasetIndices: null };
        }
        const indices = calculateIndices(totalSamples, state.datasetSplit, state.topToBottom);
        return { datasetIndices: indices };
      }),
      shuffleDataset: () => set((state) => {
        if (!state.parsedDataset) {
          return {};
        }
        const totalSamples = state.parsedDataset.inputs.length;
        if (totalSamples === 0) {
          return {};
        }
        // Shuffle indices and uncheck topToBottom
        const indices = calculateIndices(totalSamples, state.datasetSplit, false);
        return { datasetIndices: indices, topToBottom: false };
      }),
      setTrainingConfig: (config) => set({ trainingConfig: config }),
      setAutoscrollLogs: (autoscroll) => set({ autoscrollLogs: autoscroll }),
      addInferenceHistory: (entry) => set((state) => ({
        inferenceHistory: [...state.inferenceHistory, {
          ...entry,
          id: `inf-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`,
          timestamp: Date.now(),
        }],
      })),
      clearInferenceHistory: () => set({ inferenceHistory: [] }),
      setInferenceLossFunction: (lossFunction) => set({ inferenceLossFunction: lossFunction }),
      reset: () => {
        // Clear localStorage
        if (typeof window !== 'undefined') {
          localStorage.removeItem('neural-network-store');
        }
        // Reset state
        set({
          nodes: [],
          edges: [],
          selectedNeuronId: null,
          neuronData: {},
          model: null,
          isTraining: false,
          shouldStopTraining: false,
          trainingLogs: [],
          currentEpoch: 0,
          currentLoss: 0,
          csvData: '',
          parsedDataset: null,
          datasetSplit: {
            train: 70,
            validation: 15,
            test: 15,
          },
          datasetIndices: null,
          topToBottom: false,
          useDatasetSplit: true,
          trainingConfig: {
            epochs: 50,
            learningRate: 0.01,
            batchSize: 12,
            lossFunction: 'meanSquaredError',
            optimizer: 'sgd',
          },
          autoscrollLogs: true,
          inferenceHistory: [],
          inferenceLossFunction: 'mse',
          savedModelWeights: null,
        });
      },
      clearNeurons: () => {
        set({
          nodes: [],
          edges: [],
          selectedNeuronId: null,
          neuronData: {},
          model: null,
        });
      },
      clearWeightsAndBiases: () => set((state) => {
        const neuronData = { ...state.neuronData };
        // Reset all weights and biases to 0
        Object.keys(neuronData).forEach(neuronId => {
          const neuron = neuronData[neuronId];
          const clearedWeights: Record<string, number> = {};

          // Reset weights if not frozen
          if (!neuron.frozen?.weights) {
            Object.keys(neuron.weights).forEach(sourceId => {
              clearedWeights[sourceId] = 0;
            });
          } else {
            // Keep existing if frozen
            Object.keys(neuron.weights).forEach(sourceId => {
              const val = neuron.weights[sourceId];
              clearedWeights[sourceId] = Array.isArray(val) ? val[0] : val;
            });
          }

          // Reset bias if not frozen
          const newBias = neuron.frozen?.bias ? neuron.bias : 0;

          // Reset recurrent weights if not frozen (handle separately if needed, or part of weights)
          // In our store, recurrent weight is just a key in `weights`.
          // But `frozen.recurrentWeights` exists.
          // We need to check that specific key.
          if (neuron.type === 'recurrent' && neuron.frozen?.recurrentWeights) {
            // Ensure self-weight is preserved
            if (clearedWeights[neuronId] === undefined && neuron.weights[neuronId] !== undefined) {
              const val = neuron.weights[neuronId];
              clearedWeights[neuronId] = Array.isArray(val) ? val[0] : val;
            }
          } else if (neuron.type === 'recurrent' && !neuron.frozen?.weights) {
            // If weights not frozen (general), we zero it out.
            // If specific recurrent frozen? We need to respect that.
            // Wait, `frozen.weights` usually implies input weights.
            // `frozen.recurrentWeights` implies memory.
            // If `frozen.weights` is false, we cleared everything above.
            // We need to restore recurrent weight if `frozen.recurrentWeights` is true.
            if (neuron.frozen?.recurrentWeights) {
              const val = neuron.weights[neuronId];
              if (val !== undefined) {
                clearedWeights[neuronId] = Array.isArray(val) ? val[0] : val;
              }
            } else {
              // Ensure it is 0
              clearedWeights[neuronId] = 0;
            }
          }

          neuronData[neuronId] = {
            ...neuron,
            weights: clearedWeights,
            bias: newBias,
          };
        });
        return { neuronData, model: null, savedModelWeights: null }; // Also clear saved weights
      }),
      clearDataset: () => set({
        csvData: '',
        parsedDataset: null,
      }),
      saveModelWeights: async (model: tf.Sequential) => {
        const weightsData: Array<{
          layerIndex: number;
          weights: number[][];
          biases: number[];
        }> = [];

        for (let i = 0; i < model.layers.length; i++) {
          const layer = model.layers[i];
          const layerWeights = layer.getWeights();

          if (layerWeights.length >= 2) {
            const weightTensor = layerWeights[0];
            const biasTensor = layerWeights[1];

            const weights = await weightTensor.array() as number[][];
            const biases = await biasTensor.array() as number[];

            weightsData.push({
              layerIndex: i,
              weights,
              biases,
            });
          }
        }

        set({ savedModelWeights: weightsData });
      },
      loadModelWeights: async (model: tf.Sequential): Promise<boolean> => {
        const state = useNeuralNetworkStore.getState();
        if (!state.savedModelWeights || state.savedModelWeights.length === 0) {
          return false;
        }

        // Verify that the saved weights match the current model structure
        if (state.savedModelWeights.length !== model.layers.length) {
          console.warn('Saved weights do not match current model structure (different number of layers)');
          return false;
        }

        try {
          for (let i = 0; i < state.savedModelWeights.length; i++) {
            const savedLayerData = state.savedModelWeights[i];
            const layer = model.layers[i];

            if (savedLayerData.layerIndex !== i) {
              console.warn(`Layer index mismatch at layer ${i}`);
              return false;
            }

            const layerWeights = layer.getWeights();
            if (layerWeights.length < 2) {
              console.warn(`Layer ${i} doesn't have expected weight structure`);
              return false;
            }

            // Check dimensions match
            const currentWeightShape = layerWeights[0].shape;
            const currentBiasShape = layerWeights[1].shape;

            if (savedLayerData.weights.length !== currentWeightShape[0] ||
              savedLayerData.weights[0]?.length !== currentWeightShape[1] ||
              savedLayerData.biases.length !== currentBiasShape[0]) {
              console.warn(`Weight dimension mismatch at layer ${i}`);
              return false;
            }

            // Set the weights
            const weightTensor = tf.tensor2d(savedLayerData.weights);
            const biasTensor = tf.tensor1d(savedLayerData.biases);

            // Assign new weights. Do not dispose the tensors because the layer retains
            // references to them internally.
            layer.setWeights([weightTensor, biasTensor]);
          }

          return true;
        } catch (error) {
          console.error('Error loading saved weights:', error);
          return false;
        }
      },
      clearSavedModelWeights: () => set({ savedModelWeights: null }),
    }),
    {
      name: 'neural-network-store', // localStorage key
      // Exclude model from persistence (TensorFlow models can't be serialized)
      partialize: (state) => ({
        nodes: state.nodes,
        edges: state.edges,
        selectedNeuronId: state.selectedNeuronId,
        neuronData: state.neuronData,
        // Don't persist model - it will be rebuilt when needed
        savedModelWeights: state.savedModelWeights, // Persist trained weights
        // Don't persist isTraining - reset to false on reload
        trainingLogs: state.trainingLogs,
        currentEpoch: state.currentEpoch,
        currentLoss: state.currentLoss,
        csvData: state.csvData,
        parsedDataset: state.parsedDataset,
        trainingConfig: state.trainingConfig,
        autoscrollLogs: state.autoscrollLogs,
        inferenceHistory: state.inferenceHistory,
        inferenceLossFunction: state.inferenceLossFunction,
        // Don't persist validation errors - they are re-calculated
      }),
      // Reset training state on load
      onRehydrateStorage: () => (state) => {
        if (state) {
          state.isTraining = false;
          state.model = null; // Model needs to be rebuilt

          // Recalculate dataset indices if dataset splitting is enabled and we have parsed data
          if (state.useDatasetSplit && state.parsedDataset) {
            const totalSamples = state.parsedDataset.inputs.length;
            if (totalSamples > 0) {
              state.datasetIndices = calculateIndices(totalSamples, state.datasetSplit, state.topToBottom);
            }
          }
        }
      },
    }
  )
);

