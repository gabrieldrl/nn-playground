'use client';

import React from 'react';
import { useRouter } from 'next/navigation';
import { ArrowLeft, Play } from 'lucide-react';
import { useNeuralNetworkStore } from '../../lib/store/useNeuralNetworkStore';
import { presets, Preset } from '../../lib/presets';
import Button from '../../components/Button';

export default function PresetsPage() {
  const router = useRouter();
  const { addNode, addEdge, setCsvData, reset, updateNeuronData, setTrainingConfig } = useNeuralNetworkStore();

  const handleApplyPreset = (preset: Preset) => {
    // Preserve sidebar width before reset (it's stored separately, but we'll be extra safe)
    const sidebarWidth = typeof window !== 'undefined' 
      ? localStorage.getItem('neural-network-sidebar-width') 
      : null;
    
    // Clear everything first (like "Clear All" button)
    // Note: reset() only removes 'neural-network-store', not 'neural-network-sidebar-width'
    reset();
    
    // Restore sidebar width immediately if it existed
    if (sidebarWidth && typeof window !== 'undefined') {
      localStorage.setItem('neural-network-sidebar-width', sidebarWidth);
    }
    
    // Add nodes one by one (this creates neuronData entries)
    preset.nodes.forEach(node => {
      addNode(node);
      // Handle specialized node data that might need explicit updates in store
      if (node.data.dataMode === 'sequence' || node.data.type === 'recurrent' || node.data.type === 'flatten') {
          updateNeuronData(node.id, node.data);
      }
    });
    
    // Add edges one by one (this updates neuronData with input counts and weights)
    preset.edges.forEach(edge => {
      addEdge(edge);
    });
    
    // Apply custom activation functions if specified
    if (preset.neuronActivations) {
      Object.entries(preset.neuronActivations).forEach(([neuronId, activation]) => {
        updateNeuronData(neuronId, { activation });
      });
    }
    
    // Set the dataset AFTER nodes are added (so parsing can work correctly)
    setCsvData(preset.dataset);
    
    // Apply training configuration if specified
    if (preset.trainingConfig) {
      setTrainingConfig(preset.trainingConfig);
    }
    
    // Navigate back to main page
    router.push('/');
  };

  const getCategoryColor = (category: Preset['category']) => {
    switch (category) {
      case 'regression':
        return 'border-blue-500 bg-blue-50';
      case 'classification':
        return 'border-purple-500 bg-purple-50';
      default:
        return 'border-gray-500 bg-gray-50';
    }
  };

  const getCategoryLabel = (category: Preset['category']) => {
    switch (category) {
      case 'regression':
        return 'Regression';
      case 'classification':
        return 'Classification';
      default:
        return 'Other';
    }
  };

  const getLossFunctionLabel = (lossFunction: string) => {
    switch (lossFunction) {
      case 'meanSquaredError':
        return 'Mean Squared Error (MSE)';
      case 'meanAbsoluteError':
        return 'Mean Absolute Error (MAE)';
      case 'binaryCrossentropy':
        return 'Binary Crossentropy';
      default:
        return lossFunction;
    }
  };

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white border-b">
        <div className="px-6 py-4 flex items-center justify-between">
          <div>
            <h1 className="text-2xl font-bold text-black">Neural Network Playground</h1>
            <p className="text-sm text-gray-600 mt-1">Preset Configuration</p>
          </div>
          <Button
            icon={<ArrowLeft className="w-4 h-4" />}
            variant="gray"
            textAlign="center"
            fullWidth={false}
            onClick={() => router.push('/')}
          >
            Back to Design
          </Button>
        </div>
      </header>

      {/* Presets Grid */}
      <div className="container mx-auto px-6 py-8">
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {presets.map((preset) => (
            <div
              key={preset.id}
              className={`bg-white border-2 ${getCategoryColor(preset.category)} rounded-lg p-6 flex flex-col shadow-sm`}
            >
              <div className="flex items-start justify-between mb-3">
                <div>
                  <h3 className="text-lg font-semibold text-black mb-1">{preset.name}</h3>
                  <span className="text-xs font-medium text-gray-600 uppercase">
                    {getCategoryLabel(preset.category)}
                  </span>
                </div>
              </div>
              
              <div className="text-xs text-gray-600 mb-4 space-y-1">
                <p className="mb-2">{preset.description}</p>
                <div>
                  <strong>Inputs:</strong> {preset.nodes.filter(n => (n.data as any).type === 'input').length}
                </div>
                <div>
                  <strong>Hidden:</strong> {preset.nodes.filter(n => (n.data as any).type === 'hidden').length}
                </div>
                <div>
                  <strong>Outputs:</strong> {preset.nodes.filter(n => (n.data as any).type === 'output').length}
                </div>
                <div>
                  <strong>Connections:</strong> {preset.edges.length}
                </div>
                {preset.trainingConfig && (
                  <>
                    <div className="pt-2 border-t border-gray-300 mt-2 space-y-1">
                      <div>
                        <strong>Training Samples:</strong> {preset.dataset.split('\n').filter(line => line.trim()).length}
                      </div>
                      <div>
                        <strong>Epochs:</strong> {preset.trainingConfig.epochs}
                      </div>
                      <div>
                        <strong>Learning Rate:</strong> {preset.trainingConfig.learningRate}
                      </div>
                      <div>
                        <strong>Batch Size:</strong> {preset.trainingConfig.batchSize}
                      </div>
                      <div>
                        <strong>Loss Function:</strong> {getLossFunctionLabel(preset.trainingConfig.lossFunction)}
                      </div>
                    </div>
                  </>
                )}
                {!preset.trainingConfig && (
                  <div>
                    <strong>Training Samples:</strong> {preset.dataset.split('\n').filter(line => line.trim()).length}
                  </div>
                )}
              </div>
              
              <Button
                icon={<Play className="w-4 h-4" />}
                variant={preset.category === 'regression' ? 'blue' : preset.category === 'classification' ? 'purple' : 'gray'}
                fullWidth={true}
                onClick={() => handleApplyPreset(preset)}
              >
                Apply Preset
              </Button>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

