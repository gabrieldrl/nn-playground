'use client';

import React, { useState } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { Settings, Trash2, Database, BookOpen, Compass, Activity, Play, Download, Upload, Trophy } from 'lucide-react';
import NetworkCanvas from '../components/NetworkCanvas';
import NeuronEditor from '../components/NeuronEditor';
import TrainingTab from '../components/TrainingTab';
import InferenceTab from '../components/InferenceTab';
import { useNeuralNetworkStore } from '../lib/store/useNeuralNetworkStore';
import DropdownMenu, { DropdownMenuItem } from '../components/DropdownMenu';
import Button from '../components/Button';
import ResizablePanel from '../components/ResizablePanel';

type Tab = 'design' | 'train' | 'inference';

export default function Home() {
  const [activeTab, setActiveTab] = useState<Tab>('design');
  const router = useRouter();
  const {
    reset,
    clearNeurons,
    clearWeightsAndBiases,
    clearDataset,
  } = useNeuralNetworkStore();
  
  const handleSave = () => {
    // Get all persistence data from localStorage
    const persistenceData = localStorage.getItem('neural-network-store');
    if (!persistenceData) {
      alert('No data to save');
      return;
    }
    
    // Create a blob and download it
    const blob = new Blob([persistenceData], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `neural-network-${new Date().toISOString().split('T')[0]}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };
  
  const handleLoad = () => {
    // Create a file input element
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = '.json';
    input.onchange = (e) => {
      const file = (e.target as HTMLInputElement).files?.[0];
      if (!file) return;
      
      const reader = new FileReader();
      reader.onload = (event) => {
        try {
          const data = event.target?.result as string;
          // Validate JSON
          JSON.parse(data);
          
          // Confirm before overwriting
          if (confirm('This will replace all current data. Are you sure?')) {
            // Save to localStorage
            localStorage.setItem('neural-network-store', data);
            // Reload the page to apply the new data
            window.location.reload();
          }
        } catch (error) {
          alert('Invalid file format. Please select a valid JSON file.');
        }
      };
      reader.readAsText(file);
    };
    input.click();
  };
  
  const tabs: { id: Tab; label: string; icon: React.ReactNode }[] = [
    { id: 'design', label: 'Design', icon: <Compass className="w-4 h-4" /> },
    { id: 'train', label: 'Train', icon: <Activity className="w-4 h-4" /> },
    { id: 'inference', label: 'Inference', icon: <Play className="w-4 h-4" /> },
  ];
  
  const handleClear = (what: 'neurons' | 'weights' | 'dataset' | 'all') => {
    let confirmMessage = '';
    let action: () => void;
    
    switch (what) {
      case 'neurons':
        confirmMessage = 'Are you sure you want to clear all neurons? This will remove the entire network structure.';
        action = () => clearNeurons();
        break;
      case 'weights':
        confirmMessage = 'Are you sure you want to clear all weights and biases? This will reset all neuron parameters to 0.';
        action = () => clearWeightsAndBiases();
        break;
      case 'dataset':
        confirmMessage = 'Are you sure you want to clear the dataset?';
        action = () => clearDataset();
        break;
      case 'all':
        confirmMessage = 'Are you sure you want to clear all data? This action cannot be undone.';
        action = () => reset();
        break;
    }
    
    if (confirm(confirmMessage)) {
      action();
    }
  };

  const clearMenuItems: DropdownMenuItem[] = [
    {
      label: 'Clear All Neurons',
      onClick: () => handleClear('neurons'),
    },
    {
      label: 'Clear All Weights & Biases',
      onClick: () => handleClear('weights'),
    },
    {
      label: 'Clear Dataset',
      onClick: () => handleClear('dataset'),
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
  
  const renderTabContent = () => {
    switch (activeTab) {
      case 'design':
        return <NeuronEditor />;
      case 'train':
        return <TrainingTab />;
      case 'inference':
        return <InferenceTab />;
      default:
        return <NeuronEditor />;
    }
  };
  
  return (
    <div className="flex flex-col h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white border-b shadow-sm">
        <div className="px-6 py-4 flex items-center justify-between">
            <div>
            <h1 className="text-2xl font-bold text-black">Neural Network Playground</h1>
            <p className="text-sm text-gray-600 mt-1">Design, train, and test neural networks in your browser</p>
          </div>
          <div className="flex gap-3 items-center">
            <button
              onClick={handleSave}
              className="p-2 bg-white border-2 border-gray-500 text-black hover:bg-gray-50 flex items-center justify-center"
              title="Save session"
            >
              <Download className="w-4 h-4" />
            </button>
            <button
              onClick={handleLoad}
              className="p-2 bg-white border-2 border-gray-500 text-black hover:bg-gray-50 flex items-center justify-center"
              title="Load session"
            >
              <Upload className="w-4 h-4" />
            </button>
            <Button
              icon={<Database className="w-4 h-4" />}
              variant="blue"
              textAlign="center"
              fullWidth={false}
              onClick={() => router.push('/dataset')}
            >
              Dataset
            </Button>
            <Button
              icon={<BookOpen className="w-4 h-4" />}
              variant="purple"
              textAlign="center"
              fullWidth={false}
              onClick={() => router.push('/presets')}
            >
              Presets
            </Button>
            <Button
              icon={<Trophy className="w-4 h-4" />}
              variant="green"
              textAlign="center"
              fullWidth={false}
              onClick={() => router.push('/challenges')}
            >
              Challenges
            </Button>
            <DropdownMenu
              trigger={
                <Button
                  icon={<Settings className="w-4 h-4" />}
                  variant="red"
                  textAlign="center"
                  fullWidth={false}
                >
                  Clear All Config
                </Button>
              }
              items={clearMenuItems}
              position="bottom"
              align="end"
              menuClassName="w-56"
            />
          </div>
        </div>
      </header>
      
      {/* Main Content - Split Layout */}
      <ResizablePanel
        leftPanel={
          <>
            {/* Tab Navigation */}
            <div className="bg-gray-50 border-b">
              <div className="flex">
                {tabs.map((tab, index) => (
                  <React.Fragment key={tab.id}>
                    <button
                      onClick={() => setActiveTab(tab.id)}
                      className={`flex-1 px-3 py-4 bg-white border-2 border-transparent flex items-center justify-center gap-2 text-sm font-medium text-black hover:bg-gray-100 ${
                        activeTab === tab.id ? 'border-b-blue-500 bg-blue-50' : ''
                      }`}
                    >
                      {tab.icon}
                      <span>{tab.label}</span>
                    </button>
                    {index < tabs.length - 1 && (
                      <div className="border-l border-gray-300" />
                    )}
                  </React.Fragment>
                ))}
              </div>
            </div>
            
            {/* Tab Content */}
            <div className="flex-1 overflow-y-auto">
              {renderTabContent()}
            </div>
          </>
        }
        rightPanel={<NetworkCanvas />}
        defaultWidth={384}
        minWidth={250}
        maxWidth={800}
        storageKey="neural-network-sidebar-width"
      />
    </div>
  );
}
