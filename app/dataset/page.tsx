'use client';

import React from 'react';
import { useRouter } from 'next/navigation';
import { ArrowLeft } from 'lucide-react';
import DatasetTab from '../../components/DatasetTab';
import Button from '../../components/Button';

export default function DatasetPage() {
  const router = useRouter();
  
  return (
    <div className="flex flex-col h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white border-b shadow-sm">
        <div className="px-6 py-4 flex items-center justify-between">
          <div>
            <h1 className="text-2xl font-bold text-black">Neural Network Playground</h1>
            <p className="text-sm text-gray-600 mt-1">Dataset Configuration</p>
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
      
      {/* Main Content */}
      <div className="flex-1 overflow-y-auto bg-white">
        <DatasetTab />
      </div>
    </div>
  );
}

