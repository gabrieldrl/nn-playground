'use client';

import React from 'react';
import { useRouter } from 'next/navigation';
import { ArrowLeft } from 'lucide-react';
import Button from '../../components/Button';

export default function ChallengesPage() {
  const router = useRouter();

  const challenges = [
    {
      id: 'linear-regression-a',
      title: 'Linear Regression A',
      description: 'Build a neural network that learns a linear relationship between x and y.',
      equationRelationship: 'y = 2x + 3',
      datasetRequirements: {
        inputDataRange: 'x ∈ [-20, 20]',
        testingDataRange: 'x ∈ [-20, 20]'
      },
      objectives: [] as string[],
      successCriteria: 'Achieve a test loss below 0.1 to predict x values between the stated relationship above.'
    },
    {
      id: 'linear-regression-b',
      title: 'Linear Regression B',
      description: 'Build a neural network that learns a linear relationship between x and y.',
      equationRelationship: 'y = 2.5x - 4.7',
      datasetRequirements: {
        inputDataRange: 'x ∈ [-15, 15]',
        testingDataRange: 'x ∈ [-15, 15]'
      },
      objectives: [] as string[],
      successCriteria: 'Achieve a test loss below 0.1 to predict x values between the stated relationship above.'
    },
    {
      id: 'manual-weights-a',
      title: 'Manual Design A',
      description: 'Design a neural network by manually setting weights and biases to perfectly match a linear relationship.',
      equationRelationship: 'y = x + 1',
      datasetRequirements: {
        inputDataRange: 'x ∈ [-10, 10]',
        testingDataRange: 'x ∈ [-10, 10]'
      },
      objectives: [
        'Do not train the network. (However, to run predictions you will still need to \'Train\' the network by freezing ALL weights and biases, then clicking train. You should NOT see a descrease in loss during this \'training\')',
        'Set the weight/s and bias/s manually to achieve 0.0 validation loss (remember to freeze them before \'training\').',
        'Define a dataset and set to 100% validation to test network accuracy.'
      ] as string[],
      successCriteria: 'Achieve exactly 0.0 validation loss.'
    },
    {
      id: 'manual-weights-b',
      title: 'Manual Design B',
      description: 'Design a neural network by manually setting weights and biases to perfectly match a more complex linear relationship.',
      equationRelationship: 'y = 1.5x - 3.2',
      datasetRequirements: {
        inputDataRange: 'x ∈ [-8, 8]',
        testingDataRange: 'x ∈ [-8, 8]'
      },
      objectives: [
        'Do not train the network. (However, to run predictions you will still need to \'Train\' the network by freezing ALL weights and biases, then clicking train. You should NOT see a descrease in loss during this \'training\')',
        'Set the weight/s and bias/s manually to achieve 0.0 validation loss (remember to freeze them before \'training\').',
        'Define a dataset and set to 100% validation to test network accuracy.'
      ] as string[],
      successCriteria: 'Achieve exactly 0.0 validation loss.'
    },
    {
      id: 'quadratic-regression',
      title: 'Quadratic Regression',
      description: 'Build a neural network that learns a quadratic relationship between x and y.',
      equationRelationship: 'y = x²',
      datasetRequirements: {
        inputDataRange: 'x ∈ [-100, 100]',
        testingDataRange: 'x ∈ [-100, 100]'
      },
      objectives: [] as string[],
      successCriteria: 'Achieve a test loss below 0.1 to predict x values between the stated relationship above.'
    },
    {
      id: 'sequence-memory',
      title: 'Sequence Memory (RNN)',
      description: 'Build a recurrent neural network that can remember the first number in a sequence and output it at the end.',
      equationRelationship: 'y = x[0]',
      datasetRequirements: {
        inputDataRange: 'Sequence of length 3, e.g., [1, 0, 0]',
        testingDataRange: 'Various sequences'
      },
      objectives: [
        'Use a Recurrent neuron to process the sequence.',
        'Use a Flatten neuron (or proper architecture) to connect RNN to output.',
        'Train the network to output the first element of the input sequence.'
      ] as string[],
      successCriteria: 'Achieve a test loss below 0.01.'
    }
  ];


  return (
    <div className="flex flex-col h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white border-b shadow-sm">
        <div className="px-6 py-4 flex items-center justify-between">
          <div>
            <h1 className="text-2xl font-bold text-black">Neural Network Playground</h1>
            <p className="text-sm text-gray-600 mt-1">Challenges</p>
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
        <div className="container px-6 py-8">
          <div className="max-w-2xl text-left space-y-8">
            {challenges.map((challenge, challengeIndex) => (
              <div key={challenge.id} className="space-y-6">
                {/* Challenge Title */}
                <h2 className="text-2xl font-semibold text-black">{challenge.title}</h2>

                {/* Equation Relationship */}
                {challenge.equationRelationship && (
                  <div className="text-xl">{challenge.equationRelationship}</div>
                )}

                {/* Description */}
                {challenge.description && (
                  <div className="text-gray-700">{challenge.description}</div>
                )}

                {/* Dataset Requirements */}
                {challenge.datasetRequirements && (
                  <div className="space-y-2">
                    {challenge.datasetRequirements.inputDataRange && (
                      <div>Input Data Range: {challenge.datasetRequirements.inputDataRange}</div>
                    )}
                    {challenge.datasetRequirements.testingDataRange && (
                      <div>Testing Data Range: {challenge.datasetRequirements.testingDataRange}</div>
                    )}
                  </div>
                )}

                {/* Objectives */}
                {challenge.objectives && challenge.objectives.length > 0 && (
                  <div className="space-y-1">
                    {challenge.objectives.map((objective: string, index: number) => (
                      <div key={index}>{objective}</div>
                    ))}
                  </div>
                )}

                {/* Success Criteria */}
                {challenge.successCriteria && (
                  <div className="text-gray-700">{challenge.successCriteria}</div>
                )}

                {/* Divider between challenges */}
                {challengeIndex < challenges.length - 1 && (
                  <hr className="border-gray-400 my-8" />
                )}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
