'use client';

import React, { useMemo } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';
import { TrainingLog } from '../lib/store/useNeuralNetworkStore';

interface LossChartProps {
  logs: TrainingLog[];
}

export default function LossChart({ logs }: LossChartProps) {
  // Filter logs to only include epoch logs (with loss values)
  // Deduplicate by epoch number - keep first occurrence (from training loop, not final evaluation)
  // All hooks must be called before any conditional returns
  const epochLogs = useMemo(() => {
    const epochMap = new Map<number, TrainingLog>();
    logs.forEach(log => {
      if (log.epoch > 0 && log.loss !== undefined) {
        // Only add if we haven't seen this epoch before
        // This prevents the final evaluation loss from overwriting the last epoch's training loss
        if (!epochMap.has(log.epoch)) {
          epochMap.set(log.epoch, log);
        }
      }
    });
    return Array.from(epochMap.values()).sort((a, b) => a.epoch - b.epoch);
  }, [logs]);
  
  // Prepare data for Recharts - memoize to ensure proper updates
  const chartData = useMemo(() => {
    return epochLogs.map(log => ({
      epoch: log.epoch,
      'Training Loss': log.loss,
      'Validation Loss': log.valLoss !== undefined ? log.valLoss : null,
    }));
  }, [epochLogs]);
  
  const hasValidationLoss = useMemo(() => {
    return epochLogs.some(log => log.valLoss !== undefined);
  }, [epochLogs]);
  
  if (epochLogs.length === 0) {
    return (
      <div className="border-2 border-gray-500 p-4 bg-white">
        <div className="text-sm font-medium text-black mb-2">Loss Curve (Training vs Validation)</div>
        <div className="text-xs text-gray-500 text-center py-8">No training data yet</div>
      </div>
    );
  }
  
  // Calculate loss improvement percentage
  const calculateImprovement = () => {
    if (epochLogs.length < 2) return null;
    
    // Check if validation loss is available
    const hasValidationLoss = epochLogs.some(log => log.valLoss !== undefined);
    
    if (hasValidationLoss) {
      // Use validation loss when available
      const firstValLoss = epochLogs.find(log => log.valLoss !== undefined)?.valLoss;
      const lastValLoss = epochLogs.filter(log => log.valLoss !== undefined).pop()?.valLoss;
      
      if (firstValLoss !== undefined && lastValLoss !== undefined && firstValLoss > 0) {
        // Calculate percentage change (negative when loss decreases)
        const improvement = ((lastValLoss - firstValLoss) / firstValLoss) * 100;
        return improvement;
      }
    }
    
    // Fall back to training loss if no validation loss
    const firstLoss = epochLogs[0].loss;
    const lastLoss = epochLogs[epochLogs.length - 1].loss;
    
    // Avoid division by zero
    if (firstLoss === 0) return null;
    
    // Calculate percentage change (negative when loss decreases)
    const improvement = ((lastLoss - firstLoss) / firstLoss) * 100;
    return improvement;
  };
  
  const improvement = calculateImprovement();
  
  // Format loss values for Y-axis
  const formatLoss = (value: number) => {
    if (value === 0) return '0';
    if (value < 0.001) return value.toExponential(1);
    if (value < 1) return value.toFixed(3);
    return value.toFixed(2);
  };
  
  // Custom tooltip to match our design
  const CustomTooltip = ({ active, payload }: any) => {
    if (active && payload && payload.length) {
      return (
        <div className="bg-white border-2 border-gray-500 p-2 text-xs text-black">
          {payload.map((entry: any, index: number) => (
            <div key={index} className="font-medium">
              {entry.name}: {entry.value !== null ? formatLoss(entry.value) : 'N/A'}
            </div>
          ))}
          <div className="text-gray-600 mt-1">
            Epoch: {payload[0].payload.epoch}
          </div>
        </div>
      );
    }
    return null;
  };
  
  return (
    <div className="border-2 border-gray-500 p-4 bg-white">
      <div className="flex items-center justify-between mb-3">
        <div className="text-sm font-medium text-black">Loss Curve (Training vs Validation)</div>
        {improvement !== null && (
          <div className="text-xs text-black">
            Loss has changed by{' '}
            <span className={`underline decoration-[1.5px] font-medium ${
              improvement >= 0 
                ? 'decoration-red-500' 
                : improvement <= -70 
                  ? 'decoration-green-500' 
                  : 'decoration-yellow-500'
            }`}>
              {improvement >= 0 ? '+' : ''}{improvement.toFixed(1)}%
            </span>
          </div>
        )}
      </div>
      <ResponsiveContainer width="100%" height={300}>
        <LineChart
          data={chartData}
          margin={{ top: 5, right: 20, left: 10, bottom: 40 }}
          syncId="loss-chart"
        >
          <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
          <XAxis
            dataKey="epoch"
            stroke="#000000"
            tick={{ fill: '#000000', fontSize: 12 }}
            label={{ value: 'Epoch', position: 'insideBottom', offset: -5, fill: '#000000', fontSize: 12 }}
            interval="preserveStartEnd"
            minTickGap={30}
          />
          <YAxis
            stroke="#000000"
            tick={{ fill: '#000000', fontSize: 12 }}
            label={{ value: 'Loss', angle: -90, position: 'insideLeft', fill: '#000000', fontSize: 12 }}
            tickFormatter={formatLoss}
          />
          <Tooltip 
            content={<CustomTooltip />}
            animationDuration={0}
          />
          <Legend
            wrapperStyle={{ fontSize: '12px', color: '#000000', paddingTop: '10px' }}
            iconType="line"
            verticalAlign="top"
            align="center"
          />
          <Line
            type="monotone"
            dataKey="Training Loss"
            stroke="#3b82f6"
            strokeWidth={2}
            dot={false}
            isAnimationActive={false}
            connectNulls={false}
          />
          {hasValidationLoss && (
            <Line
              type="monotone"
              dataKey="Validation Loss"
              stroke="#f59e0b"
              strokeWidth={2}
              strokeDasharray="4 4"
              dot={false}
              isAnimationActive={false}
              connectNulls={false}
            />
          )}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
