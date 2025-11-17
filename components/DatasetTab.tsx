'use client';

import React, { useMemo, useState, useEffect, useRef } from 'react';
import { ArrowDown, ArrowUp, Shuffle } from 'lucide-react';
import { useNeuralNetworkStore } from '../lib/store/useNeuralNetworkStore';
import Button from './Button';
import Checkbox from './Checkbox';
import Input from './Input';

type DatasetType = 'train' | 'validation' | 'test';

export default function DatasetTab() {
  const {
    nodes,
    csvData,
    setCsvData,
    setParsedDataset,
    datasetSplit,
    setDatasetSplit,
    datasetIndices,
    topToBottom,
    setTopToBottom,
    useDatasetSplit,
    setUseDatasetSplit,
    calculateDatasetIndices,
    shuffleDataset,
  } = useNeuralNetworkStore();
  
  // Count input and output neurons
  const inputNodes = nodes.filter(n => (n.data as any).type === 'input');
  const outputNodes = nodes.filter(n => (n.data as any).type === 'output');
  
  const hasNetwork = nodes.length > 0;
  const canDefineDataset = inputNodes.length > 0 && outputNodes.length > 0;
  
  
  // Parse CSV data into table format
  const parseCsvToTable = (csv: string): number[][] => {
    if (!csv.trim()) return [];
    
    const lines = csv.trim().split('\n').filter(line => line.trim());
    const table: number[][] = [];
    
    for (const line of lines) {
      const values = line.split(',').map(v => {
        const trimmed = v.trim();
        return trimmed === '' ? 0 : parseFloat(trimmed);
      });
      
      // Pad or truncate to match expected length
      const expectedLength = inputNodes.length + outputNodes.length;
      const row = Array(expectedLength).fill(0).map((_, i) => 
        values[i] !== undefined && !isNaN(values[i]) ? values[i] : 0
      );
      
      table.push(row);
    }
    
    return table;
  };
  
  // Convert table back to CSV
  const tableToCsv = (table: number[][]): string => {
    return table.map(row => row.join(',')).join('\n');
  };
  
  // Initialize table state from CSV
  const [tableData, setTableData] = useState<number[][]>(() => {
    const parsed = parseCsvToTable(csvData);
    const expectedLength = inputNodes.length + outputNodes.length;
    if (expectedLength === 0) return [];
    return parsed.length > 0 ? parsed : [[...Array(expectedLength).fill(0)]];
  });
  
  
  // Calculate which dataset each row belongs to based on stored indices
  const getRowDatasetType = useMemo(() => {
    // If dataset split is disabled, return a function that always returns 'train' (which will be white)
    if (!useDatasetSplit) {
      return () => 'train' as DatasetType;
    }
    
    if (!datasetIndices) {
      // If no indices stored, calculate them
      const totalRows = tableData.filter(row => row.some(v => v !== 0)).length;
      if (totalRows === 0) return () => 'train' as DatasetType;
      
      const trainEnd = Math.floor((datasetSplit.train / 100) * totalRows);
      const validationEnd = trainEnd + Math.floor((datasetSplit.validation / 100) * totalRows);
      
      return (rowIndex: number): DatasetType => {
        const nonEmptyRowIndex = tableData.slice(0, rowIndex + 1).filter(row => row.some(v => v !== 0)).length - 1;
        
        if (nonEmptyRowIndex < trainEnd) return 'train';
        if (nonEmptyRowIndex < validationEnd) return 'validation';
        return 'test';
      };
    }
    
    // Use stored indices to determine dataset type
    return (rowIndex: number): DatasetType => {
      // Get non-empty row indices
      const nonEmptyIndices: number[] = [];
      tableData.forEach((row, idx) => {
        if (row.some(v => v !== 0)) {
          nonEmptyIndices.push(idx);
        }
      });
      
      // Find which dataset this row index belongs to
      const actualIndex = nonEmptyIndices[rowIndex];
      if (actualIndex === undefined) return 'train';
      
      if (datasetIndices.train.includes(actualIndex)) return 'train';
      if (datasetIndices.validation.includes(actualIndex)) return 'validation';
      if (datasetIndices.test.includes(actualIndex)) return 'test';
      return 'train';
    };
  }, [tableData, datasetSplit, datasetIndices, useDatasetSplit]);
  
  const handleSplitChange = (type: 'train' | 'validation' | 'test', value: number) => {
    const newSplit = { ...datasetSplit };
    newSplit[type] = Math.max(0, Math.min(100, value));
    
    // Ensure total is 100
    const total = newSplit.train + newSplit.validation + newSplit.test;
    if (total !== 100) {
      const diff = 100 - total;
      // Adjust the other two types proportionally
      const otherTypes = Object.keys(newSplit).filter(k => k !== type) as ('train' | 'validation' | 'test')[];
      const otherTotal = otherTypes.reduce((sum, k) => sum + newSplit[k], 0);
      
      if (otherTotal > 0) {
        otherTypes.forEach(k => {
          newSplit[k] = Math.max(0, newSplit[k] + (diff * (newSplit[k] / otherTotal)));
        });
      } else {
        // If other types are 0, distribute evenly
        otherTypes.forEach(k => {
          newSplit[k] = diff / otherTypes.length;
        });
      }
    }
    
    // Round to integers
    newSplit.train = Math.round(newSplit.train);
    newSplit.validation = Math.round(newSplit.validation);
    newSplit.test = Math.round(newSplit.test);
    
    // Ensure they sum to 100
    const finalTotal = newSplit.train + newSplit.validation + newSplit.test;
    if (finalTotal !== 100) {
      newSplit.train += (100 - finalTotal);
    }
    
    setDatasetSplit(newSplit);
    // Recalculate indices when split changes
    setTimeout(() => {
      calculateDatasetIndices();
    }, 0);
  };
  
  // Calculate indices when dataset changes
  useEffect(() => {
    const nonEmptyRows = tableData.filter(row => row.some(v => v !== 0)).length;
    if (nonEmptyRows > 0 && !datasetIndices) {
      calculateDatasetIndices();
    }
  }, [tableData.length, datasetIndices, calculateDatasetIndices]);
  
  // Track which percentage is being edited
  const [editingSplit, setEditingSplit] = useState<'train' | 'validation' | 'test' | null>(null);
  const trainInputRef = useRef<HTMLInputElement>(null);
  const validationInputRef = useRef<HTMLInputElement>(null);
  const testInputRef = useRef<HTMLInputElement>(null);
  
  // Focus input when editing starts
  useEffect(() => {
    if (editingSplit === 'train' && trainInputRef.current) {
      trainInputRef.current.focus();
      trainInputRef.current.select();
    } else if (editingSplit === 'validation' && validationInputRef.current) {
      validationInputRef.current.focus();
      validationInputRef.current.select();
    } else if (editingSplit === 'test' && testInputRef.current) {
      testInputRef.current.focus();
      testInputRef.current.select();
    }
  }, [editingSplit]);
  
  // Sync CSV to table when CSV changes externally (e.g., on page reload)
  useEffect(() => {
    const expectedLength = inputNodes.length + outputNodes.length;
    if (expectedLength === 0) return;
    
    const parsed = parseCsvToTable(csvData);
    // Only update if the parsed data is different from current table data
    const currentCsv = tableToCsv(tableData);
    if (parsed.length > 0 && currentCsv !== csvData) {
      setTableData(parsed);
    } else if (parsed.length === 0 && tableData.length === 0) {
      // Initialize with one empty row if no data exists
      setTableData([[...Array(expectedLength).fill(0)]]);
    }
  }, [csvData, inputNodes.length, outputNodes.length]);
  
  // Update table when network structure changes
  useEffect(() => {
    const expectedLength = inputNodes.length + outputNodes.length;
    if (expectedLength === 0) return;
    
    setTableData(prevTable => {
      if (prevTable.length === 0) {
        return [[...Array(expectedLength).fill(0)]];
      }
      
      const updatedTable = prevTable.map(row => {
        const newRow = Array(expectedLength).fill(0);
        row.forEach((val, idx) => {
          if (idx < expectedLength) {
            newRow[idx] = val;
          }
        });
        return newRow;
      });
      
      return updatedTable;
    });
  }, [inputNodes.length, outputNodes.length]);
  
  // Sync table data to CSV when it changes
  useEffect(() => {
    const csv = tableToCsv(tableData);
    if (csv !== csvData) {
      setCsvData(csv);
    }
    
    // Parse and update parsed dataset
    if (tableData.length > 0 && inputNodes.length > 0 && outputNodes.length > 0) {
      const parsed: { inputs: number[][]; outputs: number[][] } = {
        inputs: [],
        outputs: [],
      };
      
      for (const row of tableData) {
        const inputs = row.slice(0, inputNodes.length);
        const outputs = row.slice(inputNodes.length);
        
        // Only add if row has valid data
        if (inputs.some(v => v !== 0) || outputs.some(v => v !== 0)) {
          parsed.inputs.push(inputs);
          parsed.outputs.push(outputs);
        }
      }
      
      if (parsed.inputs.length > 0) {
        setParsedDataset(parsed);
      } else {
        setParsedDataset(null);
      }
    } else {
      setParsedDataset(null);
    }
  }, [tableData, inputNodes.length, outputNodes.length]);
  
  const handleCellChange = (rowIndex: number, colIndex: number, value: number) => {
    const newTable = tableData.map((row, rIdx) => {
      if (rIdx === rowIndex) {
        const newRow = [...row];
        newRow[colIndex] = value;
        return newRow;
      }
      return row;
    });
    setTableData(newTable);
  };
  
  const isRowEmpty = (row: number[]): boolean => {
    return row.every(val => val === 0);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>, rowIndex: number, colIndex: number) => {
    const totalCols = inputNodes.length + outputNodes.length;
    const input = e.currentTarget;
    const isEmpty = input.value === '' || input.value === '0';
    
    if (e.key === 'Tab') {
      e.preventDefault();
      
      const isLastCell = colIndex === totalCols - 1;
      
      if (isLastCell) {
        // Move to first cell of next row, or create new row
        const nextRowIndex = rowIndex + 1;
        if (nextRowIndex >= tableData.length) {
          // Add new row
          const newRow = Array(totalCols).fill(0);
          setTableData([...tableData, newRow]);
          // Focus will be handled by useEffect after state update
          setTimeout(() => {
            const nextInput = document.querySelector(
              `input[data-row="${nextRowIndex}"][data-col="0"]`
            ) as HTMLInputElement;
            if (nextInput) {
              nextInput.focus();
              nextInput.select();
            }
          }, 0);
        } else {
          // Move to next row
          const nextInput = document.querySelector(
            `input[data-row="${nextRowIndex}"][data-col="0"]`
          ) as HTMLInputElement;
          if (nextInput) {
            nextInput.focus();
            nextInput.select();
          }
        }
      } else {
        // Move to next cell
        const nextInput = document.querySelector(
          `input[data-row="${rowIndex}"][data-col="${colIndex + 1}"]`
        ) as HTMLInputElement;
        if (nextInput) {
          nextInput.focus();
          nextInput.select();
        }
      }
    } else if (e.key === 'Backspace' && isEmpty) {
      e.preventDefault();
      
      const isFirstCell = colIndex === 0;
      
      if (isFirstCell) {
        const currentRow = tableData[rowIndex];
        const shouldDeleteRow = isRowEmpty(currentRow) && tableData.length > 1;
        
        if (shouldDeleteRow) {
          // Delete the current row (even if it's the first row)
          setTableData(prevTable => {
            const newTable = prevTable.filter((_, idx) => idx !== rowIndex);
            // Ensure at least one row exists
            if (newTable.length === 0) {
              return [[...Array(totalCols).fill(0)]];
            }
            return newTable;
          });
          
          // Focus on last cell of previous row (or first row if we deleted the first row)
          setTimeout(() => {
            const targetRowIndex = rowIndex > 0 ? rowIndex - 1 : 0;
            const targetInput = document.querySelector(
              `input[data-row="${targetRowIndex}"][data-col="${totalCols - 1}"]`
            ) as HTMLInputElement;
            if (targetInput) {
              targetInput.focus();
              targetInput.select();
            }
          }, 0);
        } else if (rowIndex > 0) {
          // Move to previous row (only if not deleting and not at first row)
          const prevRowIndex = rowIndex - 1;
          const prevInput = document.querySelector(
            `input[data-row="${prevRowIndex}"][data-col="${totalCols - 1}"]`
          ) as HTMLInputElement;
          if (prevInput) {
            prevInput.focus();
            prevInput.select();
          }
        }
        // If at first cell of first row and row is not empty, do nothing
      } else {
        // Move to previous cell in same row
        const prevInput = document.querySelector(
          `input[data-row="${rowIndex}"][data-col="${colIndex - 1}"]`
        ) as HTMLInputElement;
        if (prevInput) {
          prevInput.focus();
          prevInput.select();
        }
      }
    }
  };
  
  if (!hasNetwork) {
    return (
      <div className="p-4 text-center text-black">
        Please create a network first before defining a dataset.
      </div>
    );
  }
  
  if (!canDefineDataset) {
    return (
      <div className="p-4 text-center text-black">
        Network must have at least one input neuron and one output neuron.
      </div>
    );
  }
  
  return (
    <div className="p-4 space-y-4">
          <div>
            <div className="flex items-center justify-between mb-4">
              <div>
                <h2 className="text-2xl font-semibold mb-2 text-black">Dataset</h2>
                <div className="text-sm text-black">
                  Enter your training data. Each row represents one training example.
                </div>
              </div>
          {tableData.length > 0 && (
            <div className="text-sm font-medium text-black border-2 border-gray-500 px-3 py-2 bg-white">
              {tableData.filter(row => row.some(v => v !== 0)).length} sample{tableData.filter(row => row.some(v => v !== 0)).length !== 1 ? 's' : ''}
            </div>
          )}
        </div>
        <div className="text-2xl text-black mb-4 max-w-[55%] leading-relaxed">
          Your network has {inputNodes.length} input neuron{inputNodes.length !== 1 ? 's' : ''} (
          {inputNodes.map((node, idx) => (
            <React.Fragment key={node.id}>
              <span className="inline border-b border-purple-500 border-b-[3px]">
                <ArrowDown className="w-5 h-5 inline mr-1 text-black align-text-bottom" />
                {node.id}
              </span>
              {idx < inputNodes.length - 1 && ', '}
            </React.Fragment>
          ))}
          ) and {outputNodes.length} output neuron{outputNodes.length !== 1 ? 's' : ''} (
          {outputNodes.map((node, idx) => (
            <React.Fragment key={node.id}>
              <span className="inline border-b border-blue-500 border-b-[3px]">
                <ArrowUp className="w-5 h-5 inline mr-1 text-black align-text-bottom" />
                {node.id}
              </span>
              {idx < outputNodes.length - 1 && ', '}
            </React.Fragment>
          ))}
          )
        </div>
      </div>
      
      <div>
        <label className="block text-sm font-medium mb-2 text-black">CSV Data</label>
        <div className="border-2 border-gray-500 bg-white overflow-x-auto">
          <table className="w-full border-collapse">
            <thead>
              <tr className="bg-gray-50">
                {inputNodes.map((node) => (
                  <th
                    key={`input-${node.id}`}
                    className="border-2 border-gray-500 px-3 py-2 text-xs font-medium text-black text-left"
                  >
                    <span className="inline border-b border-purple-500 border-b-[1.5px]">
                      <ArrowDown className="w-3 h-3 inline mr-1 text-black align-text-bottom" />
                      {node.id}
                    </span>{' '}Input
                  </th>
                ))}
                {outputNodes.map((node) => (
                  <th
                    key={`output-${node.id}`}
                    className="border-2 border-gray-500 px-3 py-2 text-xs font-medium text-black text-left"
                  >
                    <span className="inline border-b border-blue-500 border-b-[1.5px]">
                      <ArrowUp className="w-3 h-3 inline mr-1 text-black align-text-bottom" />
                      {node.id}
                    </span>{' '}Output
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {tableData.map((row, rowIndex) => {
                const datasetType = getRowDatasetType(rowIndex);
                const isRowEmpty = row.every(v => v === 0);
                const bgColor = isRowEmpty || !useDatasetSplit
                  ? 'bg-white' 
                  : datasetType === 'train' 
                    ? 'bg-blue-100' 
                    : datasetType === 'validation' 
                      ? 'bg-yellow-100' 
                      : 'bg-green-100';
                
                return (
                  <tr key={rowIndex} className={bgColor}>
                    {row.map((value, colIndex) => (
                    <td
                      key={colIndex}
                      className="border-2 border-gray-500 p-0"
                    >
                      <input
                        type="text"
                        inputMode="decimal"
                        value={value === 0 ? '' : value}
                        onChange={(e) => {
                          const inputValue = e.target.value;
                          if (inputValue === '' || inputValue === '-') {
                            handleCellChange(rowIndex, colIndex, 0);
                            return;
                          }
                          const numValue = parseFloat(inputValue);
                          if (!isNaN(numValue)) {
                            handleCellChange(rowIndex, colIndex, numValue);
                          }
                        }}
                        onBlur={(e) => {
                          const inputValue = e.target.value;
                          if (inputValue === '' || inputValue === '-') {
                            handleCellChange(rowIndex, colIndex, 0);
                          } else {
                            const numValue = parseFloat(inputValue);
                            if (isNaN(numValue)) {
                              handleCellChange(rowIndex, colIndex, 0);
                            }
                          }
                        }}
                        onKeyDown={(e) => handleKeyDown(e, rowIndex, colIndex)}
                        data-row={rowIndex}
                        data-col={colIndex}
                        className={`w-full px-3 py-2 border-0 text-black text-sm font-mono focus:outline-none focus:ring-2 focus:ring-blue-500 ${
                          isRowEmpty ? 'bg-white' : 'bg-transparent'
                        }`}
                        placeholder="0"
                      />
                    </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="text-xs text-gray-600 mt-2">
          Tab to navigate between cells and create new rows. Backspace to delete cells and rows.
        </div>
      </div>
      
      {/* Dataset Split Slider */}
      {tableData.length > 0 && (
        <div className="border-2 border-gray-500 p-4 bg-white">
          <div className="flex items-center justify-between mb-3">
            <div className="text-sm font-medium text-black">Dataset Split</div>
            <div className="flex items-center gap-3">
              <Checkbox
                checked={useDatasetSplit}
                onChange={(checked) => {
                  setUseDatasetSplit(checked);
                }}
                label="Use Dataset Split"
              />
              {useDatasetSplit && (
                <>
                  <Checkbox
                    checked={topToBottom}
                    onChange={(checked) => {
                      setTopToBottom(checked);
                    }}
                    label="Top to bottom"
                  />
                  <Button
                    onClick={() => {
                      shuffleDataset();
                    }}
                    variant="gray"
                    textAlign="center"
                    fullWidth={false}
                    icon={<Shuffle className="w-4 h-4" />}
                  >
                    Shuffle
                  </Button>
                </>
              )}
            </div>
          </div>
          
          {/* Visual Slider */}
          {useDatasetSplit && (
          <div className="mb-4">
            <div className="relative h-12 border-2 border-black flex">
              {/* Train section */}
              <div
                className="bg-blue-500 flex items-center justify-center cursor-pointer hover:opacity-80 relative"
                style={{ width: `${datasetSplit.train}%` }}
                onClick={() => {
                  if (editingSplit !== 'train') {
                    setEditingSplit('train');
                  }
                }}
              >
                {editingSplit === 'train' ? (
                  <div className="flex items-center gap-1">
                    <Input
                      ref={trainInputRef}
                      value={datasetSplit.train}
                      onChange={(value) => {
                        handleSplitChange('train', value);
                      }}
                      onBlur={() => {
                        setEditingSplit(null);
                      }}
                      step="1"
                      className="w-12 h-6 text-xs px-1 py-0 text-center"
                    />
                    <span className="text-xs font-medium text-white">%</span>
                  </div>
                ) : (
                  <span className="text-xs font-medium text-white">{datasetSplit.train}%</span>
                )}
              </div>
              
              {/* Validation section */}
              <div
                className="bg-yellow-500 flex items-center justify-center cursor-pointer hover:opacity-80 relative"
                style={{ width: `${datasetSplit.validation}%` }}
                onClick={() => {
                  if (editingSplit !== 'validation') {
                    setEditingSplit('validation');
                  }
                }}
              >
                {editingSplit === 'validation' ? (
                  <div className="flex items-center gap-1">
                    <Input
                      ref={validationInputRef}
                      value={datasetSplit.validation}
                      onChange={(value) => {
                        handleSplitChange('validation', value);
                      }}
                      onBlur={() => {
                        setEditingSplit(null);
                      }}
                      step="1"
                      className="w-12 h-6 text-xs px-1 py-0 text-center"
                    />
                    <span className="text-xs font-medium text-black">%</span>
                  </div>
                ) : (
                  <span className="text-xs font-medium text-black">{datasetSplit.validation}%</span>
                )}
              </div>
              
              {/* Test section */}
              <div
                className="bg-green-500 flex items-center justify-center cursor-pointer hover:opacity-80 relative"
                style={{ width: `${datasetSplit.test}%` }}
                onClick={() => {
                  if (editingSplit !== 'test') {
                    setEditingSplit('test');
                  }
                }}
              >
                {editingSplit === 'test' ? (
                  <div className="flex items-center gap-1">
                    <Input
                      ref={testInputRef}
                      value={datasetSplit.test}
                      onChange={(value) => {
                        handleSplitChange('test', value);
                      }}
                      onBlur={() => {
                        setEditingSplit(null);
                      }}
                      step="1"
                      className="w-12 h-6 text-xs px-1 py-0 text-center"
                    />
                    <span className="text-xs font-medium text-white">%</span>
                  </div>
                ) : (
                  <span className="text-xs font-medium text-white">{datasetSplit.test}%</span>
                )}
              </div>
            </div>
          </div>
          )}
          
          {/* Labels */}
          {useDatasetSplit && (
          <div className="flex gap-4 text-xs text-black">
            <div className="flex items-center gap-2">
              <div className="w-4 h-4 bg-blue-500 border-2 border-black" />
              <span>Training ({datasetSplit.train}%)</span>
            </div>
            <div className="flex items-center gap-2">
              <div className="w-4 h-4 bg-yellow-500 border-2 border-black" />
              <span>Validation ({datasetSplit.validation}%)</span>
            </div>
            <div className="flex items-center gap-2">
              <div className="w-4 h-4 bg-green-500 border-2 border-black" />
              <span>Test ({datasetSplit.test}%)</span>
            </div>
          </div>
          )}
        </div>
      )}
    </div>
  );
}

