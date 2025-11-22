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
    neuronData,
  } = useNeuralNetworkStore();

  // Count input and output neurons
  const inputNodes = nodes.filter(n => (n.data as any).type === 'input');
  const outputNodes = nodes.filter(n => (n.data as any).type === 'output');

  const hasNetwork = nodes.length > 0;
  const canDefineDataset = inputNodes.length > 0 && outputNodes.length > 0;


  // Parse CSV data into table format with support for arrays
  const parseCsvToTable = (csv: string): (number | number[])[][] => {
    if (!csv.trim()) return [];

    const lines = csv.trim().split('\n').filter(line => line.trim());
    const table: (number | number[])[][] = [];

    for (const line of lines) {
      // Smart splitting that respects brackets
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
          if (current.trim().startsWith('[')) {
            try {
              values.push(JSON.parse(current.trim()));
            } catch {
              values.push(0);
            }
          } else {
            const val = parseFloat(current.trim());
            values.push(isNaN(val) ? 0 : val);
          }
          current = '';
        } else {
          current += char;
        }
      }

      // Push last value
      if (current.trim().startsWith('[')) {
        try {
          values.push(JSON.parse(current.trim()));
        } catch {
          values.push(0);
        }
      } else {
        const val = parseFloat(current.trim());
        values.push(isNaN(val) ? 0 : val);
      }

      // Pad or truncate to match expected length
      const expectedLength = inputNodes.length + outputNodes.length;
      const row = Array(expectedLength).fill(0).map((_, i) => {
        // If the node expects a vector/sequence, we should initialize it as an array of zeros
        // Check if it's an input node
        if (i < inputNodes.length) {
          const node = inputNodes[i];
          const data = neuronData?.[node.id] || (node.data as any);
          const isSequence = data.isSequence ?? data.dataMode === 'sequence';
          const inputType = data.inputType || 'scalar';
          const len = isSequence ? (data.sequenceLength || 1) : 1;
          const dim = inputType === 'vector' ? (data.featureCount || 1) : 1;
          const totalSize = len * dim;

          // If incoming value is already an array, use it (and pad/truncate?)
          // If incoming value is scalar, maybe wrap it?
          // Or if we are parsing a flat CSV line that doesn't have brackets?
          // Current parseCsvToTable splits by commas (and brackets).

          const val = values[i];
          if (Array.isArray(val)) {
            // It's already an array, just ensure size
            if (val.length !== totalSize) {
              // Resize logic
              if (val.length < totalSize) return [...val, ...Array(totalSize - val.length).fill(0)];
              return val.slice(0, totalSize);
            }
            return val;
          } else {
            // Scalar value for a vector/sequence node?
            if (totalSize > 1) {
              // Initialize array with this value (broadcast? or just first element?)
              const arr = Array(totalSize).fill(0);
              if (val !== undefined) arr[0] = val;
              return arr;
            }
            return val !== undefined ? val : 0;
          }
        } else {
          // Output node
          const val = values[i];
          // Simplified logic for outputs (similar check could be added)
          return val !== undefined ? val : 0;
        }
      });

      table.push(row);
    }

    return table;
  };

  // Convert table back to CSV
  const tableToCsv = (table: (number | number[])[][]): string => {
    return table.map(row =>
      row.map(val => Array.isArray(val) ? JSON.stringify(val) : val).join(',')
    ).join('\n');
  };

  // Initialize table state from CSV
  const [tableData, setTableData] = useState<(number | number[])[][]>(() => {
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
      const totalRows = tableData.filter(row => row.some(v => (Array.isArray(v) ? v.length > 0 : v !== 0))).length;
      if (totalRows === 0) return () => 'train' as DatasetType;

      const trainEnd = Math.floor((datasetSplit.train / 100) * totalRows);
      const validationEnd = trainEnd + Math.floor((datasetSplit.validation / 100) * totalRows);

      return (rowIndex: number): DatasetType => {
        const nonEmptyRowIndex = tableData.slice(0, rowIndex + 1).filter(row => row.some(v => (Array.isArray(v) ? v.length > 0 : v !== 0))).length - 1;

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
        if (row.some(v => (Array.isArray(v) ? v.length > 0 : v !== 0))) {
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
  }, [csvData, inputNodes.length, outputNodes.length, neuronData]);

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
            // If the target node is now a sequence/vector, we might need to convert scalar to array
            // or array to resized array.
            let newVal = val;

            // Get node definition
            let node;
            let isInput = true;
            if (idx < inputNodes.length) {
              node = inputNodes[idx];
            } else {
              node = outputNodes[idx - inputNodes.length];
              isInput = false;
            }

            const data = neuronData?.[node.id] || (node.data as any);
            const isSequence = data.isSequence ?? data.dataMode === 'sequence';
            const inputType = data.inputType || 'scalar';
            const len = isSequence ? (data.sequenceLength || 1) : 1;
            const dim = inputType === 'vector' ? (data.featureCount || 1) : 1;
            const totalSize = len * dim;

            if (totalSize > 1) {
              // Expecting array
              if (Array.isArray(val)) {
                // Resize if needed
                if (val.length !== totalSize) {
                  const arr = Array(totalSize).fill(0);
                  val.forEach((v, i) => { if (i < totalSize) arr[i] = v; });
                  newVal = arr;
                }
              } else {
                // Convert scalar to array (broadcast or first element?)
                // Usually initialized to 0s
                const arr = Array(totalSize).fill(0);
                if (val !== undefined && typeof val === 'number') arr[0] = val;
                newVal = arr;
              }
            } else {
              // Expecting scalar
              if (Array.isArray(val)) {
                newVal = val[0] || 0;
              }
            }

            newRow[idx] = newVal;
          }
        });
        return newRow;
      });

      return updatedTable;
    });
  }, [inputNodes.length, outputNodes.length, neuronData]);

  // Sync table data to CSV when it changes
  useEffect(() => {
    const csv = tableToCsv(tableData);
    if (csv !== csvData) {
      setCsvData(csv);
    }

    // Parse and update parsed dataset
    if (tableData.length > 0 && inputNodes.length > 0 && outputNodes.length > 0) {
      const parsed: { inputs: (number | number[])[][]; outputs: (number | number[])[][] } = {
        inputs: [],
        outputs: [],
      };

      for (const row of tableData) {
        const inputs = row.slice(0, inputNodes.length);
        const outputs = row.slice(inputNodes.length);

        // Only add if row has valid data
        if (inputs.some(v => (Array.isArray(v) ? v.length > 0 : v !== 0)) || outputs.some(v => (Array.isArray(v) ? v.length > 0 : v !== 0))) {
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

  // Calculate flat column structure for rendering (sub-columns for sequences)
  const columnStructure = useMemo(() => {
    const structure: {
      header: string;
      nodeId: string;
      nodeIndex: number; // Index in the row array
      subIndex: number; // Index within the array value (or -1 for scalar)
      isInput: boolean;
    }[] = [];

    // Inputs
    inputNodes.forEach((node, idx) => {
      const data = neuronData?.[node.id] || (node.data as any);

      // Get explicit shape from neuron data (using new properties with fallbacks)
      const isSequence = data.isSequence ?? data.dataMode === 'sequence';
      const inputType = data.inputType || 'scalar';

      const sequenceLength = isSequence ? (data.sequenceLength || 1) : 1;
      const vectorSize = inputType === 'vector' ? (data.featureCount || 1) : 1;

      // Generate columns: Outer loop = Time Steps, Inner loop = Vector Features
      // Naming convention: 
      // Scalar: node[t]
      // Vector: node[t][f]
      // Static Vector: node[f]

      for (let t = 0; t < sequenceLength; t++) {
        for (let f = 0; f < vectorSize; f++) {
          let header = node.id;

          if (isSequence) {
            header += `[t=${t}]`;
          }

          if (inputType === 'vector') {
            header += `[f=${f}]`;
          }

          structure.push({
            header,
            nodeId: node.id,
            nodeIndex: idx,
            // If vector or sequence, we treat the internal value as an array [t*dim + f]
            // Wait, parseCsvToTable stores inputs as either number or number[] (for raw bracket input)
            // But our table editing logic splits this into multiple columns.
            // We need a consistent way to map Table Column -> internal structure.

            // Current parseCsvToTable logic:
            // It splits the CSV line into values.
            // It groups them into [Input1, Input2, Output1].
            // Input1 might be a scalar OR an array (if the CSV had brackets).

            // PROPOSED CHANGE:
            // We want the UI to present flat columns.
            // But the internal `tableData` state stores it as row[nodeIndex] = value.
            // Value can be number (scalar) or number[] (vector/sequence).

            // So, subIndex should map to the flattened index within that node's data array.
            subIndex: (sequenceLength === 1 && vectorSize === 1) ? -1 : (t * vectorSize + f),
            isInput: true
          });
        }
      }
    });

    // Outputs
    outputNodes.forEach((node, idx) => {
      // Same logic for outputs (assuming they might be sequences/vectors too in future?)
      // For now outputs are usually scalar [1] or static vector [N] (from Flatten)
      // Let's check the output shape using our new inference tool?
      // No, we can't call the hook inside callback easily.
      // Let's rely on node.data for now.
      // Outputs in this app are currently simple scalars usually.
      // But if the output node follows a Recurrent node directly, it might be a sequence?
      // Let's assume scalar output for now to match existing logic, 
      // OR support simple sequence if defined on the node (which it isn't usually).

      // Existing logic supported sequence output if 'dataMode' was sequence.
      const data = neuronData?.[node.id] || (node.data as any);
      const isSequence = data.dataMode === 'sequence';
      const length = isSequence ? (data.sequenceLength || 1) : 1;
      const globalIdx = inputNodes.length + idx;

      for (let i = 0; i < length; i++) {
        structure.push({
          header: isSequence ? `${node.id}[t=${i}]` : node.id,
          nodeId: node.id,
          nodeIndex: globalIdx,
          subIndex: length > 1 ? i : -1,
          isInput: false
        });
      }
    });

    return structure;
  }, [inputNodes, outputNodes, neuronData]);

  // Track cell editing state to allow typing strings before parsing
  const [editingCell, setEditingCell] = useState<{
    rowIndex: number;
    colIndex: number;
    value: string;
  } | null>(null);

  const handleCellChange = (rowIndex: number, visualColIndex: number, value: string) => {
    // Just update the editing state
    setEditingCell({ rowIndex, colIndex: visualColIndex, value });
  };

  // Helper to get updated table data without setting state immediately
  const getUpdatedTable = (
    currentTable: (number | number[])[][],
    editState: { rowIndex: number; colIndex: number; value: string }
  ) => {
    const { rowIndex, colIndex: visualColIndex, value } = editState;
    const colDef = columnStructure[visualColIndex];

    const { nodeIndex, subIndex } = colDef;

    return currentTable.map((row, rIdx) => {
      if (rIdx === rowIndex) {
        const newRow = [...row];
        const currentValue = newRow[nodeIndex];

        const parsedValue = value === '' || value === '-' ? 0 : parseFloat(value);
        const finalValue = isNaN(parsedValue) ? 0 : parsedValue;

        if (subIndex >= 0) {
          // Update array element
          let arr = Array.isArray(currentValue) ? [...currentValue] : [];

          // Pad if needed
          const maxSubIndex = columnStructure
            .filter(c => c.nodeIndex === nodeIndex)
            .reduce((max, c) => Math.max(max, c.subIndex), 0);

          if (arr.length <= maxSubIndex) {
            const newArr = Array(maxSubIndex + 1).fill(0);
            arr.forEach((v, i) => newArr[i] = v);
            arr = newArr;
          }

          arr[subIndex] = finalValue;
          newRow[nodeIndex] = arr;
        } else {
          // Update scalar
          newRow[nodeIndex] = finalValue;
        }
        return newRow;
      }
      return row;
    });
  };

  const handleCellBlur = () => {
    if (!editingCell) return;

    const newTable = getUpdatedTable(tableData, editingCell);

    setTableData(newTable);
    setEditingCell(null);
  };

  const isRowEmpty = (row: (number | number[])[]): boolean => {
    return row.every(val => (Array.isArray(val) ? val.length === 0 : val === 0));
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>, rowIndex: number, visualColIndex: number) => {
    // const totalCols = inputNodes.length + outputNodes.length;
    const totalCols = columnStructure.length; // Use visual columns count
    const input = e.currentTarget;
    const isEmpty = input.value === '' || input.value === '0';

    // Commit on Enter
    if (e.key === 'Enter') {
      handleCellBlur();
      // Move to next row same column
      const nextRowIndex = rowIndex + 1;
      if (nextRowIndex < tableData.length) {
        setTimeout(() => {
          const nextInput = document.querySelector(
            `input[data-row="${nextRowIndex}"][data-col="${visualColIndex}"]`
          ) as HTMLInputElement;
          if (nextInput) {
            nextInput.focus();
            nextInput.select();
          }
        }, 0);
      } else {
        // Add new row logic could go here
      }
      return;
    }

    if (e.key === 'Tab') {
      e.preventDefault();

      // Calculate new table state immediately if we are editing
      let nextTableData = tableData;
      if (editingCell) {
        nextTableData = getUpdatedTable(tableData, editingCell);
        // We will set this state either alone or combined with new row
        setEditingCell(null); // Prevent blur handler from acting
      }

      const isLastCell = visualColIndex === totalCols - 1;

      if (isLastCell) {
        // Move to first cell of next row, or create new row
        const nextRowIndex = rowIndex + 1;
        if (nextRowIndex >= nextTableData.length) {
          // Add new row
          // const newRow = Array(totalCols).fill(0); // Wait, totalCols here is visual.
          // We need to construct a row matching the data structure (parsedDataset format)
          const expectedLength = inputNodes.length + outputNodes.length;
          const newRow = Array(expectedLength).fill(0);

          setTableData([...nextTableData, newRow]);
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
          setTableData(nextTableData);

          setTimeout(() => {
            const nextInput = document.querySelector(
              `input[data-row="${nextRowIndex}"][data-col="0"]`
            ) as HTMLInputElement;
            if (nextInput) {
              nextInput.focus();
              nextInput.select();
            }
          }, 0);
        }
      } else {
        // Move to next cell
        setTableData(nextTableData);

        setTimeout(() => {
          const nextInput = document.querySelector(
            `input[data-row="${rowIndex}"][data-col="${visualColIndex + 1}"]`
          ) as HTMLInputElement;
          if (nextInput) {
            nextInput.focus();
            nextInput.select();
          }
        }, 0);
      }
    } else if (e.key === 'Backspace' && isEmpty) {
      // Handle backspace navigation/deletion
      // Only prevent default if we are committing a deletion action

      // Commit before action? Maybe not needed for backspace navigation on empty cell.

      const isFirstCell = visualColIndex === 0;

      if (isFirstCell) {
        // Row deletion logic...
        const currentRow = tableData[rowIndex];
        const shouldDeleteRow = isRowEmpty(currentRow) && tableData.length > 1;

        if (shouldDeleteRow) {
          e.preventDefault(); // Prevent backspace from navigating back in browser
          setTableData(prevTable => {
            const newTable = prevTable.filter((_, idx) => idx !== rowIndex);
            const expectedLength = inputNodes.length + outputNodes.length;
            // Ensure at least one row exists
            if (newTable.length === 0) {
              return [[...Array(expectedLength).fill(0)]];
            }
            return newTable;
          });

          // Focus...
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
          e.preventDefault();
          // Move to previous row
          const prevRowIndex = rowIndex - 1;
          const prevInput = document.querySelector(
            `input[data-row="${prevRowIndex}"][data-col="${totalCols - 1}"]`
          ) as HTMLInputElement;
          if (prevInput) {
            prevInput.focus();
            prevInput.select();
          }
        }
      } else {
        e.preventDefault();
        // Move to previous cell in same row
        const prevInput = document.querySelector(
          `input[data-row="${rowIndex}"][data-col="${visualColIndex - 1}"]`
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
              {tableData.filter(row => row.some(v => (Array.isArray(v) ? v.length > 0 : v !== 0))).length} sample{tableData.filter(row => row.some(v => (Array.isArray(v) ? v.length > 0 : v !== 0))).length !== 1 ? 's' : ''}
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
                {columnStructure.map((col, index) => (
                  <th
                    key={`${col.isInput ? 'input' : 'output'}-${col.nodeId}-${col.subIndex}`}
                    className="border-2 border-gray-500 px-3 py-2 text-xs font-medium text-black text-left"
                  >
                    <span className={`inline border-b ${col.isInput ? 'border-purple-500' : 'border-blue-500'} border-b-[1.5px]`}>
                      {col.isInput ? (
                        <ArrowDown className="w-3 h-3 inline mr-1 text-black align-text-bottom" />
                      ) : (
                        <ArrowUp className="w-3 h-3 inline mr-1 text-black align-text-bottom" />
                      )}
                      {col.header}
                    </span>{' '}
                    {col.isInput ? 'Input' : 'Output'}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {tableData.map((row, rowIndex) => {
                const datasetType = getRowDatasetType(rowIndex);
                const isRowEmpty = row.every(v => (Array.isArray(v) ? v.length === 0 : v === 0));
                const bgColor = isRowEmpty || !useDatasetSplit
                  ? 'bg-white'
                  : datasetType === 'train'
                    ? 'bg-blue-100'
                    : datasetType === 'validation'
                      ? 'bg-yellow-100'
                      : 'bg-green-100';

                return (
                  <tr key={rowIndex} className={bgColor}>
                    {columnStructure.map((col, visualColIndex) => {
                      const { nodeIndex, subIndex } = col;
                      // Extract value
                      const rawValue = row[nodeIndex];
                      let displayValue: number = 0;

                      if (subIndex >= 0) {
                        if (Array.isArray(rawValue) && rawValue.length > subIndex) {
                          displayValue = rawValue[subIndex] as number;
                        } else {
                          displayValue = 0;
                        }
                      } else {
                        displayValue = typeof rawValue === 'number' ? rawValue : 0;
                      }

                      // Check if currently editing this cell
                      const isEditing = editingCell?.rowIndex === rowIndex && editingCell?.colIndex === visualColIndex;
                      // Always show 0 if value is 0, don't rely on placeholder
                      const inputValue = isEditing ? editingCell.value : String(displayValue);

                      return (
                        <td
                          key={visualColIndex}
                          className="border-2 border-gray-500 p-0"
                        >
                          <input
                            type="text"
                            inputMode="text"
                            value={inputValue}
                            onChange={(e) => handleCellChange(rowIndex, visualColIndex, e.target.value)}
                            onBlur={handleCellBlur}
                            onKeyDown={(e) => handleKeyDown(e, rowIndex, visualColIndex)}
                            data-row={rowIndex}
                            data-col={visualColIndex}
                            onFocus={(e) => {
                              if (inputValue === '0') {
                                e.target.select();
                              }
                            }}
                            className={`w-full px-3 py-2 border-0 text-black text-sm font-mono focus:outline-none focus:ring-2 focus:ring-blue-500 ${isRowEmpty ? 'bg-white' : 'bg-transparent'
                              }`}
                            placeholder="0"
                          />
                        </td>
                      );
                    })}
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

