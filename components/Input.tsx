'use client';

import React from 'react';

interface InputProps {
  value: number | string;
  onChange: (value: number) => void;
  onBlur?: () => void;
  disabled?: boolean;
  step?: string;
  min?: number;
  max?: number;
  className?: string;
  placeholder?: string;
}

const Input = React.forwardRef<HTMLInputElement, InputProps>(({
  value,
  onChange,
  onBlur,
  disabled = false,
  step = '0.001',
  min,
  max,
  className = '',
  placeholder,
}, ref) => {
  const [localValue, setLocalValue] = React.useState<string>(String(value));

  // Sync local value when external value changes
  React.useEffect(() => {
    setLocalValue(String(value));
  }, [value]);

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const inputValue = e.target.value;
    setLocalValue(inputValue);
    
    // Allow empty string during typing
    if (inputValue === '' || inputValue === '-') {
      return;
    }
    
    const numValue = parseFloat(inputValue);
    if (!isNaN(numValue)) {
      // Validate limits if provided
      if (min !== undefined && numValue < min) return;
      if (max !== undefined && numValue > max) return;
      onChange(numValue);
    }
  };

  const handleBlur = () => {
    // Validate and clean up on blur
    if (localValue === '' || localValue === '-') {
      onChange(0);
      setLocalValue('0');
    } else {
      const numValue = parseFloat(localValue);
      if (isNaN(numValue)) {
        onChange(0);
        setLocalValue('0');
      } else {
        onChange(numValue);
        setLocalValue(String(numValue));
      }
    }
    
    if (onBlur) {
      onBlur();
    }
  };

      return (
        <input
          ref={ref}
          type="text"
          inputMode="decimal"
          value={localValue}
          onChange={handleChange}
          onBlur={handleBlur}
          disabled={disabled}
          placeholder={placeholder}
          className={`w-full px-3 py-2 bg-white border-[1.5px] border-gray-500 text-black text-sm font-medium ${
            disabled ? 'bg-gray-100 cursor-not-allowed opacity-50' : ''
          } ${className}`}
        />
      );
    }
);

Input.displayName = 'Input';

export default Input;

