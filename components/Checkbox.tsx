'use client';

import React from 'react';

interface CheckboxProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  disabled?: boolean;
  className?: string;
}

export default function Checkbox({
  checked,
  onChange,
  label,
  disabled = false,
  className = '',
}: CheckboxProps) {
  const handleClick = () => {
    if (!disabled) {
      onChange(!checked);
    }
  };

  return (
    <div
      className={`flex items-center gap-2 ${disabled ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'} ${className}`}
      onClick={handleClick}
    >
      <div
        className={`w-4 h-4 bg-white border-2 border-gray-500 flex items-center justify-center ${
          disabled ? 'cursor-not-allowed' : 'cursor-pointer'
        }`}
      >
        {checked && (
          <div className="w-2 h-2 bg-gray-500 border border-gray-500" />
        )}
      </div>
      <label className={`text-sm text-black font-medium select-none ${
        disabled ? 'cursor-not-allowed' : 'cursor-pointer'
      }`}>
        {label}
      </label>
    </div>
  );
}

