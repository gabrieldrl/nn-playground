'use client';

import React from 'react';

interface ButtonProps {
  children: React.ReactNode;
  onClick?: () => void;
  icon?: React.ReactNode;
  variant?: 'blue' | 'purple' | 'green' | 'red' | 'gray';
  className?: string;
  disabled?: boolean;
  type?: 'button' | 'submit' | 'reset';
  fullWidth?: boolean;
  textAlign?: 'left' | 'center' | 'right';
}

export default function Button({
  children,
  onClick,
  icon,
  variant = 'gray',
  className = '',
  disabled = false,
  type = 'button',
  fullWidth = false,
  textAlign = 'center',
}: ButtonProps) {
  const colorMap = {
    blue: 'border-blue-500 hover:bg-blue-50',
    purple: 'border-purple-500 hover:bg-purple-50',
    green: 'border-green-500 hover:bg-green-50',
    red: 'border-red-500 hover:bg-red-50',
    gray: 'border-gray-500 hover:bg-gray-50',
  };

  const handleClick = (e: React.MouseEvent<HTMLButtonElement>) => {
    if (onClick) {
      onClick();
      e.preventDefault(); // Prevent default only if we have a custom onClick
      e.stopPropagation(); // Stop propagation for custom handlers
    }
    // If no onClick, let the event bubble up to parent Link for navigation
  };

  const alignClasses = {
    left: 'justify-start',
    center: 'justify-center',
    right: 'justify-end',
  };

  return (
    <button
      type={type}
      onClick={handleClick}
      disabled={disabled}
      className={`px-3 py-2 bg-white border-2 ${colorMap[variant]} text-black text-sm font-medium flex items-center gap-2 ${alignClasses[textAlign]} ${
        fullWidth ? 'w-full' : ''
      } ${className} ${
        disabled ? 'opacity-50 cursor-not-allowed' : ''
      }`}
    >
      {icon && <span className="flex-shrink-0">{icon}</span>}
      <span>{children}</span>
    </button>
  );
}

