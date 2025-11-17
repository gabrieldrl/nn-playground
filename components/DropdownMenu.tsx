'use client';

import React, { useState, useEffect, useRef } from 'react';

export interface DropdownMenuItem {
  label: string;
  onClick: () => void;
  active?: boolean;
  showCheckmark?: boolean;
  className?: string;
  separator?: boolean;
  icon?: React.ReactNode;
  destructive?: 'red' | 'blue' | 'purple' | 'green'; // Color for destructive/highlighted items
  description?: React.ReactNode; // Optional description/subtitle rendered in smaller font below the label
}

interface DropdownMenuProps {
  trigger: React.ReactNode;
  items: DropdownMenuItem[];
  position?: 'top' | 'bottom' | 'left' | 'right';
  align?: 'start' | 'end' | 'center';
  className?: string;
  menuClassName?: string;
  containerClassName?: string;
}

export default function DropdownMenu({
  trigger,
  items,
  position = 'bottom',
  align = 'end',
  className = '',
  menuClassName = '',
  containerClassName = '',
}: DropdownMenuProps) {
  const [isOpen, setIsOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  // Close menu when clicking outside
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(event.target as Node)) {
        setIsOpen(false);
      }
    };

    if (isOpen) {
      document.addEventListener('mousedown', handleClickOutside);
      return () => document.removeEventListener('mousedown', handleClickOutside);
    }
  }, [isOpen]);

  // Determine dropdown position classes
  const getPositionClasses = () => {
    const positionClasses: Record<string, string> = {
      bottom: 'top-full mt-1',
      top: 'bottom-full mb-1',
      left: 'right-full mr-1',
      right: 'left-full ml-1',
    };

    const alignClasses: Record<string, string> = {
      start: position === 'bottom' || position === 'top' ? 'left-0' : 'top-0',
      end: position === 'bottom' || position === 'top' ? 'right-0' : 'bottom-0',
      center: position === 'bottom' || position === 'top' ? 'left-1/2 -translate-x-1/2' : 'top-1/2 -translate-y-1/2',
    };

    return `${positionClasses[position]} ${alignClasses[align]}`;
  };

  const handleItemClick = (item: DropdownMenuItem) => {
    item.onClick();
    setIsOpen(false);
  };

  // Determine if container should be full width
  const isFullWidth = containerClassName.includes('w-full');
  const containerBaseClass = isFullWidth ? 'relative block' : 'relative inline-block';
  const triggerWrapperClass = isFullWidth ? 'block w-full' : 'inline-block';
  
  return (
    <div ref={containerRef} className={`${containerBaseClass} ${containerClassName}`}>
      <div onClick={() => setIsOpen(!isOpen)} className={`${triggerWrapperClass} ${className}`}>
        {trigger}
      </div>
      {isOpen && (
        <div
          className={`absolute ${getPositionClasses()} bg-white border border-black shadow-lg z-10 ${isFullWidth ? 'w-full' : 'min-w-[200px]'} ${menuClassName}`}
        >
          {items.map((item, index) => {
            // Render separator before item if marked
            const elements: React.ReactNode[] = [];
            
            if (item.separator && index > 0) {
              elements.push(
                <div
                  key={`separator-${index}`}
                  className="border-t border-black"
                />
              );
            }

            // Render the button item
            // Add border-bottom to all items except the last one (unless it has a separator)
            const isLastItem = index === items.length - 1;
            const nextItem = index < items.length - 1 ? items[index + 1] : null;
            const hasBorder = !isLastItem && !nextItem?.separator;
            
            // Get hover classes based on destructive color
            const getHoverClasses = () => {
              if (!item.destructive) {
                return 'hover:bg-gray-100 text-black';
              }
              
              const colorMap = {
                red: 'hover:bg-red-50 hover:border-l-2 hover:border-l-red-500',
                blue: 'hover:bg-blue-50 hover:border-l-2 hover:border-l-blue-500',
                purple: 'hover:bg-purple-50 hover:border-l-2 hover:border-l-purple-500',
                green: 'hover:bg-green-50 hover:border-l-2 hover:border-l-green-500',
              };
              
              return `${colorMap[item.destructive]} text-black`;
            };

                elements.push(
                  <button
                    key={index}
                    onClick={() => handleItemClick(item)}
                    className={`w-full text-left px-3 py-2 text-sm flex items-start gap-2 ${
                      getHoverClasses()
                    } ${
                      hasBorder && !item.destructive ? 'border-b border-black' : ''
                    } ${
                      item.className || ''
                    } ${
                      item.active ? 'bg-blue-50 text-blue-700' : ''
                    }`}
                  >
                    {item.showCheckmark && item.active && <span className="mt-0.5">× </span>}
                    {item.icon && <span className="flex-shrink-0 mt-0.5">{item.icon}</span>}
                    <div className="flex-1 min-w-0">
                      <div className="font-medium">{item.label}</div>
                      {item.description && (
                        <div className="text-xs text-gray-600 mt-0.5 leading-relaxed">
                          {item.description}
                        </div>
                      )}
                    </div>
                  </button>
                );

            return elements;
          }).flat()}
        </div>
      )}
    </div>
  );
}

