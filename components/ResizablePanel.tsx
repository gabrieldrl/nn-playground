'use client';

import React, { useState, useRef, useEffect } from 'react';

interface ResizablePanelProps {
  leftPanel: React.ReactNode;
  rightPanel: React.ReactNode;
  defaultWidth?: number;
  minWidth?: number;
  maxWidth?: number;
  storageKey?: string;
}

export default function ResizablePanel({
  leftPanel,
  rightPanel,
  defaultWidth = 384, // w-96 = 384px
  minWidth = 250,
  maxWidth = 800,
  storageKey = 'sidebar-width',
}: ResizablePanelProps) {
  // Start with default width to avoid hydration mismatch
  // Server and client must render the same initial value
  const [width, setWidth] = useState(defaultWidth);

  // Load persisted width after mount (client-side only)
  // This ensures server and client render the same HTML initially
  useEffect(() => {
    if (storageKey && typeof window !== 'undefined') {
      const saved = localStorage.getItem(storageKey);
      if (saved) {
        const parsed = parseInt(saved, 10);
        if (!isNaN(parsed) && parsed >= minWidth && parsed <= maxWidth) {
          setWidth(parsed);
        }
      }
    }
  }, [storageKey, minWidth, maxWidth]);

  const [isResizing, setIsResizing] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    // Save width to localStorage when it changes
    if (storageKey && typeof window !== 'undefined') {
      localStorage.setItem(storageKey, width.toString());
    }
  }, [width, storageKey]);

  const handleMouseDown = (e: React.MouseEvent) => {
    e.preventDefault();
    setIsResizing(true);
  };

  useEffect(() => {
    const handleMouseMove = (e: MouseEvent) => {
      if (!isResizing || !containerRef.current) return;

      const containerRect = containerRef.current.getBoundingClientRect();
      const newWidth = e.clientX - containerRect.left;

      // Clamp width between min and max
      const clampedWidth = Math.max(minWidth, Math.min(maxWidth, newWidth));
      setWidth(clampedWidth);
    };

    const handleMouseUp = () => {
      setIsResizing(false);
    };

    if (isResizing) {
      document.addEventListener('mousemove', handleMouseMove);
      document.addEventListener('mouseup', handleMouseUp);
    }

    return () => {
      document.removeEventListener('mousemove', handleMouseMove);
      document.removeEventListener('mouseup', handleMouseUp);
    };
  }, [isResizing, minWidth, maxWidth]);

  return (
    <div ref={containerRef} className="flex-1 flex overflow-hidden relative">
      {/* Left Panel */}
      <div
        className="bg-white border-r flex flex-col flex-shrink-0"
        style={{ width: `${width}px` }}
      >
        {leftPanel}
      </div>

      {/* Resizer Handle */}
      <div
        className="flex-shrink-0 cursor-col-resize relative"
        style={{ 
          width: '4px',
          userSelect: 'none',
        }}
        onMouseDown={handleMouseDown}
      >
        <div
          className={`absolute inset-y-0 left-1/2 -translate-x-1/2 w-1 bg-gray-300 hover:bg-blue-500 transition-colors ${
            isResizing ? 'bg-blue-500' : ''
          }`}
        />
      </div>

      {/* Right Panel */}
      <div className="flex-1 flex-shrink min-w-0">
        {rightPanel}
      </div>
    </div>
  );
}

