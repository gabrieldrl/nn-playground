'use client';

import React from 'react';

interface IconProps {
  className?: string;
}

export function ReLUIcon({ className = 'w-4 h-4' }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      className={className}
    >
      {/* ReLU: flat at bottom for negative x, then linear increase */}
      <path
        d="M 2 20 L 12 20 L 22 4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function SigmoidIcon({ className = 'w-4 h-4' }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      className={className}
    >
      {/* Sigmoid: S-shaped curve - flat at bottom, curves up in middle, flat at top */}
      <path
        d="M 2 20 L 4 20 Q 8 20 10 16 Q 12 12 12 12 Q 12 12 14 8 Q 16 4 20 4 L 22 4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function LinearIcon({ className = 'w-4 h-4' }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      className={className}
    >
      {/* Linear: straight diagonal line */}
      <path
        d="M 2 20 L 22 4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

