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

export function BinaryStepIcon({ className = 'w-4 h-4' }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      className={className}
    >
      {/* Binary Step: horizontal line at bottom, then vertical jump to horizontal line at top */}
      <path
        d="M 2 20 L 12 20 L 12 4 L 22 4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function TanhIcon({ className = 'w-4 h-4' }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      className={className}
    >
      {/* Tanh: Clean S-shaped curve from (-1) to (1) */}
      <path
        d="M 3 18 Q 8 18 12 12 Q 16 6 21 6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      {/* Horizontal asymptotes at y=18 and y=6 */}
      <line x1="1" y1="18" x2="3" y2="18" strokeLinecap="round" />
      <line x1="21" y1="6" x2="23" y2="6" strokeLinecap="round" />
    </svg>
  );
}

export function SoftmaxIcon({ className = 'w-4 h-4' }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      className={className}
    >
      {/* Softmax: Probability distribution bars of different heights */}
      <rect x="3" y="14" width="3" height="6" fill="currentColor" />
      <rect x="8" y="8" width="3" height="12" fill="currentColor" />
      <rect x="13" y="11" width="3" height="9" fill="currentColor" />
      <rect x="18" y="5" width="3" height="15" fill="currentColor" />
    </svg>
  );
}

export function LeakyReluIcon({ className = 'w-4 h-4' }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      className={className}
    >
      {/* Leaky ReLU: Small slope instead of flat, then linear increase */}
      <path
        d="M 2 18 L 12 14 L 22 4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

