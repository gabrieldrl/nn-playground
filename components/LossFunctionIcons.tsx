'use client';

import React from 'react';

interface IconProps {
  className?: string;
}

export function MSEIcon({ className = 'w-4 h-4' }: IconProps) {
  return (
    <svg
      viewBox="0 0 45 14"
      fill="none"
      stroke="currentColor"
      strokeWidth="1"
      className={className}
    >
      {/* MSE: (y - ŷ)² */}
      <text x="1" y="11" fontSize="11" fill="currentColor" fontFamily="monospace" fontWeight="500">
        (y-ŷ)²
      </text>
    </svg>
  );
}

export function MAEIcon({ className = 'w-4 h-4' }: IconProps) {
  return (
    <svg
      viewBox="0 0 40 14"
      fill="none"
      stroke="currentColor"
      strokeWidth="1"
      className={className}
    >
      {/* MAE: |y - ŷ| */}
      <text x="1" y="11" fontSize="11" fill="currentColor" fontFamily="monospace" fontWeight="500">
        |y-ŷ|
      </text>
    </svg>
  );
}

export function BinaryCrossentropyIcon({ className = 'w-4 h-4' }: IconProps) {
  return (
    <svg
      viewBox="0 0 55 14"
      fill="none"
      stroke="currentColor"
      strokeWidth="1"
      className={className}
    >
      {/* Binary Crossentropy: -log(p) */}
      <text x="1" y="11" fontSize="11" fill="currentColor" fontFamily="monospace" fontWeight="500">
        -log(p)
      </text>
    </svg>
  );
}

export function ADAMIcon({ className = 'w-4 h-4' }: IconProps) {
  return (
    <svg
      viewBox="0 0 50 14"
      fill="none"
      stroke="currentColor"
      strokeWidth="1"
      className={className}
    >
      {/* ADAM: Adaptive Moment Estimation - represented as α·m/v */}
      <text x="1" y="11" fontSize="11" fill="currentColor" fontFamily="monospace" fontWeight="500">
        α·m/v
      </text>
    </svg>
  );
}

export function SGDIcon({ className = 'w-4 h-4' }: IconProps) {
  return (
    <svg
      viewBox="0 0 50 14"
      fill="none"
      stroke="currentColor"
      strokeWidth="1"
      className={className}
    >
      {/* SGD: θ = θ - α·∇θ */}
      <text x="1" y="11" fontSize="11" fill="currentColor" fontFamily="monospace" fontWeight="500">
        θ-α·∇θ
      </text>
    </svg>
  );
}

