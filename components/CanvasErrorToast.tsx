import React, { useEffect } from 'react';
import { AlertCircle, X } from 'lucide-react';

interface CanvasErrorToastProps {
    message: string | null;
    onClose: () => void;
}

export default function CanvasErrorToast({ message, onClose }: CanvasErrorToastProps) {
    useEffect(() => {
        if (message) {
            const timer = setTimeout(() => {
                onClose();
            }, 4000); // Auto-hide after 4 seconds
            return () => clearTimeout(timer);
        }
    }, [message, onClose]);

    if (!message) return null;

    return (
        <div className="absolute bottom-8 left-1/2 transform -translate-x-1/2 z-50 animate-in fade-in slide-in-from-bottom-4 duration-300">
            <div className="bg-red-50 border border-red-200 text-red-800 px-4 py-3 rounded-lg shadow-lg flex items-center gap-3 max-w-md">
                <AlertCircle className="w-5 h-5 flex-shrink-0 text-red-600" />
                <span className="text-sm font-medium">{message}</span>
                <button
                    onClick={onClose}
                    className="ml-auto p-1 hover:bg-red-100 rounded-full transition-colors"
                >
                    <X className="w-4 h-4 text-red-600" />
                </button>
            </div>
        </div>
    );
}
