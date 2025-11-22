import React from 'react';
import { AlertTriangle, XCircle, CheckCircle2 } from 'lucide-react';
import { useNeuralNetworkStore } from '../lib/store/useNeuralNetworkStore';

export default function ProblemsPanel() {
    const validationErrors = useNeuralNetworkStore((state) => state.validationErrors);

    if (validationErrors.length === 0) return null;

    return (
        <div className="absolute bottom-4 right-[250px] z-50 w-96 bg-white border-2 border-red-600 flex flex-col max-h-48">
            <div className="bg-white px-3 py-1.5 border-b-2 border-red-600 flex items-center justify-between">
                <div className="flex items-center gap-2">
                    <XCircle className="w-3.5 h-3.5 text-red-600" />
                    <span className="text-xs font-bold uppercase tracking-wider text-red-600">Problems</span>
                    <span className="bg-red-600 text-white text-xs px-1.5 py-0.5 font-bold">
                        {validationErrors.length}
                    </span>
                </div>
            </div>

            <div className="overflow-y-auto p-2 space-y-1 bg-white">
                {validationErrors.map((error) => (
                    <div
                        key={error.id}
                        className="text-xs text-gray-700 leading-relaxed"
                    >
                        {error.message}
                    </div>
                ))}
            </div>
        </div>
    );
}
