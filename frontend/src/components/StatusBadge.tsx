import React from "react";
import { AlertTriangle, CheckCircle2, HelpCircle, ShieldAlert } from "lucide-react";
import { ValidationStatus } from "../types";

export const STATUS_META: Record<
  ValidationStatus,
  {
    bg: string;
    text: string;
    border: string;
    bar: string;
    icon: React.FC<{ className?: string }>;
    hint: string;
  }
> = {
  "Potentially Unexplored": {
    bg: "bg-emerald-50",
    text: "text-emerald-800",
    border: "border-emerald-200",
    bar: "bg-emerald-500",
    icon: CheckCircle2,
    hint: "No substantial prior solution found in searched literature",
  },
  "Partially Addressed": {
    bg: "bg-amber-50",
    text: "text-amber-800",
    border: "border-amber-200",
    bar: "bg-amber-500",
    icon: AlertTriangle,
    hint: "Related studies address portions; sub-aspects remain open",
  },
  "Already Addressed": {
    bg: "bg-rose-50",
    text: "text-rose-800",
    border: "border-rose-200",
    bar: "bg-rose-500",
    icon: ShieldAlert,
    hint: "Adversarial search uncovered prior literature addressing this gap",
  },
  "Insufficient Evidence": {
    bg: "bg-slate-100",
    text: "text-slate-700",
    border: "border-slate-300",
    bar: "bg-slate-400",
    icon: HelpCircle,
    hint: "Available abstracts/papers are inadequate for a reliable verdict",
  },
};

export const StatusBadge: React.FC<{ status: ValidationStatus }> = ({ status }) => {
  const meta = STATUS_META[status] || STATUS_META["Insufficient Evidence"];
  const Icon = meta.icon;
  return (
    <span
      title={meta.hint}
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${meta.bg} ${meta.text} ${meta.border}`}
    >
      <Icon className="h-3.5 w-3.5" />
      {status}
    </span>
  );
};
