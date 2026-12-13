import type { ReactNode } from "react";

export function Card({
  title,
  children,
  className = "",
  right,
}: {
  title?: string;
  children: ReactNode;
  className?: string;
  right?: ReactNode;
}) {
  return (
    <section className={`rounded-xl border border-line bg-panel p-4 sm:p-5 ${className}`}>
      {title ? (
        <div className="mb-3 flex items-center justify-between gap-3">
          <h2 className="text-sm font-semibold tracking-wide text-muted uppercase">{title}</h2>
          {right}
        </div>
      ) : null}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="min-w-0 rounded-lg bg-panel2 px-3 py-2.5">
      <div className="text-xs text-muted">{label}</div>
      <div className="truncate text-base font-semibold" title={typeof value === "string" ? value : undefined}>
        {value}
      </div>
      {hint ? <div className="truncate text-xs text-muted">{hint}</div> : null}
    </div>
  );
}

export function Notice({
  kind,
  children,
}: {
  kind: "warn" | "bad" | "good" | "info";
  children: ReactNode;
}) {
  const cls = {
    warn: "bg-warnbg text-warn border-warn/40",
    bad: "bg-badbg text-bad border-bad/40",
    good: "bg-goodbg text-good border-good/40",
    info: "bg-panel2 text-muted border-line",
  }[kind];
  return <div className={`rounded-lg border px-3 py-2 text-sm ${cls}`}>{children}</div>;
}
