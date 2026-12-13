const GIB = 1024 ** 3;
const MIB = 1024 ** 2;
const KIB = 1024;

export function formatBytes(bytes: number): string {
  if (bytes >= GIB) return `${(bytes / GIB).toFixed(2)} GiB`;
  if (bytes >= MIB) return `${(bytes / MIB).toFixed(1)} MiB`;
  if (bytes >= KIB) return `${(bytes / KIB).toFixed(1)} KiB`;
  return `${bytes} B`;
}

export function formatMib(mib: number): string {
  if (Math.abs(mib) >= 1024) return `${(mib / 1024).toFixed(2)} GiB`;
  return `${mib.toFixed(0)} MiB`;
}

export function formatParams(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} K`;
  return String(n);
}

export function formatInt(n: number): string {
  return n.toLocaleString("tr-TR");
}

export function formatCtx(n: number): string {
  if (n >= 1024 && n % 1024 === 0) return `${n / 1024}K`;
  return formatInt(n);
}
