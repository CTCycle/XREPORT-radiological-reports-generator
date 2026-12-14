export const modelLabel = (modelRef: string): string =>
  modelRef.includes(':') ? modelRef.split(':').slice(1).join(':') : modelRef;

export function formatDate(value: string | null | undefined): string {
  if (!value) return 'Date not recorded';
  const parsed = new Date(value.includes('T') ? value : `${value.replace(' ', 'T')}Z`);
  return Number.isNaN(parsed.valueOf()) ? value : parsed.toLocaleString();
}

export const formatDuration = (value: number | null | undefined): string =>
  value === null || value === undefined ? 'Not recorded' : `${value.toFixed(1)} s`;

export const spaced = (value: string): string => value.replaceAll('_', ' ');
