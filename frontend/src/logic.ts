export type Forecast = {
  target_month: string
  target_month_number: number
  target_year: number
  historical_months: string[]
  estimate: number
  persistence: number
  difference: number
  warnings: string[]
  limitations: string
}

export function monthKey(year: number, month: number, offset = 0): string {
  const date = new Date(Date.UTC(year, month - 1 + offset, 1))
  return `${date.getUTCFullYear()}-${String(date.getUTCMonth() + 1).padStart(2, '0')}`
}

export function historyMonths(year: number, month: number): string[] {
  return Array.from({ length: 6 }, (_, i) => monthKey(year, month, i - 6))
}

export function sriLankaToday(now = new Date()): { year: number; month: number } {
  const parts = new Intl.DateTimeFormat('en-US', { timeZone: 'Asia/Colombo', year: 'numeric', month: 'numeric' }).formatToParts(now)
  return { year: Number(parts.find(part => part.type === 'year')?.value), month: Number(parts.find(part => part.type === 'month')?.value) }
}

export function validateTarget(year: number, month: number, now = new Date()): void {
  const today = sriLankaToday(now)
  if (!Number.isInteger(year) || !Number.isInteger(month) || month < 1 || month > 12 || year < 2000 || year > 2100 || year * 12 + month > today.year * 12 + today.month) {
    throw new Error('Choose this month or an earlier forecast month so all six readings are complete.')
  }
}

export class RequestGate {
  private version = 0
  invalidate(): void { this.version += 1 }
  begin(): number { return ++this.version }
  isCurrent(version: number): boolean { return version === this.version }
}

export function monthLabel(key: string): string {
  const [year, month] = key.split('-').map(Number)
  return new Intl.DateTimeFormat('en', { month: 'long', year: 'numeric', timeZone: 'UTC' })
    .format(new Date(Date.UTC(year, month - 1, 1)))
}

export function parseReadings(values: string[]): number[] {
  if (values.length !== 6 || values.some(value => value.trim() === '')) {
    throw new Error('Enter all six monthly consumption readings.')
  }
  return values.map(value => {
    const number = Number(value)
    if (!Number.isFinite(number) || number < 0) throw new Error('Use finite, nonnegative numbers for every month.')
    return number
  })
}

export type Comparison = {
  absoluteError: number
  percentageError: number | null
  persistenceError: number
  closer: 'Model' | 'Persistence' | 'Tie'
  errorReduction: number | null
}

export function compareActual(forecast: Forecast, input: string): Comparison {
  if (input.trim() === '') throw new Error('Enter the actual monthly consumption.')
  const actual = Number(input)
  if (!Number.isFinite(actual) || actual < 0) throw new Error('Actual consumption must be finite and nonnegative.')
  const absoluteError = Math.abs(actual - forecast.estimate)
  const persistenceError = Math.abs(actual - forecast.persistence)
  return {
    absoluteError,
    percentageError: actual === 0 ? null : 100 * absoluteError / actual,
    persistenceError,
    closer: absoluteError < persistenceError ? 'Model' : absoluteError > persistenceError ? 'Persistence' : 'Tie',
    errorReduction: persistenceError === 0 ? null : 100 * (persistenceError - absoluteError) / persistenceError,
  }
}

export async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(path)
  if (!response.ok) throw new Error(`Could not load ${path}.`)
  return response.json() as Promise<T>
}

export async function submitForecast(year: number, month: number, readings: number[]): Promise<Forecast> {
  const response = await fetch('/api/predict', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ target_year: year, target_month: month, readings }),
  })
  const data = await response.json()
  if (!response.ok) {
    const detail = data.detail
    const message = Array.isArray(detail) ? detail.map(item => item.msg).join(' ') : detail
    throw new Error(typeof message === 'string' ? message : 'The forecast could not be completed.')
  }
  return data as Forecast
}
