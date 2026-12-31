import { afterEach, describe, expect, it, vi } from 'vitest'
import { compareActual, historyMonths, parseReadings, RequestGate, sriLankaToday, submitForecast, validateTarget, type Forecast } from './logic'

const forecast: Forecast = {
  target_month: '2025-01', target_month_number: 1, target_year: 2025,
  historical_months: [], estimate: 90, persistence: 100, difference: -10,
  warnings: [], limitations: '',
}

describe('forecast UI calculations', () => {
  afterEach(() => vi.unstubAllGlobals())
  it('crosses December and January correctly', () => {
    expect(historyMonths(2025, 1)).toEqual(['2024-07', '2024-08', '2024-09', '2024-10', '2024-11', '2024-12'])
  })
  it('defaults to Sri Lankan month and rejects incomplete history', () => {
    const instant = new Date('2026-12-31T19:00:00Z')
    expect(sriLankaToday(instant)).toEqual({ year: 2027, month: 1 })
    expect(() => validateTarget(2027, 1, instant)).not.toThrow()
    expect(() => validateTarget(2027, 2, instant)).toThrow()
  })
  it('invalidates requests when date or readings change', () => {
    const gate = new RequestGate()
    const first = gate.begin()
    gate.invalidate()
    expect(gate.isCurrent(first)).toBe(false)
    const second = gate.begin()
    expect(gate.isCurrent(second)).toBe(true)
  })
  it('keeps zero distinct from missing and rejects invalid numbers', () => {
    expect(parseReadings(['0', '1', '2', '3', '4', '5'])[0]).toBe(0)
    expect(() => parseReadings(['', '1', '2', '3', '4', '5'])).toThrow()
    expect(() => parseReadings(['-1', '1', '2', '3', '4', '5'])).toThrow()
  })
  it('compares a later actual bill without invalid percentages', () => {
    expect(compareActual(forecast, '95').closer).toBe('Tie')
    expect(compareActual(forecast, '90').errorReduction).toBe(100)
    expect(compareActual(forecast, '0').percentageError).toBeNull()
    expect(compareActual(forecast, '100').errorReduction).toBeNull()
  })
  it('sends the target and readings to the API and reports validation errors', async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce({ ok: true, json: async () => forecast })
      .mockResolvedValueOnce({ ok: false, json: async () => ({ detail: 'Historical month is incomplete.' }) })
    vi.stubGlobal('fetch', fetchMock)
    expect(await submitForecast(2025, 1, [0, 1, 2, 3, 4, 5])).toEqual(forecast)
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ target_year: 2025, target_month: 1, readings: [0, 1, 2, 3, 4, 5] })
    await expect(submitForecast(2025, 1, [0, 1, 2, 3, 4, 5])).rejects.toThrow('Historical month is incomplete.')
  })
})
