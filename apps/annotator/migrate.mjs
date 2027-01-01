import { days, writeRows } from './storage.mjs'

export function migrate(directory) {
  for (const { filename, rows } of days(directory)) {
    let changed = false
    for (const row of rows) {
      const events = row.labels.filter(label => label !== 'noise' && label !== 'silence')
      if (events.length === row.labels.length) continue
      row.labels = events.length ? events : ['no_activity']
      changed = true
    }
    if (changed) writeRows(filename, rows)
  }
}

if (import.meta.main) migrate('data/annotations')
