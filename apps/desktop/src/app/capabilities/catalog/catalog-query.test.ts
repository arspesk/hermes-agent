import { describe, expect, it } from 'vitest'

import type { CatalogEntry } from './catalog-data'
import { catalogCategories, type CatalogFacets, catalogSortOptions, catalogSources, EMPTY_FACETS, filterCatalog, installedFirst, sortCatalog } from './catalog-query'

const entry = (name: string, source: string) => ({ id: name, name, source, category: 'tools', tags: [], search: name }) as unknown as CatalogEntry

const facets = (sources: string[]): CatalogFacets => ({ sources, categories: [], tags: [], installedOnly: false, updatesOnly: false })

const plugins = [entry('a', 'community'), entry('b', 'user'), entry('c', 'verified'), entry('d', 'bundled'), entry('e', 'official')]

describe('plugin tier facet', () => {
  it('lists the tiers present in trust order and folds installed-only values in', () => {
    expect(catalogSources(plugins, 'plugins')).toEqual(['official', 'verified', 'community'])
    expect(catalogSources([entry('x', 'git'), entry('y', 'verified')], 'plugins')).toEqual(['verified', 'community'])
  })

  it('filters by the normalized tier', () => {
    const names = (sources: string[]) => filterCatalog(plugins, facets(sources), '', () => false, 'plugins').map(row => row.name)

    expect(names(['official'])).toEqual(['d', 'e'])
    expect(names(['community'])).toEqual(['a', 'b'])
    expect(names(['verified', 'official'])).toEqual(['c', 'd', 'e'])
  })

  it('keeps skills on their raw registry source', () => {
    const skills = [entry('s1', 'clawhub'), entry('s2', 'official'), entry('s3', 'clawhub')]

    expect(catalogSources(skills, 'skills')).toEqual(['clawhub', 'official'])
    expect(filterCatalog(skills, facets(['clawhub']), '', () => false, 'skills').map(row => row.name)).toEqual(['s1', 's3'])
  })
})

describe('installed-skill usage and updates', () => {
  const rows = [
    { ...entry('rare', 'local'), usage: 2 },
    { ...entry('feed', 'clawhub') },
    { ...entry('hot', 'hub'), usage: 40, updateAvailable: true },
    { ...entry('also', 'local'), usage: 2 }
  ] as CatalogEntry[]

  it('sorts by use count, most used first, ties A–Z, feed rows last', () => {
    expect(sortCatalog(rows, 'usage', 'skills').map(row => row.name)).toEqual(['hot', 'also', 'rare', 'feed'])
  })

  it('offers Most used only when something has been used', () => {
    const labels = { discover: 'd', usage: 'u', stars: 's', newest: 'n', updated: 'r', name: 'a' }

    expect(catalogSortOptions(rows, 'skills', labels).map(o => o.value)).toContain('usage')
    expect(catalogSortOptions([entry('x', 'local')], 'skills', labels).map(o => o.value)).not.toContain('usage')
  })

  it('narrows to entries with an update', () => {
    expect(filterCatalog(rows, { ...EMPTY_FACETS, updatesOnly: true }, '', () => true, 'skills').map(row => row.name)).toEqual(['hot'])
  })

  it('lifts installed entries ahead of the feed, each group in its order', () => {
    const installed = new Set(['rare', 'also'])

    expect(installedFirst(rows, row => installed.has(row.name)).map(row => row.name)).toEqual(['rare', 'also', 'feed', 'hot'])
  })
})

describe('category facet', () => {
  const row = (name: string, category: string, tags: string[] = []) =>
    ({ id: name, name, source: 'clawhub', category, categoryLabel: category, tags, search: name }) as unknown as CatalogEntry

  const rows = [
    row('own', 'advertising'),
    row('tagged', 'social-media', ['advertising', 'Advertising']),
    row('spaced', 'other', ['Ad Copy']),
    row('copy', 'ad-copy'),
    row('loose', 'voice', ['other']),
    row('plain', 'other')
  ]

  const names = (categories: string[], kind: 'skills' | 'plugins' = 'skills') =>
    filterCatalog(rows, { ...EMPTY_FACETS, categories }, '', () => false, kind).map(entry => entry.name)

  it('matches skills tagged with the category id, not only the ones filed under it', () => {
    expect(names(['advertising'])).toEqual(['own', 'tagged'])
    expect(names(['ad-copy'])).toEqual(['spaced', 'copy'])
  })

  it('never files a tagged skill under Other, and keeps plugins on their own category', () => {
    expect(names(['other'])).toEqual(['spaced', 'plain'])
    expect(names(['advertising'], 'plugins')).toEqual(['own'])
  })

  it('counts tagged skills on the chip, once each', () => {
    const counts = Object.fromEntries(catalogCategories(rows, 'skills').map(([key, meta]) => [key, meta.count]))

    expect(counts).toEqual({ advertising: 2, 'ad-copy': 2, 'social-media': 1, voice: 1, other: 2 })
    expect(Object.fromEntries(catalogCategories(rows, 'plugins').map(([key, meta]) => [key, meta.count])).advertising).toBe(1)
  })
})
