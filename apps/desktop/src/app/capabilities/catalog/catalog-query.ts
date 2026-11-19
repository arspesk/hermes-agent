import { sortCatalogPlugins } from '@hermes/shared'

import { PLUGIN_TIER_ORDER, pluginTier } from './catalog-curation'
import { type CatalogEntry, type CatalogKind, UNCATEGORIZED } from './catalog-data'
import type { FacetRow } from './catalog-filters'

export type CatalogSort = 'discover' | 'usage' | 'stars' | 'newest' | 'updated' | 'name'

export interface CatalogFacets {
  sources: string[]
  categories: string[]
  tags: string[]
  installedOnly: boolean
  updatesOnly: boolean
}

export const EMPTY_FACETS: CatalogFacets = { sources: [], categories: [], tags: [], installedOnly: false, updatesOnly: false }

/** Facet value an entry files under: the normalized tier for plugins, the registry for skills. */
export const facetSource = (entry: CatalogEntry, kind: CatalogKind) => (kind === 'plugins' ? pluginTier(entry) : entry.source)

/** Source facet rows; for plugins, the tiers present, in trust order. */
export function catalogSources(entries: CatalogEntry[], kind: CatalogKind) {
  const present = new Set(entries.map(entry => facetSource(entry, kind)))

  return kind === 'plugins' ? PLUGIN_TIER_ORDER.filter(tier => present.has(tier)) : [...present]
}

/** Catch-all categories a tag never files an entry under. */
const OPEN_CATEGORIES = new Set(['other', UNCATEGORIZED])
const tagCategoryCache = new WeakMap<CatalogEntry, string[]>()

/** Category ids an entry's tags name besides its own, in the feed's id form (`Ad Copy` → `ad-copy`). */
function tagCategories(entry: CatalogEntry) {
  let ids = tagCategoryCache.get(entry)

  if (!ids) {
    const own = entry.category
    ids = [...new Set(entry.tags.map(tag => tag.trim().toLowerCase().replace(/[\s_]+/g, '-')))].filter(id => id !== own && !OPEN_CATEGORIES.has(id))
    tagCategoryCache.set(entry, ids)
  }

  return ids
}

/** Whether an entry files under one of `categories`: its own, or for skills a tag naming one.
 *  The feed keeps a pack's declared category even for a single skill, so "advertising" holds
 *  one row while twenty more carry the tag under Social Media or Other. */
export const inCategory = (entry: CatalogEntry, categories: string[], kind: CatalogKind) =>
  categories.includes(entry.category) || (kind === 'skills' && tagCategories(entry).some(id => categories.includes(id)))

/** Category facet rows with counts, A–Z with "Other" last; counts match `inCategory`. */
export function catalogCategories(entries: CatalogEntry[], kind: CatalogKind) {
  const values = new Map<string, { label: string; count: number }>()

  for (const entry of entries) {
    values.set(entry.category, { label: entry.categoryLabel, count: (values.get(entry.category)?.count ?? 0) + 1 })
  }

  if (kind === 'skills') {
    for (const entry of entries) {
      for (const id of tagCategories(entry)) {
        const row = values.get(id)

        if (row) {
          row.count += 1
        }
      }
    }
  }

  return [...values].sort((a, b) => categoryRank(a) - categoryRank(b) || a[1].label.localeCompare(b[1].label))
}

const categoryRank = (row: [string, { label: string }]) => (row[0] === 'other' || row[1].label.toLowerCase() === 'other' ? 1 : 0)

/** The most common tags plus whatever is selected; search covers the long tail. */
export function catalogTags(entries: CatalogEntry[], selected: string[], limit: number): FacetRow[] {
  const counts = new Map<string, number>()

  for (const entry of entries) {
    for (const value of new Set(entry.tags)) {
      counts.set(value, (counts.get(value) ?? 0) + 1)
    }
  }

  const ranked = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
  const shown = new Set([...ranked.slice(0, limit).map(([value]) => value), ...selected])

  return ranked.filter(([value]) => shown.has(value)).map(([value, count]) => ({ value, label: value, count }))
}

/** Facets combine as AND across groups and OR within one. */
export function filterCatalog(
  entries: CatalogEntry[],
  facets: CatalogFacets,
  query: string,
  isInstalled: (entry: CatalogEntry) => boolean,
  kind: CatalogKind
) {
  const { sources, categories, tags, installedOnly, updatesOnly } = facets

  return entries.filter(
    entry =>
      (!sources.length || sources.includes(facetSource(entry, kind))) &&
      (!categories.length || inCategory(entry, categories, kind)) &&
      (!tags.length || tags.some(tag => entry.tags.includes(tag))) &&
      (!installedOnly || isInstalled(entry)) &&
      (!updatesOnly || Boolean(entry.updateAvailable)) &&
      (!query || entry.search.includes(query))
  )
}

/** Returns a new array; `discover` keeps the feed's curated order. */
export function sortCatalog(entries: CatalogEntry[], sort: CatalogSort, kind: CatalogKind) {
  if (sort === 'discover') {
    return entries
  }

  if (kind === 'plugins' && sort !== 'name' && sort !== 'usage') {
    return sortCatalogPlugins(entries, sort)
  }

  if (sort === 'usage') {
    return [...entries].sort((a, b) => (b.usage ?? -1) - (a.usage ?? -1) || a.name.localeCompare(b.name))
  }

  if (sort === 'name') {
    return [...entries].sort((a, b) => a.name.localeCompare(b.name))
  }

  if (sort === 'stars') {
    return [...entries].sort((a, b) => (b.stars ?? -1) - (a.stars ?? -1) || a.name.localeCompare(b.name))
  }

  const field = sort === 'newest' ? 'addedAt' : 'updatedAt'
  const time = new Map(entries.map(entry => [entry.id, Date.parse(entry[field] ?? '') || 0]))

  return [...entries].sort((a, b) => time.get(b.id)! - time.get(a.id)! || a.name.localeCompare(b.name))
}

/** Installed entries first, each group in its own order. */
export function installedFirst(entries: CatalogEntry[], isInstalled: (entry: CatalogEntry) => boolean) {
  const installed: CatalogEntry[] = []
  const rest: CatalogEntry[] = []

  for (const entry of entries) {
    ;(isInstalled(entry) ? installed : rest).push(entry)
  }

  return [...installed, ...rest]
}

/** First `limit` entries sharing a category or tag with `entry`; stops early on large feeds. */
export function relatedEntries(entries: CatalogEntry[], entry: CatalogEntry, limit: number) {
  const matches: CatalogEntry[] = []

  for (const candidate of entries) {
    if (matches.length === limit) {
      break
    }

    if (
      candidate.id !== entry.id &&
      (candidate.category === entry.category || candidate.tags.some(tag => entry.tags.includes(tag)))
    ) {
      matches.push(candidate)
    }
  }

  return matches
}

export function catalogSortOptions(entries: CatalogEntry[], kind: CatalogKind, labels: Record<CatalogSort, string>) {
  const available: Record<CatalogSort, boolean> = {
    discover: kind === 'skills',
    usage: entries.some(entry => (entry.usage ?? 0) > 0),
    stars: entries.some(entry => entry.stars !== null),
    newest: entries.some(entry => entry.addedAt),
    updated: entries.some(entry => entry.updatedAt),
    name: kind === 'skills'
  }

  return (Object.keys(available) as CatalogSort[])
    .filter(value => available[value])
    .map(value => ({ value, label: labels[value] }))
}
