import { render } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import type { CatalogEntry, CatalogKind } from './catalog-data'
import { CatalogDiscovery } from './catalog-discovery'

const entry = (name: string, category: string, source = 'community') =>
  ({ id: name, name, source, category, categoryLabel: category, tags: [], search: name, stars: 1, imageUrl: null }) as unknown as CatalogEntry

const sections = (container: HTMLElement) =>
  [...container.querySelectorAll('[data-catalog-section]')].map(node => node.getAttribute('data-catalog-section')).filter(id => id !== 'developer')

const renderDiscovery = (entries: CatalogEntry[], byCategory?: string[], kind: CatalogKind = 'plugins') =>
  render(
    <CatalogDiscovery
      byCategory={byCategory}
      card={item => <article key={item.id}>{item.name}</article>}
      entries={entries}
      kind={kind}
      narrowed={Boolean(byCategory)}
      onCategory={() => {}}
    />
  ).container

describe('multi-category discovery', () => {
  const picked = [entry('m1', 'memory'), entry('t1', 'tools'), entry('o1', 'tools', 'official'), entry('o2', 'memory', 'official')]

  it('gives every picked category its own shelf, small ones included, with no tier shelves', () => {
    expect(sections(renderDiscovery(picked, ['memory', 'tools'])).sort()).toEqual(['memory', 'tools'])
  })

  it('keeps the default page folding small categories and splitting tiers', () => {
    // One official becomes the hero pick; the other keeps the Official shelf.
    expect(sections(renderDiscovery(picked))).toEqual(['featured', 'official', 'more'])
  })

  it('puts a skill on a picked shelf its tag names, not on a shelf of its own category', () => {
    const skills = [entry('own', 'advertising'), { ...entry('tagged', 'social-media'), tags: ['Advertising'] } as CatalogEntry, entry('v1', 'voice')]
    const container = renderDiscovery(skills, ['advertising', 'voice'], 'skills')
    const shelf = (id: string) => [...container.querySelectorAll(`[data-catalog-section="${id}"] article`)].map(node => node.textContent)

    expect(sections(container).sort()).toEqual(['advertising', 'voice'])
    expect(shelf('advertising').sort()).toEqual(['own', 'tagged'])
  })
})

describe('featured slider', () => {
  const curated = (name: string, featured: number) => ({ ...entry(name, 'tools', 'official'), featured, imageUrl: 'x.png' }) as CatalogEntry

  it('shows one hero bare, and several as a slider with a dot per pick', () => {
    const one = renderDiscovery([curated('a', 1), entry('b', 'tools')])
    expect(one.querySelector('[aria-roledescription=carousel]')).toBeNull()

    const many = renderDiscovery([curated('a', 1), curated('b', 2), curated('c', 3)])
    expect(many.querySelectorAll('[aria-roledescription=slide]')).toHaveLength(3)
    expect(many.querySelectorAll('.catalog-featured-dot')).toHaveLength(3)
    expect(many.querySelectorAll('[aria-roledescription=slide]:not([inert])')).toHaveLength(1)
  })
})
