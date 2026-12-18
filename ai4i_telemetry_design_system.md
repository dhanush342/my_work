---
name: "AI4I Telemetry"
description: "High-contrast light-mode industrial IoT and predictive maintenance telemetry design system built around electric cyan normal states, amber warnings, and crimson critical failure alerts."
---

## Overview

AI4I Telemetry is an enterprise industrial IoT and predictive maintenance design system crafted for reliability engineers, plant operators, and MLops teams monitoring CNC milling equipment. The aesthetic combines crisp white and slate-tinted telemetry surfaces with clean structural borders, subtle glassmorphic header treatments, and high-contrast semantic status signaling: deep cyan for nominal machine telemetry, amber for warning thresholds, and crimson red for critical failure modes.

## Colors

The palette anchors on crisp white (`#FFFFFF`) cards over a clean slate-50 (`#F8FAFC`) canvas to maximize legibility of dense sensor metrics and confusion matrices. Deep cyan (`#00687A` / `#06B6D4`) denotes nominal operation and primary interactive actions; amber (`#B45309` / `#F59E0B`) signals warning thresholds and elevated risk; crimson red (`#BA1A1A` / `#EF4444`) flags critical failure modes (TWF, HDF, PWF, OSF, RNF).

```yaml
colors:
  status-normal: "#0891B2"
  status-warning: "#D97706"
  status-critical: "#DC2626"
  status-healthy: "#059669"
  light:
    primary: "#00687A"
    on-primary: "#FFFFFF"
    primary-container: "#0E7490"
    on-primary-container: "#FFFFFF"
    secondary: "#386570"
    on-secondary: "#FFFFFF"
    secondary-container: "#E0F2FE"
    on-secondary-container: "#00424F"
    tertiary: "#B45309"
    on-tertiary: "#FFFFFF"
    tertiary-container: "#FEF3C7"
    on-tertiary-container: "#78350F"
    error: "#BA1A1A"
    on-error: "#FFFFFF"
    error-container: "#FEE2E2"
    on-error-container: "#991B1B"
    background: "#F8FAFC"
    on-background: "#0F172A"
    surface: "#F8FAFC"
    surface-dim: "#E2E8F0"
    surface-bright: "#FFFFFF"
    surface-container-lowest: "#FFFFFF"
    surface-container-low: "#F8FAFC"
    surface-container: "#FFFFFF"
    surface-container-high: "#F1F5F9"
    surface-container-highest: "#E2E8F0"
    on-surface: "#0F172A"
    surface-variant: "#E2E8F0"
    on-surface-variant: "#475569"
    outline: "#64748B"
    outline-variant: "#CBD5E1"
    inverse-surface: "#0F172A"
    inverse-on-surface: "#F8FAFC"
    inverse-primary: "#4CD7F6"
```

## Typography

A three-role typographic hierarchy pairs **Mulish** for crisp geometric headings, **Radio Canada Big** for high-legibility UI labels and documentation prose, and **Source Code Pro** for tabular sensor readings, confusion matrices, and data tables. All numeric telemetry uses `tabular-nums` so live slider updates and table columns never jitter.

```yaml
typography:
  display-lg:
    fontFamily: "Mulish"
    fontSize: 40px
    fontWeight: 700
    lineHeight: 48px
    letterSpacing: -0.5px
  display-lg-mobile:
    fontFamily: "Mulish"
    fontSize: 28px
    fontWeight: 700
    lineHeight: 34px
    letterSpacing: -0.25px
  headline-lg:
    fontFamily: "Mulish"
    fontSize: 28px
    fontWeight: 700
    lineHeight: 36px
    letterSpacing: -0.25px
  headline-md:
    fontFamily: "Mulish"
    fontSize: 22px
    fontWeight: 600
    lineHeight: 28px
    letterSpacing: 0px
  headline-sm:
    fontFamily: "Mulish"
    fontSize: 18px
    fontWeight: 600
    lineHeight: 24px
    letterSpacing: 0px
  title-md:
    fontFamily: "Radio Canada Big"
    fontSize: 16px
    fontWeight: 600
    lineHeight: 22px
    letterSpacing: 0px
  body-md:
    fontFamily: "Radio Canada Big"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 20px
    letterSpacing: 0px
  body-sm:
    fontFamily: "Radio Canada Big"
    fontSize: 12px
    fontWeight: 400
    lineHeight: 18px
    letterSpacing: 0.1px
  label-lg:
    fontFamily: "Radio Canada Big"
    fontSize: 14px
    fontWeight: 500
    lineHeight: 20px
    letterSpacing: 0.1px
  label-sm:
    fontFamily: "Radio Canada Big"
    fontSize: 11px
    fontWeight: 600
    lineHeight: 16px
    letterSpacing: 0.4px
  mono-lg:
    fontFamily: "Source Code Pro"
    fontSize: 24px
    fontWeight: 700
    lineHeight: 32px
    letterSpacing: -0.2px
  mono-md:
    fontFamily: "Source Code Pro"
    fontSize: 14px
    fontWeight: 500
    lineHeight: 20px
    letterSpacing: 0px
  mono-sm:
    fontFamily: "Source Code Pro"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0px
```

## Layout & Spacing

Desktop-first enterprise telemetry shell with a persistent 256px left navigation sidebar, a 64px top status header bar, and a fluid 12-column main content grid with 16px gutters and 24px page padding. Spacing follows a strict 4px/8px grid.

```yaml
spacing:
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-md: 16px
  gutter-lg: 24px
  gutter-xl: 32px
  section: 24px
  page-margin: 24px
```

## Elevation & Depth

Hierarchy is established through crisp white cards (`surface-container` `#FFFFFF`) over a light slate-tinted canvas (`surface` `#F8FAFC`) and subtle recessed wells (`surface-container-high` `#F1F5F9`), paired with clean 1px `outline-variant` (`#CBD5E1`) borders. Sticky top headers use subtle glassmorphism (`backdrop-blur-md` over semi-transparent `surface-container-lowest`).

## Shapes

Technical, precision-machined corners: `8px` default radius for cards and panels, `6px` for inputs and buttons, `4px` for compact badges and matrix cells, and `9999px` for status pills.

```yaml
rounded:
  sm: 4px
  DEFAULT: 8px
  md: 8px
  lg: 12px
  xl: 16px
  full: 9999px
```

## Motion & Micro-interaction

Fast, damped mechanical transitions. Interactive controls respond in `120ms`, panel reveals in `200ms`. No decorative looping animations.

```yaml
motion:
  state-change:
    duration: 120ms
    delay: 0ms
    timingFunction: ease-out
  surface-enter:
    duration: 200ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
```

## Voice & Content Strategy

Clinical, precise, engineering-grade copy. Use sentence case for headings and labels, uppercase only for compact telemetry tags and failure mode acronyms (TWF, HDF, PWF, OSF, RNF). Always pair status colors with explicit text labels and physical units (`[K]`, `[rpm]`, `[Nm]`, `[min]`).

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Badge** → `@components/badge.html` — `badge-numeric`, `badge-dot`
- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Card** → `@components/card.html` — `card-elevated`, `card-action`, `card-interactive`, `card-interactive-2`
- **Slider** → `@components/slider.html` — `slider-continuous`, `slider-discrete`, `slider-range`
- **Table** → `@components/table.html` — `table-standard`, `table-interactive`, `table-selectable`
- **Typography** → `@components/typography.html` — `typography-display`, `typography-body`, `typography-label`
