---
name: frontend-design
description: Design and build high-craft, professional, scalable web interfaces (dashboards, data tools) with a restrained token-based color system, refined typography, purposeful motion, and a modular folder architecture. Use whenever designing, styling, animating, or refactoring UI in this workspace.
---

# Frontend Design Skill (Professional Dashboard Standard)

Sources distilled: Anthropic `frontend-design` skill (commit to a point of view, plan tokens first, critique, restraint), Linear/Vercel dark-UI practice (surface ladder, hairlines, single accent), and web motion guidance (duration budgets, ease-out entrances, compositor-only properties, `prefers-reduced-motion`).

## 0. Workflow (always follow)
1. **Plan**: name the subject, audience, primary job. Define 4–6 named colors, 2 type roles, layout concept, 3 guiding principles.
2. **Review** the plan against the brief; drop anything that looks like a generic template.
3. **Build** with tokens only (no ad-hoc hex values in components).
4. **Critique**: check empty / loading / error states, keyboard focus, contrast, reduced motion, narrow screens. Remove one unnecessary decoration before shipping.

## 1. Design direction for this project: "Clinical Instrument"
Respiratory-audio research workbench. Feels like a precision lab instrument: calm, dense, legible, trustworthy. Not a marketing page.
- **Signature elements (spend boldness here only):** the gradient waveform/spectrum canvases and the stacked class-distribution bar. Everything else stays quiet.

## 2. Color system (tokens in `static/css/tokens.css`)
- Never pure black/white. Cool near-black canvas, **surface ladder** for elevation instead of heavy shadows:
  canvas < sidebar < card < elevated < popover (each step slightly lighter in dark mode).
- Borders are hairlines: ~7% white (dark) / ~9% slate (light). Stronger border only on hover/focus.
- **One accent** (clinical teal). Status colors are desaturated and carry clinical meaning only:
  Normal = green, COPD = amber, Pneumonia = rose, Other = slate. Define as `--c-normal|copd|pneumonia|other` per theme.
- Text ladder: primary / secondary / muted. Keep AA contrast in both themes; light theme needs darker accent text.

## 3. Typography
- **Geist** (UI + headings, tight tracking `-0.02em` on headings) and **Geist Mono** (numbers, filenames, timestamps) with `font-variant-numeric: tabular-nums`.
- Scale: page title 18–20 / card title 13–14 / body 12–13 / micro-label 10–11 uppercase tracked `0.1em`.

## 4. Motion system (tokens: `--ease-out`, `--dur-fast/base/slow`)
- Micro (hover, press, focus): 120ms. Small (popover, tab): 200ms. Large (page/section): 320ms. Never > 400ms.
- Entrances `ease-out` (`cubic-bezier(0.16,1,0.3,1)`), exits faster than entrances. Never `linear` except shimmer/progress.
- Animate **only `opacity` and `transform`** (+ canvas redraw). No width/height/top/left animation.
- **Stagger** new list items with `--i` (cap at 8, ~45ms step); animate only newly added items, never re-animate on typing/filtering.
- Buttons: `:active` scale 0.97. Cards: 1px lift + border brighten on hover. Active nav gets an accent bar.
- Loading: skeletons sized exactly like the content they replace + thin top progress bar. No layout shift.
- **Always** honor `@media (prefers-reduced-motion: reduce)` (durations → ~0, no travel, no shimmer).

## 5. UX rules for data tools
- Every view has designed **empty / loading / error** states with a clear next action (quick-start buttons).
- Show data density with context: counts next to filters, distribution bar, units on every number.
- Keyboard first: `/` focuses search, `T` toggles theme, `Esc` closes overlays. Visible `:focus-visible` rings.
- Responsive: sidebar becomes an off-canvas drawer below `lg`; toolbars wrap, never overflow.

## 6. Mandatory modular architecture (never one giant file)
```text
app_root/
├── app.py                  # minimal FastAPI entry
├── backend/{config.py, services/, routers/}
└── static/
    ├── index.html          # semantic shell only
    ├── css/{tokens.css, styles.css}     # tokens = values, styles = components/motion
    └── js/{main.js, state.js, api.js, audioPlayer.js, utils/, components/}
```
Rules: no inline CSS/JS beyond the tiny Tailwind font config; native ES modules; one responsibility per module; a new visualization = one backend service/route + one `components/*Card.js` + one entry in the View dropdown.
