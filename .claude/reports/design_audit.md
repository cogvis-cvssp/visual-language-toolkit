# VLTK Frontend Design Audit Report

**Date**: 2026-02-06
**Auditor**: Design Agent (Claude)
**Scope**: /home/ef0036/Projects/VLT/frontend/src/
**Overall Rating**: 6.5 / 10

---

## 1. Visual Design System (8/10)

**Strengths**: 60+ HSL CSS custom properties, sharp/angular aesthetic (2px max border-radius), semantic color layers, domain-specific tokens (segments, charts, tool categories), CVA-based component variants.

**Issues**: 85+ hardcoded gray/slate Tailwind classes bypass design tokens (Layout.tsx, NotificationToast.tsx, Tooltip.tsx, Dashboard.tsx). ~40 instances of rounded-lg/md/xl/2xl across 27 files conflict with sharp radius system. Duplicate component classes in index.css are underutilized. Tool category CSS variables exist but pages use direct Tailwind colors instead.

## 2. Component Visual Hierarchy (7/10)

**Strengths**: Dashboard has clear section grouping with color-coded tool cards. Card variants (default, technical, inset, stat) provide distinct treatments. Consistent heading scale.

**Issues**: Analysis Hub (1097 lines) packs too much into one page. Local StatCard uses bare div instead of CardStat component. Viewer toolbar has too many competing elements. Co-occurrence heatmap uses illegible text-[8px] labels.

## 3. Animation and Transitions (4/10)

**Strengths**: CSS animations are clean (150ms ease-out). ServerConnectionGate has nice pulsing rings.

**Critical Issues**: framer-motion installed but has ZERO imports (dead ~30KB dependency). Command Palette has no enter/exit animation. No page transitions. Sidebar collapse has no transition. prefers-reduced-motion only covers segmentation CSS. No skeleton shimmer.

Missing animations: Command Palette open/close, sidebar collapse, route transitions, toast slide-in, dropdown menus, dialog open/close, tab content change.

## 4. Layout Architecture (7/10)

**Strengths**: Clean Layout.tsx shell with collapsible sidebar + header + content. Well-organized 4-section sidebar. 3D Viewer lazy-loaded.

**Issues**: No responsive breakpoints. Only 42 responsive utilities across 17/64+ files. Header height mismatch (h-14 vs h-12). Viewer panel fixed at w-72. Grid templates defined but unused.

## 5. Interactive Design (6/10)

**Strengths**: Button has comprehensive variant system. 43 focus-visible implementations. Keyboard shortcuts documented.

**Issues**: No :active press state on buttons. Custom Tooltip is hover-only (not Radix, no focus trigger). Viewer dropdown is raw HTML select. Keyboard shortcuts modal missing role=dialog. CommandPalette backdrop lacks aria-modal. Range inputs unstyled.

## 6. Data Visualization (5/10)

**Strengths**: Recharts integration. 6 chart color tokens defined. 2D Pose Viewer renders keypoints.

**Issues**: PoseViewer2D has hardcoded colors that ignore light/dark mode. Co-occurrence heatmap illegible. Chart tooltips use Recharts defaults. No chart empty states. Template string class names may not be tree-shaken.

## 7. Navigation Design (7/10)

**Strengths**: Well-organized sidebar. Command Palette with fuzzy search. Breadcrumb trail. Active route highlighting.

**Issues**: Analysis has THREE navigation layers simultaneously (sidebar + AnalysisLayout sub-nav + internal sidebar). Command Palette has no animation. No recent pages visible in main UI.

## 8. Form Design (6/10)

**Strengths**: Input has CVA variants and composition components. Extract page has proper form layout.

**Issues**: No form validation UX (no error variant, no inline errors). Range inputs unstyled. No form loading/submitting state. Select/dropdown inconsistency (3 different patterns). Checkbox/radio not unified.

## 9. Empty States and Edge Cases (6/10)

**Strengths**: EmptyState, ErrorState, LoadingState components exist. Per-route error boundaries.

**Issues**: Most pages use ad-hoc empty states instead of components. Dashboard shows ... during loading. No offline state handling. Charts render blank with no guidance. No 0-result search state in command palette.

## 10. Overall Polish (6.5/10)

**Works Well**: Strong design identity, comprehensive token system, CVA variants, Command Palette quality, error boundary strategy.

**Needs Work**: Token enforcement gap, animation poverty, responsive absence, component duplication (ToolCard x2, ErrorBoundary x2, StatCard x2), accessibility gaps.

---

## Top 5 Priority Areas

### 1. Animation System (HIGH)

**Current**: Near-zero animation. framer-motion is dead dependency.
**Impact**: App feels static and unresponsive.
**Fix**: Remove or properly integrate framer-motion. Add sidebar transition, command palette animation, route transitions, toast slide-in.

### 2. Design Token Consistency (HIGH)

**Current**: 85+ hardcoded colors, ~40 radius violations across 27 files.
**Impact**: Theme switching partially breaks. Visual inconsistency.
**Fix**: Systematic find-and-replace pass. Lint rule to prevent regressions.

### 3. Responsive Design (HIGH)

**Current**: Desktop-only. No mobile sidebar. 42 responsive utilities across 17/64+ files.
**Impact**: Unusable on tablets, cramped on small laptops.
**Fix**: Mobile sidebar, responsive grids, collapsible panels. Test at 768/1024/1440px.

### 4. Interactive Component Quality (MEDIUM)

**Current**: Custom Tooltip lacks focus. No :active button state. Inconsistent dropdowns. Unstyled range inputs.
**Impact**: Keyboard accessibility gaps, inconsistent feel.
**Fix**: Replace Tooltip with Radix. Add active state. Standardize selects. Style range inputs.

### 5. Analysis Navigation Simplification (MEDIUM)

**Current**: Three simultaneous navigation layers for Analysis.
**Impact**: Redundant navigation consuming screen space.
**Fix**: Remove internal sidebar from AnalysisHub. Let AnalysisLayout sub-nav handle switching.

---

## Recommendations

### Quick Wins (less than 1 day each)

1. Remove framer-motion from dependencies (unused, saves ~30KB+)
2. Add :active state to Button (active:scale-[0.98])
3. Add transition-all duration-200 to sidebar width for smooth collapse
4. Replace custom Tooltip with Radix UI Tooltip (already a dependency)
5. Add prefers-reduced-motion media query for all animations

### Medium Effort (1-3 days each)

6. Systematic token enforcement pass for hardcoded colors and radius violations
7. Animate Command Palette (backdrop fade + content scale, 200ms)
8. Consolidate ToolCard into one shared component in components/ui/
9. Create styled RangeSlider component or adopt Radix Slider
10. Add mobile sidebar with hamburger menu and overlay

### Larger Projects (3-7 days each)

11. Route transition system (CSS or framer-motion page transitions)
12. Responsive audit and fix pass across all pages
13. Analysis navigation consolidation (three layers to two)
14. Form validation system (error variants, loading states, validation UX)

---

## Component Inventory

### UI Primitives (components/ui/)

- Button: 9 variants, 7 sizes (CVA) - Good tokens - Missing :active state
- Card: 4 variants (CVA) - Good tokens - CardStat underutilized
- Input: 3 variants, 4 sizes (CVA) - Good tokens - No error variant
- Dialog: Radix-based - Good - No enter/exit animation
- Tabs: Radix-based - Good - No content crossfade
- Progress: Radix-based - Fair - Uses rounded-full (violation)
- Tooltip: Custom (not Radix) - Poor - Hardcoded colors, no focus trigger

### Common Components (components/common/)

- EmptyState: Underutilized - Good design, pages prefer ad-hoc
- ErrorState: Underutilized - Good design, same issue
- LoadingState: Underutilized - Skeleton/Spinner/Overlay variants
- ErrorBoundary: Used in App.tsx - Dashboard has duplicate

### Design Token Coverage

- Background/Foreground: ~80% correct, ~20% hardcoded
- Primary/Secondary: ~90% correct, ~10% bypassed
- Destructive/Success/Warning: ~70% correct, ~30% raw colors
- Border: ~75% correct, ~25% gray/slate
- Chart colors (6): Partial usage, some hardcoded in canvas
- Segment colors (3 families): Good, minor bypasses
- Tool category colors (5): Rarely used, mostly hardcoded
- Border radius (2px system): ~60% correct, ~40% violations

---

## Summary

The VLTK frontend has a strong design foundation -- the token system is comprehensive, the CVA component pattern is scalable, and the technical engineering tool aesthetic is appropriate and distinctive. The main weaknesses are execution consistency (token bypassing, component duplication), animation poverty (framer-motion unused, minimal motion design), and the complete absence of responsive design. Addressing the top 5 priorities would lift the overall rating from 6.5 to approximately 8/10.
