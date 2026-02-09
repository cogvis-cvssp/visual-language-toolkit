# Visual Design Audit Findings - 2026-02-06

## Critical Issues
1. framer-motion installed but zero usage (dead dependency, adds ~30KB+ to bundle)
2. 85 hardcoded gray/slate Tailwind colors bypassing design system tokens
3. ~40 rounded-lg/md/xl usages that conflict with the sharp 2px radius theme
4. Tooltip component uses `bg-gray-900 dark:bg-gray-700` instead of popover tokens

## Consistency Issues
5. Duplicate ToolCard component: Dashboard.tsx + Tools.tsx (different implementations)
6. Duplicate ErrorBoundary: Dashboard.tsx has its own vs common/ErrorBoundary.tsx
7. Progress bar uses rounded-full conflicting with sharp theme
8. ServerConnectionGate uses rounded-xl/rounded-2xl (the only place doing this)
9. LoadingState skeletons use rounded-lg/rounded-md instead of sharp radius
10. GPUStatusPanel uses ~20 hardcoded gray-* classes
11. PrerequisiteChecker uses ~7 hardcoded gray-* classes
12. ServerTerminal uses ~20 hardcoded gray-/slate-* classes

## Responsive Design Gaps
13. Sidebar has no mobile breakpoint handling - no hamburger menu, no overlay mode
14. Only 42 responsive utility usages across 17 files out of 64+ component files
15. Viewer page toolbar will overflow on small screens
16. Dashboard grid is somewhat responsive but many inner pages are not

## Animation Quality
17. No framer-motion usage despite being a dependency
18. CSS animations are minimal and well-defined (150ms ease-out standard)
19. prefers-reduced-motion only covers segmentation tool CSS classes
20. Loading spinner is a CSS border-spin (fine) - no skeleton shimmer effect

## Missing States
21. Many pages lack empty state handling when no data is available
22. No skeleton loading in Dashboard during data fetch (just text "...")
23. Viewer page dropdown is not a proper Radix Select - raw HTML dropdown
24. Command Palette lacks animation (appears instantly, no transition)

## Accessibility
25. Good ARIA usage in Layout.tsx (57 instances), 174 total across project
26. 41 focus-visible ring implementations
27. sr-only text used in spinner and dialog close button
28. Tooltip is custom (not Radix) - missing focus trigger support (hover only)
29. CommandPalette uses div with onClick for backdrop - needs role="dialog"

## Color System
30. Tool category colors defined in CSS vars but also hardcoded as Tailwind colors
    (e.g., tool-card-extraction uses bg-purple-500/15 instead of var(--tool-extraction))
31. Notification toast uses raw color classes (text-green-500, bg-green-500/10)
    instead of design tokens (text-success, bg-success/10)
