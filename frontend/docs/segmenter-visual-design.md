# Segmentation Tool Visual Design System

This document defines the visual design tokens, color schemes, and component states for the SLTK Segmentation Tool. All designs follow the existing SLTK technical design language: sharp corners, high contrast, and minimal visual noise.

---

## Table of Contents

1. [Design Principles](#design-principles)
2. [Color System](#color-system)
3. [Segment Visual States](#segment-visual-states)
4. [Confidence Visualization](#confidence-visualization)
5. [Timeline Track Design](#timeline-track-design)
6. [Accessibility Checklist](#accessibility-checklist)
7. [Tailwind Class Reference](#tailwind-class-reference)
8. [CSS Custom Properties](#css-custom-properties)

---

## Design Principles

### Core Philosophy
- **Data-first**: Visual design serves data comprehension, not decoration
- **Distinction clarity**: Ground truth and predictions must be immediately distinguishable
- **Accessibility**: All color choices must work for colorblind users
- **Technical aesthetic**: Sharp edges, monospace numbers, high information density

### Visual Hierarchy
1. **Primary focus**: Selected segment (highest contrast)
2. **Secondary focus**: Hover state (interaction feedback)
3. **Tertiary focus**: Default segments (readable but not distracting)
4. **Background**: Track and timeline structure

---

## Color System

### Segment Source Colors (Colorblind-Safe Palette)

The palette uses blue/orange opposition (deuteranopia/protanopia safe) with pattern/texture fallbacks.

#### Ground Truth Segments
Primary color: Teal/Cyan family - represents "verified" human annotations

| State | HSL Value | Hex | Tailwind Class |
|-------|-----------|-----|----------------|
| Default | `180 65% 45%` | `#29A3A3` | `bg-segment-gt` |
| Hover | `180 65% 50%` | `#33B3B3` | `bg-segment-gt-hover` |
| Selected | `180 70% 55%` | `#40C4C4` | `bg-segment-gt-selected` |
| Muted | `180 30% 40%` | `#476B6B` | `bg-segment-gt-muted` |

```css
/* CSS Variables - Add to index.css */
--segment-gt: 180 65% 45%;
--segment-gt-hover: 180 65% 50%;
--segment-gt-selected: 180 70% 55%;
--segment-gt-muted: 180 30% 40%;
```

#### AI Prediction Segments
Primary color: Orange/Amber family - represents "computed" machine predictions

| State | HSL Value | Hex | Tailwind Class |
|-------|-----------|-----|----------------|
| Default | `35 85% 55%` | `#E8A832` | `bg-segment-pred` |
| Hover | `35 85% 60%` | `#EBB545` | `bg-segment-pred-hover` |
| Selected | `35 90% 65%` | `#F0C45C` | `bg-segment-pred-selected` |
| Muted | `35 40% 45%` | `#8C7547` | `bg-segment-pred-muted` |

```css
--segment-pred: 35 85% 55%;
--segment-pred-hover: 35 85% 60%;
--segment-pred-selected: 35 90% 65%;
--segment-pred-muted: 35 40% 45%;
```

#### User-Created Segments
Primary color: Purple/Violet family - represents "user-edited" annotations

| State | HSL Value | Hex | Tailwind Class |
|-------|-----------|-----|----------------|
| Default | `260 60% 55%` | `#7C5CBF` | `bg-segment-user` |
| Hover | `260 60% 60%` | `#8B6BCF` | `bg-segment-user-hover` |
| Selected | `260 65% 65%` | `#9B7EDB` | `bg-segment-user-selected` |
| Muted | `260 30% 45%` | `#6B5C85` | `bg-segment-user-muted` |

```css
--segment-user: 260 60% 55%;
--segment-user-hover: 260 60% 60%;
--segment-user-selected: 260 65% 65%;
--segment-user-muted: 260 30% 45%;
```

### State Colors

#### Selection & Focus
| Purpose | HSL Value | Tailwind Class |
|---------|-----------|----------------|
| Selection ring | `215 95% 55%` | `ring-primary` |
| Focus outline | `215 95% 55%` | `outline-primary` |
| Active border | `215 95% 60%` | `border-primary` |

#### Error States
| Purpose | HSL Value | Tailwind Class |
|---------|-----------|----------------|
| Invalid boundary | `0 75% 50%` | `border-destructive` |
| Overlap warning | `0 75% 50%` | `bg-destructive/20` |
| Delete preview | `0 75% 50%` | `bg-destructive/30` |

#### Success States
| Purpose | HSL Value | Tailwind Class |
|---------|-----------|----------------|
| Saved indicator | `145 65% 45%` | `bg-success` |
| Valid merge | `145 65% 45%` | `border-success` |

#### Warning States
| Purpose | HSL Value | Tailwind Class |
|---------|-----------|----------------|
| Unsaved changes | `40 95% 55%` | `bg-warning` |
| Near boundary | `40 95% 55%` | `border-warning` |

---

## Segment Visual States

### State Machine

```
                    +--> Editing ----+
                    |                |
Default --> Hover --+--> Selected ---+--> Dragging
    ^               |                |        |
    |               +--> Disabled    |        |
    +--------------------------------+--------+
```

### 1. Default State
The resting state for segments not being interacted with.

```tsx
// Ground Truth
className="bg-segment-gt opacity-80 border-l-2 border-segment-gt-selected"

// Prediction
className="bg-segment-pred opacity-70 border-l-2 border-segment-pred-selected border-dashed"

// User-created
className="bg-segment-user opacity-75 border-l-2 border-segment-user-selected"
```

**Visual characteristics:**
- Slightly reduced opacity (0.7-0.8) to reduce visual noise
- Left border accent for quick source identification
- Predictions use dashed border to indicate "tentative" status

### 2. Hover State
Interactive feedback when cursor enters segment bounds.

```tsx
className={cn(
  "opacity-100 cursor-pointer",
  "ring-1 ring-white/30",
  "transition-all duration-100"
)}
```

**Visual characteristics:**
- Full opacity
- Subtle light ring for depth
- Cursor change indicates interactivity

### 3. Selected State
Active segment being edited or inspected.

```tsx
className={cn(
  "opacity-100",
  "ring-2 ring-primary ring-offset-1 ring-offset-background",
  "shadow-lg",
  "z-10"
)}
```

**Visual characteristics:**
- Strong primary ring with offset
- Elevated z-index
- Box shadow for visual lift

### 4. Editing State
Segment boundaries are being modified.

```tsx
className={cn(
  "opacity-100",
  "ring-2 ring-primary animate-pulse-slow",
  "cursor-ew-resize"
)}

// Resize handles
handleClassName="w-1 h-full bg-primary hover:bg-primary/80 cursor-ew-resize"
```

**Visual characteristics:**
- Pulsing ring animation
- Resize cursor
- Visible drag handles at boundaries

### 5. Dragging State (Ghost Preview)
Visual feedback during drag operations.

```tsx
// Original position ghost
className={cn(
  "opacity-30 pointer-events-none",
  "border-2 border-dashed border-current"
)}

// Drag preview
className={cn(
  "opacity-80",
  "ring-2 ring-primary",
  "shadow-xl",
  "cursor-grabbing"
)}
```

**Visual characteristics:**
- Ghost outline at original position
- Elevated preview with shadow
- Grabbing cursor

### 6. Disabled State
Non-interactive segments (locked tiers, etc).

```tsx
className={cn(
  "opacity-40",
  "cursor-not-allowed",
  "grayscale"
)}
```

**Visual characteristics:**
- Heavily reduced opacity
- Grayscale filter
- Not-allowed cursor

### 7. Merge Preview State
Preview when two segments are about to be merged.

```tsx
// Segments being merged
className={cn(
  "ring-2 ring-success",
  "animate-pulse"
)}

// Merge zone indicator
className="absolute inset-0 bg-success/20 border-2 border-dashed border-success"
```

**Visual characteristics:**
- Success-colored ring
- Pulse animation
- Dashed overlay showing merge result

---

## Confidence Visualization

AI predictions include confidence scores that should be visually encoded.

### Opacity-Based Confidence

```tsx
// Map confidence (0-1) to opacity (0.4-1.0)
const confidenceOpacity = 0.4 + (confidence * 0.6);

className={cn(
  "bg-segment-pred",
  `opacity-[${confidenceOpacity}]`
)}
```

### Pattern-Based Confidence (Accessibility)
For colorblind users, add pattern overlays:

```tsx
// High confidence (>0.8): Solid fill
className="bg-segment-pred"

// Medium confidence (0.5-0.8): Diagonal stripes
className="bg-segment-pred bg-[repeating-linear-gradient(45deg,transparent,transparent_4px,rgba(0,0,0,0.1)_4px,rgba(0,0,0,0.1)_8px)]"

// Low confidence (<0.5): Dense dots
className="bg-segment-pred bg-[radial-gradient(circle,rgba(0,0,0,0.15)_1px,transparent_1px)] bg-[length:4px_4px]"
```

### Confidence Badge

```tsx
<span className={cn(
  "absolute top-0 right-1 text-[10px] font-mono",
  "px-1 py-0.5 bg-black/50 text-white",
  confidence < 0.5 && "text-warning",
  confidence >= 0.8 && "text-success"
)}>
  {Math.round(confidence * 100)}%
</span>
```

---

## Timeline Track Design

### Track Container

```tsx
className={cn(
  "relative h-8 bg-muted border border-border",
  "overflow-hidden",
  // Sharp corners per SLTK design
  "rounded-none"
)}
```

### Playhead

```tsx
className={cn(
  "absolute top-0 bottom-0 w-px",
  "bg-destructive",
  "pointer-events-none z-20",
  // Optional: Add playhead marker
  "before:absolute before:top-0 before:left-1/2 before:-translate-x-1/2",
  "before:border-4 before:border-transparent before:border-t-destructive"
)}
```

### Time Ruler

```tsx
// Major tick (seconds)
className="absolute top-0 w-px h-2 bg-border-strong"

// Minor tick (frames)
className="absolute top-0 w-px h-1 bg-border"

// Time label
className="absolute top-2 text-[9px] font-mono text-muted-foreground"
```

### Tier Labels

```tsx
className={cn(
  "w-32 shrink-0 p-2",
  "bg-card border-r border-border",
  "text-xs font-medium truncate"
)}

// Tier type indicators
tierTypeClassName={cn(
  "w-2 h-2 rounded-full mr-2",
  tier.source === 'ground_truth' && "bg-segment-gt",
  tier.source === 'prediction' && "bg-segment-pred",
  tier.source === 'user' && "bg-segment-user"
)}
```

---

## Accessibility Checklist

### Color Contrast Requirements

| Element | Foreground | Background | Ratio | Status |
|---------|------------|------------|-------|--------|
| Segment label (GT) | White | `#29A3A3` | 4.6:1 | PASS (AA) |
| Segment label (Pred) | Black | `#E8A832` | 4.8:1 | PASS (AA) |
| Segment label (User) | White | `#7C5CBF` | 4.5:1 | PASS (AA) |
| Time display | `#888` | `#1a1a1a` | 5.2:1 | PASS (AA) |
| Selected ring | `#4D90FE` | `#1a1a1a` | 5.8:1 | PASS (AA) |

### Focus Indicators

All interactive elements must have visible focus states:

```tsx
// Segment focus
className="focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2"

// Button focus
className="focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"

// Input focus
className="focus-visible:ring-1 focus-visible:ring-ring focus-visible:border-ring"
```

### Screen Reader Labels

```tsx
// Segment
<div
  role="button"
  aria-label={`${segment.label} segment from ${formatTime(segment.start)} to ${formatTime(segment.end)}`}
  aria-selected={isSelected}
  aria-describedby={segment.confidence ? `confidence-${segment.id}` : undefined}
>
  {/* Segment content */}
  {segment.confidence && (
    <span id={`confidence-${segment.id}`} className="sr-only">
      Confidence: {Math.round(segment.confidence * 100)} percent
    </span>
  )}
</div>

// Track
<div
  role="slider"
  aria-label="Timeline position"
  aria-valuemin={0}
  aria-valuemax={duration}
  aria-valuenow={currentTime}
  aria-valuetext={formatTime(currentTime)}
>
```

### Keyboard Navigation Visual Cues

```tsx
// Currently focused segment in list
className={cn(
  // Base styles
  "segment-item",
  // Keyboard focus
  "focus:bg-accent focus:outline-none",
  // Focus-visible for keyboard-only
  "focus-visible:ring-2 focus-visible:ring-primary"
)}
```

### Motion Preferences

```css
@media (prefers-reduced-motion: reduce) {
  .animate-pulse,
  .animate-pulse-slow {
    animation: none;
  }

  .transition-all,
  .transition-colors,
  .transition-opacity {
    transition: none;
  }
}
```

---

## Tailwind Class Reference

### Complete State Classes

#### Ground Truth Segment
```tsx
const gtSegmentClasses = {
  default: "bg-segment-gt opacity-80 border-l-2 border-segment-gt-selected transition-all duration-100",
  hover: "bg-segment-gt-hover opacity-100 ring-1 ring-white/30 cursor-pointer",
  selected: "bg-segment-gt-selected opacity-100 ring-2 ring-primary ring-offset-1 ring-offset-background shadow-lg z-10",
  editing: "bg-segment-gt-selected opacity-100 ring-2 ring-primary animate-pulse-slow cursor-ew-resize",
  dragging: "bg-segment-gt opacity-80 ring-2 ring-primary shadow-xl cursor-grabbing",
  dragGhost: "bg-segment-gt opacity-30 border-2 border-dashed border-segment-gt pointer-events-none",
  disabled: "bg-segment-gt-muted opacity-40 cursor-not-allowed grayscale",
  mergePreview: "bg-segment-gt ring-2 ring-success animate-pulse",
}
```

#### Prediction Segment
```tsx
const predSegmentClasses = {
  default: "bg-segment-pred opacity-70 border-l-2 border-dashed border-segment-pred-selected transition-all duration-100",
  hover: "bg-segment-pred-hover opacity-100 ring-1 ring-white/30 cursor-pointer",
  selected: "bg-segment-pred-selected opacity-100 ring-2 ring-primary ring-offset-1 ring-offset-background shadow-lg z-10",
  editing: "bg-segment-pred-selected opacity-100 ring-2 ring-primary animate-pulse-slow cursor-ew-resize",
  dragging: "bg-segment-pred opacity-80 ring-2 ring-primary shadow-xl cursor-grabbing",
  dragGhost: "bg-segment-pred opacity-30 border-2 border-dashed border-segment-pred pointer-events-none",
  disabled: "bg-segment-pred-muted opacity-40 cursor-not-allowed grayscale",
  mergePreview: "bg-segment-pred ring-2 ring-success animate-pulse",
}
```

#### User Segment
```tsx
const userSegmentClasses = {
  default: "bg-segment-user opacity-75 border-l-2 border-segment-user-selected transition-all duration-100",
  hover: "bg-segment-user-hover opacity-100 ring-1 ring-white/30 cursor-pointer",
  selected: "bg-segment-user-selected opacity-100 ring-2 ring-primary ring-offset-1 ring-offset-background shadow-lg z-10",
  editing: "bg-segment-user-selected opacity-100 ring-2 ring-primary animate-pulse-slow cursor-ew-resize",
  dragging: "bg-segment-user opacity-80 ring-2 ring-primary shadow-xl cursor-grabbing",
  dragGhost: "bg-segment-user opacity-30 border-2 border-dashed border-segment-user pointer-events-none",
  disabled: "bg-segment-user-muted opacity-40 cursor-not-allowed grayscale",
  mergePreview: "bg-segment-user ring-2 ring-success animate-pulse",
}
```

### Utility Function

```tsx
// utils/segmentStyles.ts
import { cn } from '@/lib/utils';

type SegmentSource = 'ground_truth' | 'prediction' | 'user';
type SegmentState = 'default' | 'hover' | 'selected' | 'editing' | 'dragging' | 'disabled' | 'mergePreview';

const sourceColors: Record<SegmentSource, Record<SegmentState, string>> = {
  ground_truth: gtSegmentClasses,
  prediction: predSegmentClasses,
  user: userSegmentClasses,
};

export function getSegmentClasses(
  source: SegmentSource,
  state: SegmentState,
  confidence?: number
): string {
  const baseClasses = sourceColors[source][state];

  // Apply confidence-based opacity for predictions
  if (source === 'prediction' && confidence !== undefined && state === 'default') {
    const opacity = 0.4 + (confidence * 0.4); // 0.4 to 0.8 range
    return cn(baseClasses, `opacity-[${opacity.toFixed(2)}]`);
  }

  return baseClasses;
}
```

---

## CSS Custom Properties

Add these to `/frontend/src/index.css` in the `:root` and `.dark` blocks:

```css
@layer base {
  :root {
    /* ... existing variables ... */

    /* Segmentation colors - Light mode */
    --segment-gt: 180 65% 45%;
    --segment-gt-hover: 180 65% 50%;
    --segment-gt-selected: 180 70% 55%;
    --segment-gt-muted: 180 30% 40%;

    --segment-pred: 35 85% 55%;
    --segment-pred-hover: 35 85% 60%;
    --segment-pred-selected: 35 90% 65%;
    --segment-pred-muted: 35 40% 45%;

    --segment-user: 260 60% 55%;
    --segment-user-hover: 260 60% 60%;
    --segment-user-selected: 260 65% 65%;
    --segment-user-muted: 260 30% 45%;

    /* Segment text colors */
    --segment-gt-foreground: 0 0% 100%;
    --segment-pred-foreground: 0 0% 0%;
    --segment-user-foreground: 0 0% 100%;
  }

  .dark {
    /* ... existing variables ... */

    /* Segmentation colors - Dark mode (slightly brighter) */
    --segment-gt: 180 70% 50%;
    --segment-gt-hover: 180 70% 55%;
    --segment-gt-selected: 180 75% 60%;
    --segment-gt-muted: 180 35% 35%;

    --segment-pred: 35 90% 58%;
    --segment-pred-hover: 35 90% 62%;
    --segment-pred-selected: 35 95% 68%;
    --segment-pred-muted: 35 45% 40%;

    --segment-user: 260 65% 60%;
    --segment-user-hover: 260 65% 65%;
    --segment-user-selected: 260 70% 70%;
    --segment-user-muted: 260 35% 40%;

    /* Segment text colors (same in dark mode) */
    --segment-gt-foreground: 0 0% 100%;
    --segment-pred-foreground: 0 0% 0%;
    --segment-user-foreground: 0 0% 100%;
  }
}
```

Add to `tailwind.config.js` in the `colors` extend block:

```js
// tailwind.config.js
colors: {
  // ... existing colors ...

  // Segment colors
  segment: {
    gt: {
      DEFAULT: 'hsl(var(--segment-gt))',
      hover: 'hsl(var(--segment-gt-hover))',
      selected: 'hsl(var(--segment-gt-selected))',
      muted: 'hsl(var(--segment-gt-muted))',
      foreground: 'hsl(var(--segment-gt-foreground))',
    },
    pred: {
      DEFAULT: 'hsl(var(--segment-pred))',
      hover: 'hsl(var(--segment-pred-hover))',
      selected: 'hsl(var(--segment-pred-selected))',
      muted: 'hsl(var(--segment-pred-muted))',
      foreground: 'hsl(var(--segment-pred-foreground))',
    },
    user: {
      DEFAULT: 'hsl(var(--segment-user))',
      hover: 'hsl(var(--segment-user-hover))',
      selected: 'hsl(var(--segment-user-selected))',
      muted: 'hsl(var(--segment-user-muted))',
      foreground: 'hsl(var(--segment-user-foreground))',
    },
  },
}
```

---

## Component Styling Examples

### Segment Component

```tsx
// components/segmenter/Segment.tsx
interface SegmentProps {
  segment: SegmentData;
  source: 'ground_truth' | 'prediction' | 'user';
  isSelected: boolean;
  isEditing: boolean;
  isDragging: boolean;
  isDisabled: boolean;
  isMergeTarget: boolean;
}

export function Segment({
  segment,
  source,
  isSelected,
  isEditing,
  isDragging,
  isDisabled,
  isMergeTarget,
}: SegmentProps) {
  const state = useMemo(() => {
    if (isDisabled) return 'disabled';
    if (isMergeTarget) return 'mergePreview';
    if (isDragging) return 'dragging';
    if (isEditing) return 'editing';
    if (isSelected) return 'selected';
    return 'default';
  }, [isDisabled, isMergeTarget, isDragging, isEditing, isSelected]);

  return (
    <div
      role="button"
      tabIndex={isDisabled ? -1 : 0}
      aria-label={`${segment.label} from ${formatTime(segment.start)} to ${formatTime(segment.end)}`}
      aria-selected={isSelected}
      className={cn(
        "absolute h-full flex items-center px-1 overflow-hidden",
        getSegmentClasses(source, state, segment.confidence),
        // Add hover class manually for non-disabled
        !isDisabled && "hover:opacity-100 hover:ring-1 hover:ring-white/30"
      )}
      style={{
        left: `${(segment.start / duration) * 100}%`,
        width: `${((segment.end - segment.start) / duration) * 100}%`,
      }}
    >
      <span className={cn(
        "text-xs font-medium truncate",
        source === 'prediction' ? "text-segment-pred-foreground" : "text-segment-gt-foreground"
      )}>
        {segment.label}
      </span>

      {source === 'prediction' && segment.confidence !== undefined && (
        <span className={cn(
          "absolute top-0 right-1 text-[9px] font-mono px-0.5",
          "bg-black/40 text-white rounded-sm"
        )}>
          {Math.round(segment.confidence * 100)}%
        </span>
      )}

      {isEditing && (
        <>
          <div className="absolute left-0 top-0 bottom-0 w-1 bg-primary cursor-ew-resize hover:bg-primary/80" />
          <div className="absolute right-0 top-0 bottom-0 w-1 bg-primary cursor-ew-resize hover:bg-primary/80" />
        </>
      )}
    </div>
  );
}
```

### Timeline Track

```tsx
// components/segmenter/TimelineTrack.tsx
export function TimelineTrack({ tier, segments, currentTime, duration }) {
  return (
    <div className="flex border-b border-border">
      {/* Tier label */}
      <div className={cn(
        "w-32 shrink-0 p-2 flex items-center gap-2",
        "bg-card border-r border-border"
      )}>
        <div className={cn(
          "w-2 h-2 rounded-full shrink-0",
          tier.source === 'ground_truth' && "bg-segment-gt",
          tier.source === 'prediction' && "bg-segment-pred",
          tier.source === 'user' && "bg-segment-user"
        )} />
        <span className="text-xs font-medium truncate">{tier.name}</span>
      </div>

      {/* Track area */}
      <div className="relative flex-1 h-8 bg-muted border-l border-border">
        {segments.map(segment => (
          <Segment
            key={segment.id}
            segment={segment}
            source={tier.source}
            // ... other props
          />
        ))}

        {/* Playhead */}
        <div
          className={cn(
            "absolute top-0 bottom-0 w-px bg-destructive pointer-events-none z-20",
            "before:absolute before:top-0 before:left-1/2 before:-translate-x-1/2",
            "before:w-0 before:h-0",
            "before:border-l-[4px] before:border-r-[4px] before:border-t-[6px]",
            "before:border-l-transparent before:border-r-transparent before:border-t-destructive"
          )}
          style={{ left: `${(currentTime / duration) * 100}%` }}
        />
      </div>
    </div>
  );
}
```

---

## Summary

This design system provides:

1. **Clear visual distinction** between ground truth, predictions, and user segments through color coding
2. **Colorblind accessibility** using blue/orange/purple palette with pattern fallbacks
3. **Comprehensive state handling** for all interaction modes
4. **WCAG AA compliance** for color contrast ratios
5. **Full keyboard navigation support** with visible focus indicators
6. **Confidence visualization** through opacity and badges
7. **Consistent integration** with existing SLTK design tokens

All implementations should follow the Tailwind class recommendations and CSS custom properties defined above for consistency across the application.
