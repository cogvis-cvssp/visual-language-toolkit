# VLTK Design Tokens Reference

## Colors (HSL CSS Variables)
### Core
- `--background` / `--foreground`: page bg/text
- `--card` / `--card-foreground`: card surfaces
- `--popover` / `--popover-foreground`: popover surfaces
- `--primary` / `--primary-foreground`: CTA/accent (blue 220-215)
- `--secondary` / `--secondary-foreground`: subtle bg
- `--muted` / `--muted-foreground`: disabled/secondary text
- `--accent` / `--accent-foreground`: hover states
- `--destructive` / `--destructive-foreground`: errors (red)
- `--success` / `--success-foreground`: success (green 145)
- `--warning` / `--warning-foreground`: caution (amber 35-40)
- `--info` / `--info-foreground`: informational (blue 200)
- `--border`, `--border-strong`: edge colors
- `--input`, `--ring`: form element colors

### Segments
- gt: teal 180deg (ground truth)
- pred: orange 35deg (predictions)
- user: purple 260deg (user-created)
Each has: DEFAULT, hover, selected, muted, foreground

### Charts: `--chart-1` through `--chart-6`
### Tool categories: extraction(260), analysis(180), processing(320), io(35), glossing(145)

## Typography
- base: 14px/1.5, sm: 13px, xs: 11px, lg: 16px
- Font: Inter (sans), JetBrains Mono (mono)
- Headings: font-semibold tracking-tight

## Spacing (overridden default)
- 0.5=2px, 1=4px, 1.5=6px, 2=8px, 3=12px, 4=16px, 5=20px, 6=24px, 8=32px

## Border Radius
- All rounded to 2px max (sharp theme). Only `rounded-full` kept for circles.
- CSS variables: --radius-none=0, --radius-sm=1px, --radius-base=2px, --radius=2px

## Shadows
- sm/default/md/lg/xl: subtle drop shadows
- sharp/sharp-sm/sharp-lg: hard-edge offset shadows using border color

## Animations (CSS)
- fade-in: 150ms ease-out
- slide-up: 150ms ease-out (translateY 4px)
- slide-down: 150ms ease-out
- pulse-slow: 3s infinite
- slide: 1s ease-in-out infinite (for loading bars)

## Z-Index Scale
- dropdown: 100, sticky: 200, overlay: 300, modal: 400, popover: 500, tooltip: 600

## Grid Templates
- sidebar: 240px 1fr
- sidebar-sm: 200px 1fr
- content: 1fr 300px
- auto-fill: repeat(auto-fill, minmax(200px, 1fr))
