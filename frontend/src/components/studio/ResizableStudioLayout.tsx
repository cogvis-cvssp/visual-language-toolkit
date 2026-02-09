/**
 * ResizableStudioLayout - Two-panel resizable layout for Studio
 *
 * Uses react-resizable-panels v4 (Group, Panel, Separator API).
 * Supports horizontal (side-by-side) and vertical (stacked) orientations.
 * Panel sizes persist to localStorage via useDefaultLayout.
 *
 * NOTE: In v4, numeric size values are pixels, strings are percentages.
 * Always use string values like "50" for 50%.
 */

import { type ReactNode } from 'react'
import { Group, Panel, Separator, useDefaultLayout } from 'react-resizable-panels'
import { cn } from '@/lib/utils'

export interface ResizableStudioLayoutProps {
  /** Layout orientation: horizontal = side-by-side, vertical = stacked */
  direction: 'horizontal' | 'vertical'
  /** Content for the video (left/top) panel */
  videoContent: ReactNode
  /** Content for the data (right/bottom) panel */
  dataContent: ReactNode
  /** Optional class for the outer container */
  className?: string
}

const VIDEO_PANEL_ID = 'studio-video'
const DATA_PANEL_ID = 'studio-data'

export function ResizableStudioLayout({
  direction,
  videoContent,
  dataContent,
  className,
}: ResizableStudioLayoutProps) {
  // Separate storage key per orientation so each layout remembers its own sizes
  const { defaultLayout, onLayoutChanged } = useDefaultLayout({
    id: `studio-layout-${direction}`,
    storage: localStorage,
    panelIds: [VIDEO_PANEL_ID, DATA_PANEL_ID],
  })

  return (
    <Group
      orientation={direction}
      defaultLayout={defaultLayout}
      onLayoutChanged={onLayoutChanged}
      className={cn('flex-1', className)}
    >
      <Panel
        id={VIDEO_PANEL_ID}
        defaultSize="50"
        minSize="25"
        maxSize="75"
        className="flex flex-col overflow-hidden"
      >
        {videoContent}
      </Panel>

      <Separator
        className={cn(
          direction === 'horizontal'
            ? 'w-2 hover:w-2.5'
            : 'h-2 hover:h-2.5',
          'bg-border/60 hover:bg-primary/30 transition-colors duration-100'
        )}
      />

      <Panel
        id={DATA_PANEL_ID}
        defaultSize="50"
        minSize="25"
        className="flex flex-col overflow-hidden"
      >
        {dataContent}
      </Panel>
    </Group>
  )
}
