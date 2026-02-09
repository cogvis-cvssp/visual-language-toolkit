import { formatTime } from '@/lib/utils'

export interface PlayheadProps {
  /** Current playback time in seconds */
  currentTime: number
  /** Visible window start time */
  viewStart: number
  /** Visible window end time */
  viewEnd: number
  /** Height of the playhead line */
  height: number
}

export function Playhead({ currentTime, viewStart, viewEnd, height }: PlayheadProps) {
  // Don't render if outside visible range
  if (currentTime < viewStart || currentTime > viewEnd) {
    return null
  }

  const duration = viewEnd - viewStart
  const position = ((currentTime - viewStart) / duration) * 100

  return (
    <div
      className="absolute top-0 pointer-events-none z-30"
      style={{
        left: `${position}%`,
        height,
        willChange: 'left',
      }}
    >
      {/* Triangle indicator at top */}
      <div className="absolute -top-1 left-1/2 -translate-x-1/2 w-0 h-0 border-l-[5px] border-l-transparent border-r-[5px] border-r-transparent border-t-[6px] border-t-red-500" />
      {/* Vertical line */}
      <div className="absolute top-0 left-1/2 -translate-x-[0.5px] w-[1.5px] bg-red-500 h-full" />
      {/* Time label */}
      <div className="absolute -top-5 left-1/2 -translate-x-1/2 bg-red-500 text-white text-[9px] px-1 rounded font-mono whitespace-nowrap">
        {formatTime(currentTime)}
      </div>
    </div>
  )
}

export default Playhead
