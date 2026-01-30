import { useRef, useEffect } from 'react'
import { cn, MEDIAPIPE_BODY_CONNECTIONS, HAND_CONNECTIONS } from '@/lib/utils'

interface PoseViewer2DProps {
  poseData?: number[][]  // [keypoint][x, y, z]
  confidence?: number[]
  format?: string
  width?: number
  height?: number
  className?: string
  showConfidence?: boolean
}

export function PoseViewer2D({
  poseData,
  confidence,
  format = 'mediapipe',
  width = 400,
  height = 400,
  className,
  showConfidence = false,
}: PoseViewer2DProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !poseData) return

    const ctx = canvas.getContext('2d')
    if (!ctx) return

    // Clear canvas
    ctx.clearRect(0, 0, width, height)
    ctx.fillStyle = '#1e293b'
    ctx.fillRect(0, 0, width, height)

    // Scale coordinates (assuming normalized 0-1)
    const scaleX = width * 0.8
    const scaleY = height * 0.8
    const offsetX = width * 0.1
    const offsetY = height * 0.1

    const scale = (point: number[]): [number, number] => {
      // Handle both normalized (0-1) and pixel coordinates
      const x = point[0] < 2 ? point[0] * scaleX + offsetX : point[0]
      const y = point[1] < 2 ? point[1] * scaleY + offsetY : point[1]
      return [x, y]
    }

    // Determine connections based on format
    let connections: [number, number][]
    let leftHandOffset = 33
    let rightHandOffset = 54

    if (format === 'mediapipe') {
      connections = MEDIAPIPE_BODY_CONNECTIONS
    } else if (format === 'wilor') {
      // WiLoR only has hands: [left_hand(21), right_hand(21)]
      connections = []
      leftHandOffset = 0
      rightHandOffset = 21
    } else {
      connections = []
    }

    // Draw body connections
    ctx.strokeStyle = '#60a5fa'
    ctx.lineWidth = 2
    connections.forEach(([i, j]) => {
      if (i >= poseData.length || j >= poseData.length) return
      const [x1, y1] = scale(poseData[i])
      const [x2, y2] = scale(poseData[j])

      const c1 = confidence?.[i] ?? 1
      const c2 = confidence?.[j] ?? 1
      if (c1 < 0.1 || c2 < 0.1) return

      ctx.beginPath()
      ctx.moveTo(x1, y1)
      ctx.lineTo(x2, y2)
      ctx.stroke()
    })

    // Draw hand connections (left hand - green)
    ctx.strokeStyle = '#4ade80'
    HAND_CONNECTIONS.forEach(([i, j]) => {
      const li = leftHandOffset + i
      const lj = leftHandOffset + j
      if (li >= poseData.length || lj >= poseData.length) return

      const [x1, y1] = scale(poseData[li])
      const [x2, y2] = scale(poseData[lj])

      const c1 = confidence?.[li] ?? 1
      const c2 = confidence?.[lj] ?? 1
      if (c1 < 0.1 || c2 < 0.1) return

      ctx.beginPath()
      ctx.moveTo(x1, y1)
      ctx.lineTo(x2, y2)
      ctx.stroke()
    })

    // Draw hand connections (right hand - purple)
    ctx.strokeStyle = '#a855f7'
    HAND_CONNECTIONS.forEach(([i, j]) => {
      const ri = rightHandOffset + i
      const rj = rightHandOffset + j
      if (ri >= poseData.length || rj >= poseData.length) return

      const [x1, y1] = scale(poseData[ri])
      const [x2, y2] = scale(poseData[rj])

      const c1 = confidence?.[ri] ?? 1
      const c2 = confidence?.[rj] ?? 1
      if (c1 < 0.1 || c2 < 0.1) return

      ctx.beginPath()
      ctx.moveTo(x1, y1)
      ctx.lineTo(x2, y2)
      ctx.stroke()
    })

    // Draw keypoints
    poseData.forEach((point, idx) => {
      const [x, y] = scale(point)
      const conf = confidence?.[idx] ?? 1

      if (conf < 0.1) return

      // Color based on body part
      if (idx < leftHandOffset) {
        ctx.fillStyle = '#60a5fa' // Body - blue
      } else if (idx < rightHandOffset) {
        ctx.fillStyle = '#4ade80' // Left hand - green
      } else {
        ctx.fillStyle = '#a855f7' // Right hand - purple
      }

      const radius = showConfidence ? 3 + conf * 3 : 4

      ctx.beginPath()
      ctx.arc(x, y, radius, 0, Math.PI * 2)
      ctx.fill()

      // Draw confidence indicator
      if (showConfidence && conf < 0.8) {
        ctx.strokeStyle = conf < 0.5 ? '#ef4444' : '#f59e0b'
        ctx.lineWidth = 1
        ctx.beginPath()
        ctx.arc(x, y, radius + 2, 0, Math.PI * 2)
        ctx.stroke()
      }
    })

  }, [poseData, confidence, format, width, height, showConfidence])

  if (!poseData) {
    return (
      <div className={cn('pose-canvas flex items-center justify-center', className)} style={{ width, height }}>
        <span className="text-muted-foreground">No pose data</span>
      </div>
    )
  }

  return (
    <canvas
      ref={canvasRef}
      width={width}
      height={height}
      className={cn('pose-canvas rounded-lg', className)}
    />
  )
}
