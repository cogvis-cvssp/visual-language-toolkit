import { useEffect, useState, lazy, Suspense } from 'react'
import { AlertCircle } from 'lucide-react'
import { useQuery } from '@tanstack/react-query'

// Lazy load the Three.js viewer to reduce initial bundle size
const ThreeJSViewer = lazy(() =>
  import('@/components/viewer/PoseViewer3D')
    .then((m) => ({ default: m.PoseViewer3D }))
    .catch(() => ({
      default: () => (
        <div className="flex items-center justify-center h-full text-muted-foreground font-mono text-sm">
          3D_VIEWER_LOAD_FAILED
        </div>
      ),
    }))
)

interface PoseViewer3DProps {
  poseData?: number[][]  // 2D pose data for fallback
  mode: '3d' | 'mesh'
  wilorPath?: string
  nlfPath?: string
  frame: number
  width?: number
  height?: number
}

interface HandData {
  vertices?: number[][]
  joints?: number[][]
  confidence?: number[]
}

interface BodyData {
  vertices?: number[][]
  joints?: number[][]
  confidence?: number[]
}

/**
 * Fetch WiLoR hand pose data for a specific frame from H5 file
 */
async function fetchWilorFrame(path: string, frame: number): Promise<{ left?: HandData; right?: HandData } | null> {
  try {
    const response = await fetch(`/api/poses/frame?path=${encodeURIComponent(path)}&frame=${frame}`)
    if (!response.ok) return null

    const data = await response.json()
    if (!data.data) return null

    // WiLoR H5 files store hand keypoints
    // Format: [42, 3] for both hands (21 joints per hand)
    const poseData = data.data as number[][]

    // Split into left and right hands (first 21 = left, next 21 = right)
    const leftJoints = poseData.slice(0, 21)
    const rightJoints = poseData.slice(21, 42)

    // Check if hands have valid data (not all zeros)
    const hasLeft = leftJoints.some((j: number[]) => j.some((v: number) => v !== 0))
    const hasRight = rightJoints.some((j: number[]) => j.some((v: number) => v !== 0))

    const leftConfidence = data.confidence?.slice(0, 21)
    const rightConfidence = data.confidence?.slice(21, 42)

    return {
      left: hasLeft ? { joints: leftJoints, confidence: leftConfidence } : undefined,
      right: hasRight ? { joints: rightJoints, confidence: rightConfidence } : undefined,
    }
  } catch (err) {
    console.error('Failed to fetch WiLoR frame:', err)
    return null
  }
}

/**
 * Fetch NLF body pose data for a specific frame from H5 file
 */
async function fetchNlfFrame(path: string, frame: number): Promise<BodyData | null> {
  try {
    const response = await fetch(`/api/poses/frame?path=${encodeURIComponent(path)}&frame=${frame}`)
    if (!response.ok) return null

    const data = await response.json()
    if (!data.data) return null

    // NLF/SMPL-X format stores body joints
    return {
      joints: data.data,
      confidence: data.confidence,
    }
  } catch (err) {
    console.error('Failed to fetch NLF frame:', err)
    return null
  }
}

export function PoseViewer3D({
  poseData: _poseData, // Reserved for 2D fallback
  mode,
  wilorPath,
  nlfPath,
  frame,
  width = 350,
  height = 350,
}: PoseViewer3DProps) {
  const [error, setError] = useState<string | null>(null)

  // Fetch WiLoR hand data
  const { data: handData, isLoading: handLoading } = useQuery({
    queryKey: ['wilor-frame', wilorPath, frame],
    queryFn: () => fetchWilorFrame(wilorPath!, frame),
    enabled: !!wilorPath,
    staleTime: 5000, // Cache for 5 seconds
    retry: false,
  })

  // Fetch NLF body data
  const { data: bodyData, isLoading: bodyLoading } = useQuery({
    queryKey: ['nlf-frame', nlfPath, frame],
    queryFn: () => fetchNlfFrame(nlfPath!, frame),
    enabled: !!nlfPath,
    staleTime: 5000,
    retry: false,
  })

  const isLoading = (wilorPath && handLoading) || (nlfPath && bodyLoading)

  // Check for errors
  useEffect(() => {
    if (!wilorPath && !nlfPath) {
      setError('No 3D pose data available. Extract WiLoR or NLF features first.')
    } else {
      setError(null)
    }
  }, [wilorPath, nlfPath])

  // Loading state
  if (isLoading) {
    return (
      <div
        style={{ width, height }}
        className="flex items-center justify-center bg-muted/50 rounded-sm"
      >
        <div className="text-center text-muted-foreground">
          <div className="animate-spin w-8 h-8 border-2 border-primary border-t-transparent rounded-full mx-auto mb-2" />
          <p className="text-sm font-mono">LOADING_3D_DATA...</p>
        </div>
      </div>
    )
  }

  // Error state
  if (error) {
    return (
      <div
        style={{ width, height }}
        className="flex items-center justify-center bg-muted/50 rounded-sm"
      >
        <div className="text-center text-muted-foreground p-4">
          <AlertCircle className="w-8 h-8 mx-auto mb-2" />
          <p className="text-sm">{error}</p>
        </div>
      </div>
    )
  }

  // Check if we have any actual 3D data to render
  const hasHandData = handData && (handData.left || handData.right)
  const hasBodyData = bodyData && bodyData.joints && bodyData.joints.length > 0

  // No data available after fetch - show placeholder with info
  if (!hasHandData && !hasBodyData) {
    return (
      <div
        style={{ width, height }}
        className="relative bg-gradient-to-br from-background to-card rounded-sm overflow-hidden"
      >
        <div className="absolute inset-0 flex items-center justify-center">
          <div className="text-center">
            <div className="relative w-32 h-48 mx-auto">
              {/* Simple 3D representation placeholder */}
              <svg viewBox="0 0 100 150" className="w-full h-full opacity-40">
                {/* Head */}
                <circle cx="50" cy="20" r="12" fill="none" stroke="#60a5fa" strokeWidth="2" />
                {/* Body */}
                <line x1="50" y1="32" x2="50" y2="80" stroke="#60a5fa" strokeWidth="2" />
                {/* Arms */}
                <line x1="50" y1="45" x2="20" y2="70" stroke="#60a5fa" strokeWidth="2" />
                <line x1="50" y1="45" x2="80" y2="70" stroke="#60a5fa" strokeWidth="2" />
                {/* Hands */}
                <circle cx="20" cy="70" r="6" fill="#f97316" stroke="#f97316" strokeWidth="1" />
                <circle cx="80" cy="70" r="6" fill="#f97316" stroke="#f97316" strokeWidth="1" />
                {/* Legs */}
                <line x1="50" y1="80" x2="30" y2="130" stroke="#60a5fa" strokeWidth="2" />
                <line x1="50" y1="80" x2="70" y2="130" stroke="#60a5fa" strokeWidth="2" />
                {/* Joints */}
                <circle cx="50" cy="45" r="3" fill="#22c55e" />
                <circle cx="50" cy="80" r="3" fill="#22c55e" />
              </svg>
            </div>

            <div className="mt-4 text-xs text-muted-foreground">
              <p className="font-mono">{mode === 'mesh' ? 'MESH_VIEW' : '3D_SKELETON'}</p>
              <p className="mt-1">Frame: {frame}</p>
              <p className="text-yellow-400 mt-2">No detection in this frame</p>
              {wilorPath && <p className="text-muted-foreground text-[10px] truncate max-w-[200px]">{wilorPath.split('/').pop()}</p>}
              {nlfPath && <p className="text-muted-foreground text-[10px] truncate max-w-[200px]">{nlfPath.split('/').pop()}</p>}
            </div>
          </div>
        </div>

        {/* Mode indicator */}
        <div className="absolute top-2 right-2 px-2 py-1 bg-card/80 rounded text-xs text-foreground font-mono">
          {mode === 'mesh' ? 'MESH' : '3D'}
        </div>
      </div>
    )
  }

  // Map our mode to Three.js viewer mode
  const viewMode = mode === 'mesh' ? 'mesh' : 'skeleton'

  // Render the actual 3D viewer
  return (
    <Suspense
      fallback={
        <div
          style={{ width, height }}
          className="flex items-center justify-center bg-muted/50 rounded-sm"
        >
          <div className="text-center text-muted-foreground">
            <div className="animate-spin w-8 h-8 border-2 border-primary border-t-transparent rounded-full mx-auto mb-2" />
            <p className="text-sm font-mono">LOADING_3D_VIEWER...</p>
          </div>
        </div>
      }
    >
      <ThreeJSViewer
        handData={handData ?? undefined}
        bodyData={bodyData ?? undefined}
        viewMode={viewMode}
        showLeftHand={true}
        showRightHand={true}
        showBody={!!bodyData}
        width={width}
        height={height}
        showConfidence={true}
        backgroundColor="#1e293b"
        autoRotate={false}
      />
    </Suspense>
  )
}
