import { useRef, useMemo } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { OrbitControls, Line, Html } from '@react-three/drei'
import * as THREE from 'three'
import { cn } from '@/lib/utils'

/**
 * MANO hand joint connections (21 joints per hand)
 * Wrist (0) -> Finger tips (4, 8, 12, 16, 20)
 */
const MANO_HAND_CONNECTIONS: [number, number][] = [
  // Thumb: wrist -> CMC -> MCP -> IP -> tip
  [0, 1], [1, 2], [2, 3], [3, 4],
  // Index: wrist -> MCP -> PIP -> DIP -> tip
  [0, 5], [5, 6], [6, 7], [7, 8],
  // Middle: wrist -> MCP -> PIP -> DIP -> tip
  [0, 9], [9, 10], [10, 11], [11, 12],
  // Ring: wrist -> MCP -> PIP -> DIP -> tip
  [0, 13], [13, 14], [14, 15], [15, 16],
  // Pinky: wrist -> MCP -> PIP -> DIP -> tip
  [0, 17], [17, 18], [18, 19], [19, 20],
  // Palm connections
  [5, 9], [9, 13], [13, 17],
]

/**
 * SMPL-X body skeleton connections (55 joints)
 * Based on SMPL-X joint ordering
 */
const SMPLX_BODY_CONNECTIONS: [number, number][] = [
  // Spine
  [0, 1], [1, 2], [2, 3],  // Pelvis -> spine -> spine1 -> spine2
  [3, 6], [6, 9], [9, 12], [12, 15],  // spine2 -> spine3 -> neck -> head -> head_top

  // Left arm
  [9, 13], [13, 16], [16, 18], [18, 20],  // neck -> left_collar -> left_shoulder -> left_elbow -> left_wrist

  // Right arm
  [9, 14], [14, 17], [17, 19], [19, 21],  // neck -> right_collar -> right_shoulder -> right_elbow -> right_wrist

  // Left leg
  [0, 1], [1, 4], [4, 7], [7, 10],  // pelvis -> left_hip -> left_knee -> left_ankle -> left_foot

  // Right leg
  [0, 2], [2, 5], [5, 8], [8, 11],  // pelvis -> right_hip -> right_knee -> right_ankle -> right_foot
]

/**
 * Get color based on confidence value
 */
function getConfidenceColor(confidence: number): THREE.Color {
  if (confidence >= 0.8) return new THREE.Color(0x4ade80)  // Green - high confidence
  if (confidence >= 0.5) return new THREE.Color(0xfbbf24)  // Yellow - medium confidence
  return new THREE.Color(0xef4444)  // Red - low confidence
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

export interface PoseViewer3DProps {
  handData?: {
    left?: HandData
    right?: HandData
  }
  bodyData?: BodyData
  viewMode: 'skeleton' | 'mesh' | 'both'
  showLeftHand?: boolean
  showRightHand?: boolean
  showBody?: boolean
  width?: number
  height?: number
  className?: string
  showConfidence?: boolean
  backgroundColor?: string
  autoRotate?: boolean
}

/**
 * 3D joint sphere component with confidence-based coloring
 */
function Joint({
  position,
  confidence = 1,
  showConfidence = false,
  baseColor,
}: {
  position: [number, number, number]
  confidence?: number
  showConfidence?: boolean
  baseColor: THREE.Color
}) {
  const color = showConfidence ? getConfidenceColor(confidence) : baseColor
  const scale = showConfidence ? 0.005 + confidence * 0.005 : 0.008

  return (
    <mesh position={position}>
      <sphereGeometry args={[scale, 16, 16]} />
      <meshStandardMaterial color={color} />
    </mesh>
  )
}

/**
 * Skeleton line component connecting joints
 */
function SkeletonLines({
  joints,
  connections,
  confidence,
  showConfidence = false,
  baseColor,
}: {
  joints: number[][]
  connections: [number, number][]
  confidence?: number[]
  showConfidence?: boolean
  baseColor: THREE.Color
}) {
  const lines = useMemo(() => {
    return connections
      .filter(([i, j]) => i < joints.length && j < joints.length)
      .map(([i, j]) => {
        const conf = confidence
          ? Math.min(confidence[i] ?? 1, confidence[j] ?? 1)
          : 1

        // Skip low confidence connections
        if (conf < 0.1) return null

        const color = showConfidence ? getConfidenceColor(conf) : baseColor

        return {
          points: [
            new THREE.Vector3(joints[i][0], joints[i][1], joints[i][2]),
            new THREE.Vector3(joints[j][0], joints[j][1], joints[j][2]),
          ],
          color,
          opacity: showConfidence ? 0.5 + conf * 0.5 : 1,
        }
      })
      .filter(Boolean)
  }, [joints, connections, confidence, showConfidence, baseColor])

  return (
    <>
      {lines.map((line, idx) => (
        <Line
          key={idx}
          points={line!.points}
          color={line!.color}
          lineWidth={2}
          transparent
          opacity={line!.opacity}
        />
      ))}
    </>
  )
}

/**
 * Hand mesh component using vertices
 */
function HandMesh({
  vertices,
  color,
  opacity = 0.8,
}: {
  vertices: number[][]
  color: THREE.Color
  opacity?: number
}) {
  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry()

    // Convert vertices to flat array
    const positions = new Float32Array(vertices.flat())
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3))

    // Compute normals for proper lighting
    geo.computeVertexNormals()

    return geo
  }, [vertices])

  return (
    <mesh geometry={geometry}>
      <meshStandardMaterial
        color={color}
        transparent
        opacity={opacity}
        side={THREE.DoubleSide}
        wireframe={false}
      />
    </mesh>
  )
}

/**
 * Wireframe mesh overlay
 */
function WireframeMesh({
  vertices,
  color,
}: {
  vertices: number[][]
  color: THREE.Color
}) {
  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry()
    const positions = new Float32Array(vertices.flat())
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3))
    return geo
  }, [vertices])

  return (
    <mesh geometry={geometry}>
      <meshBasicMaterial
        color={color}
        wireframe
        transparent
        opacity={0.3}
      />
    </mesh>
  )
}

/**
 * Body mesh component
 */
function BodyMesh({
  vertices,
  opacity = 0.6,
}: {
  vertices: number[][]
  opacity?: number
}) {
  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry()
    const positions = new Float32Array(vertices.flat())
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3))
    geo.computeVertexNormals()
    return geo
  }, [vertices])

  return (
    <mesh geometry={geometry}>
      <meshStandardMaterial
        color={new THREE.Color(0x60a5fa)}
        transparent
        opacity={opacity}
        side={THREE.DoubleSide}
      />
    </mesh>
  )
}

/**
 * Reference T-pose grid for body poses
 */
function TPoseReference({ visible }: { visible: boolean }) {
  if (!visible) return null

  return (
    <group>
      {/* Ground plane */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -1, 0]}>
        <planeGeometry args={[2, 2]} />
        <meshStandardMaterial
          color={new THREE.Color(0x334155)}
          transparent
          opacity={0.3}
        />
      </mesh>

      {/* Grid lines */}
      <gridHelper args={[2, 20, 0x475569, 0x334155]} position={[0, -1, 0]} />

      {/* Axis indicator */}
      <axesHelper args={[0.3]} position={[0, -0.99, 0]} />
    </group>
  )
}

/**
 * Hand skeleton and mesh group
 */
function Hand3D({
  data,
  side,
  viewMode,
  showConfidence = false,
}: {
  data: HandData
  side: 'left' | 'right'
  viewMode: 'skeleton' | 'mesh' | 'both'
  showConfidence?: boolean
}) {
  const baseColor = side === 'left'
    ? new THREE.Color(0x4ade80)   // Green for left hand
    : new THREE.Color(0xa855f7)   // Purple for right hand

  const { joints, vertices, confidence } = data
  const showSkeleton = viewMode === 'skeleton' || viewMode === 'both'
  const showMesh = viewMode === 'mesh' || viewMode === 'both'

  if (!joints || joints.length === 0) return null

  return (
    <group>
      {/* Mesh rendering */}
      {showMesh && vertices && vertices.length > 0 && (
        <>
          <HandMesh
            vertices={vertices}
            color={baseColor}
            opacity={viewMode === 'both' ? 0.5 : 0.8}
          />
          {viewMode === 'both' && (
            <WireframeMesh vertices={vertices} color={baseColor} />
          )}
        </>
      )}

      {/* Skeleton rendering */}
      {showSkeleton && (
        <>
          {/* Joint spheres */}
          {joints.map((joint, idx) => (
            <Joint
              key={`${side}-joint-${idx}`}
              position={[joint[0], joint[1], joint[2]]}
              confidence={confidence?.[idx]}
              showConfidence={showConfidence}
              baseColor={baseColor}
            />
          ))}

          {/* Bone lines */}
          <SkeletonLines
            joints={joints}
            connections={MANO_HAND_CONNECTIONS}
            confidence={confidence}
            showConfidence={showConfidence}
            baseColor={baseColor}
          />
        </>
      )}
    </group>
  )
}

/**
 * Body skeleton and mesh group
 */
function Body3D({
  data,
  viewMode,
  showConfidence = false,
}: {
  data: BodyData
  viewMode: 'skeleton' | 'mesh' | 'both'
  showConfidence?: boolean
}) {
  const baseColor = new THREE.Color(0x60a5fa)  // Blue for body
  const { joints, vertices, confidence } = data
  const showSkeleton = viewMode === 'skeleton' || viewMode === 'both'
  const showMesh = viewMode === 'mesh' || viewMode === 'both'

  if (!joints || joints.length === 0) return null

  return (
    <group>
      {/* Mesh rendering */}
      {showMesh && vertices && vertices.length > 0 && (
        <>
          <BodyMesh
            vertices={vertices}
            opacity={viewMode === 'both' ? 0.4 : 0.6}
          />
          {viewMode === 'both' && (
            <WireframeMesh vertices={vertices} color={baseColor} />
          )}
        </>
      )}

      {/* Skeleton rendering */}
      {showSkeleton && (
        <>
          {/* Joint spheres */}
          {joints.map((joint, idx) => (
            <Joint
              key={`body-joint-${idx}`}
              position={[joint[0], joint[1], joint[2]]}
              confidence={confidence?.[idx]}
              showConfidence={showConfidence}
              baseColor={baseColor}
            />
          ))}

          {/* Bone lines */}
          <SkeletonLines
            joints={joints}
            connections={SMPLX_BODY_CONNECTIONS}
            confidence={confidence}
            showConfidence={showConfidence}
            baseColor={baseColor}
          />
        </>
      )}
    </group>
  )
}

/**
 * Scene component containing all 3D elements
 */
function PoseScene({
  handData,
  bodyData,
  viewMode,
  showLeftHand = true,
  showRightHand = true,
  showBody = true,
  showConfidence = false,
  autoRotate = false,
}: Omit<PoseViewer3DProps, 'width' | 'height' | 'className' | 'backgroundColor'>) {
  const groupRef = useRef<THREE.Group>(null)

  // Auto-rotation animation
  useFrame((_, delta) => {
    if (autoRotate && groupRef.current) {
      groupRef.current.rotation.y += delta * 0.5
    }
  })

  // Center the scene based on data
  const center = useMemo(() => {
    const allJoints: number[][] = []

    if (showBody && bodyData?.joints) {
      allJoints.push(...bodyData.joints)
    }
    if (showLeftHand && handData?.left?.joints) {
      allJoints.push(...handData.left.joints)
    }
    if (showRightHand && handData?.right?.joints) {
      allJoints.push(...handData.right.joints)
    }

    if (allJoints.length === 0) return [0, 0, 0] as [number, number, number]

    const sum = allJoints.reduce(
      (acc, joint) => [acc[0] + joint[0], acc[1] + joint[1], acc[2] + joint[2]],
      [0, 0, 0]
    )

    return [
      -sum[0] / allJoints.length,
      -sum[1] / allJoints.length,
      -sum[2] / allJoints.length,
    ] as [number, number, number]
  }, [handData, bodyData, showLeftHand, showRightHand, showBody])

  return (
    <group ref={groupRef} position={center}>
      {/* Body */}
      {showBody && bodyData && (
        <Body3D
          data={bodyData}
          viewMode={viewMode}
          showConfidence={showConfidence}
        />
      )}

      {/* Left hand */}
      {showLeftHand && handData?.left && (
        <Hand3D
          data={handData.left}
          side="left"
          viewMode={viewMode}
          showConfidence={showConfidence}
        />
      )}

      {/* Right hand */}
      {showRightHand && handData?.right && (
        <Hand3D
          data={handData.right}
          side="right"
          viewMode={viewMode}
          showConfidence={showConfidence}
        />
      )}

      {/* T-pose reference for body */}
      <TPoseReference visible={showBody && !!bodyData} />
    </group>
  )
}

/**
 * Empty state component
 */
function EmptyState() {
  return (
    <Html center>
      <div className="text-muted-foreground text-sm bg-background/80 px-4 py-2 rounded-sm">
        No pose data available
      </div>
    </Html>
  )
}

/**
 * Legend component showing color meanings
 */
function ViewerLegend({
  showLeftHand,
  showRightHand,
  showBody,
  showConfidence,
}: {
  showLeftHand?: boolean
  showRightHand?: boolean
  showBody?: boolean
  showConfidence?: boolean
}) {
  return (
    <div className="absolute bottom-2 left-2 bg-background/80 backdrop-blur-sm rounded-sm p-2 text-xs space-y-1">
      {showBody && (
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 rounded-full bg-blue-400" />
          <span>Body</span>
        </div>
      )}
      {showLeftHand && (
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 rounded-full bg-green-400" />
          <span>Left Hand</span>
        </div>
      )}
      {showRightHand && (
        <div className="flex items-center gap-2">
          <div className="w-3 h-3 rounded-full bg-purple-400" />
          <span>Right Hand</span>
        </div>
      )}
      {showConfidence && (
        <div className="flex items-center gap-2 mt-2 pt-2 border-t border-border">
          <div className="flex gap-1">
            <div className="w-2 h-2 rounded-full bg-green-400" title="High" />
            <div className="w-2 h-2 rounded-full bg-yellow-400" title="Medium" />
            <div className="w-2 h-2 rounded-full bg-red-400" title="Low" />
          </div>
          <span>Confidence</span>
        </div>
      )}
    </div>
  )
}

/**
 * PoseViewer3D - 3D visualization component for MANO hand and SMPL-X body poses
 *
 * Renders 3D hand poses from WiLoR (MANO format) and body poses from NLF (SMPL-X format)
 * using Three.js with React Three Fiber.
 *
 * Features:
 * - Skeleton view with joints and bone connections
 * - Mesh view with MANO/SMPL-X vertices
 * - Combined skeleton + mesh view
 * - Confidence-based coloring
 * - Orbit controls for rotation, zoom, and pan
 * - Toggle visibility for left/right hands and body
 *
 * @example
 * ```tsx
 * <PoseViewer3D
 *   handData={{
 *     left: { joints: [...], vertices: [...] },
 *     right: { joints: [...], vertices: [...] }
 *   }}
 *   bodyData={{ joints: [...], vertices: [...] }}
 *   viewMode="both"
 *   showLeftHand={true}
 *   showRightHand={true}
 *   showBody={true}
 *   width={600}
 *   height={400}
 * />
 * ```
 */
export function PoseViewer3D({
  handData,
  bodyData,
  viewMode,
  showLeftHand = true,
  showRightHand = true,
  showBody = true,
  width = 600,
  height = 400,
  className,
  showConfidence = false,
  backgroundColor = '#1e293b',
  autoRotate = false,
}: PoseViewer3DProps) {
  const hasData = useMemo(() => {
    const hasHands = (showLeftHand && handData?.left?.joints?.length) ||
                     (showRightHand && handData?.right?.joints?.length)
    const hasBody = showBody && bodyData?.joints?.length
    return hasHands || hasBody
  }, [handData, bodyData, showLeftHand, showRightHand, showBody])

  return (
    <div
      className={cn('relative rounded-sm overflow-hidden', className)}
      style={{ width, height }}
    >
      <Canvas
        camera={{ position: [0, 0, 1.5], fov: 50 }}
        style={{ background: backgroundColor }}
      >
        {/* Lighting */}
        <ambientLight intensity={0.6} />
        <directionalLight position={[5, 5, 5]} intensity={0.8} />
        <directionalLight position={[-5, 5, -5]} intensity={0.4} />
        <pointLight position={[0, 2, 0]} intensity={0.3} />

        {/* Controls */}
        <OrbitControls
          enableDamping
          dampingFactor={0.05}
          rotateSpeed={0.5}
          zoomSpeed={0.8}
          panSpeed={0.5}
          minDistance={0.5}
          maxDistance={5}
        />

        {/* Scene content */}
        {hasData ? (
          <PoseScene
            handData={handData}
            bodyData={bodyData}
            viewMode={viewMode}
            showLeftHand={showLeftHand}
            showRightHand={showRightHand}
            showBody={showBody}
            showConfidence={showConfidence}
            autoRotate={autoRotate}
          />
        ) : (
          <EmptyState />
        )}
      </Canvas>

      {/* Legend overlay */}
      {hasData && (
        <ViewerLegend
          showLeftHand={showLeftHand && !!handData?.left}
          showRightHand={showRightHand && !!handData?.right}
          showBody={showBody && !!bodyData}
          showConfidence={showConfidence}
        />
      )}

      {/* View mode indicator */}
      <div className="absolute top-2 right-2 bg-background/80 backdrop-blur-sm rounded px-2 py-1 text-xs">
        {viewMode === 'skeleton' && 'Skeleton'}
        {viewMode === 'mesh' && 'Mesh'}
        {viewMode === 'both' && 'Skeleton + Mesh'}
      </div>
    </div>
  )
}

export default PoseViewer3D
