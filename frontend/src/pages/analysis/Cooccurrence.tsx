import { useState, useMemo, useRef, useEffect } from 'react'
import { Link } from 'react-router-dom'
import { AnalysisHelp } from '@/components/AnalysisHelp'
import {
  Grid3X3,
  Database,
  Loader2,
  ArrowLeft,
  Download,
  Filter,
  Search,
  Layers,
} from 'lucide-react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/Tabs'
import { useCorpusCooccurrenceMatrix, useCorpusCooccurrenceSearch, useAvailableTiers, useCrossTierCooccurrence } from '@/hooks/useLinguistic'
import { useActiveWorkspaceName } from '@/components/WorkspaceDatasetSelector'
import { ClickableGloss } from '@/components/explore/ClickableGloss'
import { TierBadge } from '@/components/TierBadge'
import { useTierCategoryMap, getTierColors, formatLabel } from '@/lib/tierColors'
import MetadataFilter from '@/components/MetadataFilter'
import SourceFilter from '@/components/SourceFilter'
import TierPicker from '@/components/TierPicker'
import type { FilterParams } from '@/api'

// ============================================================================
// Force-Directed Network Graph
// ============================================================================

interface GraphNode {
  id: string
  x: number
  y: number
  vx: number
  vy: number
  frequency: number
  radius: number
}

interface GraphEdge {
  source: number
  target: number
  weight: number
}

function computeForceLayout(
  glosses: string[],
  matrix: number[][],
  frequencies: Record<string, number>,
  width: number,
  height: number,
  edgeThreshold: number,
): { nodes: GraphNode[]; edges: GraphEdge[] } {
  const maxFreq = Math.max(...glosses.map((g) => frequencies[g] || 1))

  // Initialize nodes in a circle
  const nodes: GraphNode[] = glosses.map((g, i) => {
    const angle = (2 * Math.PI * i) / glosses.length
    const r = Math.min(width, height) * 0.35
    const freq = frequencies[g] || 1
    return {
      id: g,
      x: width / 2 + r * Math.cos(angle),
      y: height / 2 + r * Math.sin(angle),
      vx: 0,
      vy: 0,
      frequency: freq,
      radius: 4 + (freq / maxFreq) * 16,
    }
  })

  // Build edges above threshold
  const maxWeight = Math.max(...matrix.flat())
  const edges: GraphEdge[] = []
  for (let i = 0; i < glosses.length; i++) {
    for (let j = i + 1; j < glosses.length; j++) {
      const w = matrix[i][j]
      if (w >= edgeThreshold) {
        edges.push({ source: i, target: j, weight: w })
      }
    }
  }

  // Run force simulation
  const iterations = 300
  const repulsion = 1500
  const attraction = 0.005
  const damping = 0.9
  const centerPull = 0.01

  for (let iter = 0; iter < iterations; iter++) {
    const temp = 1 - iter / iterations // cooling

    // Repulsion between all pairs
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const dx = nodes[i].x - nodes[j].x
        const dy = nodes[i].y - nodes[j].y
        const dist = Math.max(Math.sqrt(dx * dx + dy * dy), 1)
        const force = (repulsion * temp) / (dist * dist)
        const fx = (dx / dist) * force
        const fy = (dy / dist) * force
        nodes[i].vx += fx
        nodes[i].vy += fy
        nodes[j].vx -= fx
        nodes[j].vy -= fy
      }
    }

    // Attraction along edges
    for (const edge of edges) {
      const s = nodes[edge.source]
      const t = nodes[edge.target]
      const dx = t.x - s.x
      const dy = t.y - s.y
      const dist = Math.max(Math.sqrt(dx * dx + dy * dy), 1)
      const normalizedWeight = edge.weight / maxWeight
      const force = attraction * dist * normalizedWeight * temp
      const fx = (dx / dist) * force
      const fy = (dy / dist) * force
      s.vx += fx
      s.vy += fy
      t.vx -= fx
      t.vy -= fy
    }

    // Center gravity
    for (const node of nodes) {
      node.vx += (width / 2 - node.x) * centerPull
      node.vy += (height / 2 - node.y) * centerPull
    }

    // Apply velocity with damping
    for (const node of nodes) {
      node.vx *= damping
      node.vy *= damping
      node.x += node.vx
      node.y += node.vy
      // Keep in bounds
      node.x = Math.max(30, Math.min(width - 30, node.x))
      node.y = Math.max(30, Math.min(height - 30, node.y))
    }
  }

  return { nodes, edges }
}

function NetworkGraph({
  matrixData,
  onSelectGloss,
}: {
  matrixData: { glosses: string[]; matrix: number[][]; frequencies: Record<string, number> }
  onSelectGloss: (gloss: string) => void
}) {
  const svgRef = useRef<SVGSVGElement>(null)
  const [hoveredNode, setHoveredNode] = useState<string | null>(null)
  const [edgeThreshold, setEdgeThreshold] = useState(2)
  const width = 800
  const height = 600

  const { nodes, edges } = useMemo(
    () =>
      computeForceLayout(
        matrixData.glosses,
        matrixData.matrix,
        matrixData.frequencies,
        width,
        height,
        edgeThreshold,
      ),
    [matrixData, edgeThreshold],
  )

  const maxEdgeWeight = useMemo(
    () => Math.max(...edges.map((e) => e.weight), 1),
    [edges],
  )

  // Highlighted edges when hovering a node
  const highlightedEdges = useMemo(() => {
    if (!hoveredNode) return new Set<number>()
    const nodeIdx = matrixData.glosses.indexOf(hoveredNode)
    const set = new Set<number>()
    edges.forEach((e, i) => {
      if (e.source === nodeIdx || e.target === nodeIdx) set.add(i)
    })
    return set
  }, [hoveredNode, edges, matrixData.glosses])

  const connectedNodes = useMemo(() => {
    if (!hoveredNode) return new Set<string>()
    const set = new Set<string>([hoveredNode])
    const nodeIdx = matrixData.glosses.indexOf(hoveredNode)
    edges.forEach((e) => {
      if (e.source === nodeIdx) set.add(matrixData.glosses[e.target])
      if (e.target === nodeIdx) set.add(matrixData.glosses[e.source])
    })
    return set
  }, [hoveredNode, edges, matrixData.glosses])

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-4">
        <label className="text-sm text-muted-foreground">
          Edge threshold: {edgeThreshold}
        </label>
        <input
          type="range"
          min="1"
          max={Math.max(Math.floor(maxEdgeWeight * 0.5), 2)}
          value={edgeThreshold}
          onChange={(e) => setEdgeThreshold(parseInt(e.target.value))}
          className="w-48 h-2 bg-muted cursor-pointer"
        />
        <span className="text-xs text-muted-foreground">
          {edges.length} edges shown
        </span>
      </div>

      <div className="border bg-card overflow-hidden">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${width} ${height}`}
          className="w-full"
          style={{ maxHeight: '600px' }}
        >
          {/* Edges */}
          {edges.map((edge, i) => {
            const s = nodes[edge.source]
            const t = nodes[edge.target]
            const isHighlighted = highlightedEdges.has(i)
            const opacity = hoveredNode
              ? isHighlighted
                ? 0.8
                : 0.05
              : 0.15 + (edge.weight / maxEdgeWeight) * 0.4
            const strokeWidth = hoveredNode
              ? isHighlighted
                ? 1 + (edge.weight / maxEdgeWeight) * 3
                : 0.5
              : 0.5 + (edge.weight / maxEdgeWeight) * 2
            return (
              <line
                key={i}
                x1={s.x}
                y1={s.y}
                x2={t.x}
                y2={t.y}
                stroke="hsl(var(--primary))"
                strokeOpacity={opacity}
                strokeWidth={strokeWidth}
              />
            )
          })}

          {/* Nodes */}
          {nodes.map((node) => {
            const isHovered = hoveredNode === node.id
            const isConnected = connectedNodes.has(node.id)
            const dimmed = hoveredNode && !isConnected
            return (
              <g
                key={node.id}
                onMouseEnter={() => setHoveredNode(node.id)}
                onMouseLeave={() => setHoveredNode(null)}
                onClick={() => onSelectGloss(node.id)}
                className="cursor-pointer"
              >
                <circle
                  cx={node.x}
                  cy={node.y}
                  r={isHovered ? node.radius + 3 : node.radius}
                  fill={
                    isHovered
                      ? 'hsl(var(--primary))'
                      : dimmed
                        ? 'hsl(var(--muted))'
                        : 'hsl(var(--primary) / 0.7)'
                  }
                  stroke={isHovered ? 'hsl(var(--foreground))' : 'hsl(var(--background))'}
                  strokeWidth={isHovered ? 2 : 1}
                />
                {(node.radius > 8 || isHovered || isConnected) && (
                  <text
                    x={node.x}
                    y={node.y - node.radius - 4}
                    textAnchor="middle"
                    fontSize={isHovered ? 12 : 9}
                    fontFamily="monospace"
                    fill={dimmed ? 'hsl(var(--muted-foreground) / 0.3)' : 'hsl(var(--foreground))'}
                    fontWeight={isHovered ? 'bold' : 'normal'}
                  >
                    {node.id.toUpperCase()}
                  </text>
                )}
              </g>
            )
          })}
        </svg>
      </div>

      <p className="text-xs text-muted-foreground">
        Node size = frequency. Edge thickness = co-occurrence count.
        Hover to highlight connections. Click a node to search its collocates.
      </p>
    </div>
  )
}

// ============================================================================
// Main Component
// ============================================================================

export function CooccurrenceAnalysis() {
  const workspace = useActiveWorkspaceName()

  const [topN, setTopN] = useState(30)
  const [windowSize, setWindowSize] = useState(2)
  const [targetGloss, setTargetGloss] = useState('')
  const [searchedGloss, setSearchedGloss] = useState('')
  const [filterGloss, setFilterGloss] = useState('')
  const [activeTab, setActiveTab] = useState('matrix')
  const [filters, setFilters] = useState<FilterParams>({})
  const [source, setSource] = useState<'all' | 'human' | 'model'>('all')

  const effectiveFilters = useMemo(() => ({
    ...filters,
    source: source === 'all' ? undefined : source,
  }), [filters, source])

  // Cross-tier state
  const [rowTierIds, setRowTierIds] = useState<string[]>([])
  const [colTierIds, setColTierIds] = useState<string[]>([])
  const [topNRows, setTopNRows] = useState(30)
  const [topNCols, setTopNCols] = useState(30)
  const [crossTierInitialized, setCrossTierInitialized] = useState(false)

  const tierCategoryMap = useTierCategoryMap()
  const { data: availableTiers } = useAvailableTiers(workspace ?? undefined)

  // Determine the dominant category for each cross-tier axis
  const rowAxisCategory = useMemo(() => {
    if (rowTierIds.length === 0) return undefined
    const cats = rowTierIds.map(id => tierCategoryMap.get(id) ?? 'other')
    const counts: Record<string, number> = {}
    for (const c of cats) counts[c] = (counts[c] ?? 0) + 1
    return Object.entries(counts).sort((a, b) => b[1] - a[1])[0]?.[0]
  }, [rowTierIds, tierCategoryMap])

  const colAxisCategory = useMemo(() => {
    if (colTierIds.length === 0) return undefined
    const cats = colTierIds.map(id => tierCategoryMap.get(id) ?? 'other')
    const counts: Record<string, number> = {}
    for (const c of cats) counts[c] = (counts[c] ?? 0) + 1
    return Object.entries(counts).sort((a, b) => b[1] - a[1])[0]?.[0]
  }, [colTierIds, tierCategoryMap])

  // Fetch co-occurrence matrix data (for matrix visualization)
  const {
    data: matrixData,
    isLoading: isLoadingMatrix,
    isError: isMatrixError,
    error: matrixError,
  } = useCorpusCooccurrenceMatrix(topN, windowSize, workspace ?? undefined, effectiveFilters)

  // Fetch co-occurrence data for specific target gloss (for search)
  const {
    data: searchResults,
    isLoading: isLoadingSearch,
    isError: isSearchError,
    error: searchError,
  } = useCorpusCooccurrenceSearch(searchedGloss, windowSize, 500, workspace ?? undefined, effectiveFilters)

  // Cross-tier co-occurrence
  const {
    data: crossTierData,
    isLoading: isLoadingCrossTier,
    isError: isCrossTierError,
    error: crossTierError,
  } = useCrossTierCooccurrence(rowTierIds, colTierIds, topNRows, topNCols, 0, workspace ?? undefined, effectiveFilters)

  // Auto-default tiers when switching to cross-tier tab for the first time
  useEffect(() => {
    if (activeTab === 'cross-tier' && !crossTierInitialized && availableTiers && availableTiers.length > 0) {
      const glossTiers = availableTiers.filter(t => t.suggested_category === 'gloss').map(t => t.tier_id)
      const nmTiers = availableTiers.filter(t => t.suggested_category === 'nonmanual').map(t => t.tier_id)
      if (glossTiers.length > 0 && rowTierIds.length === 0) setRowTierIds(glossTiers)
      if (nmTiers.length > 0 && colTierIds.length === 0) setColTierIds(nmTiers)
      setCrossTierInitialized(true)
    }
  }, [activeTab, crossTierInitialized, availableTiers, rowTierIds.length, colTierIds.length])

  // Handle gloss search
  const handleSearch = () => {
    if (targetGloss.trim()) {
      setSearchedGloss(targetGloss.trim())
      setActiveTab('search')
    }
  }

  // Filter search results
  const filteredSearchData = useMemo(() => {
    if (!searchResults) return []
    let results = [...searchResults]

    if (filterGloss) {
      const filter = filterGloss.toLowerCase()
      results = results.filter((r) => r.label.toLowerCase().includes(filter))
    }

    return results.sort((a, b) => b.count - a.count)
  }, [searchResults, filterGloss])

  // Get cell color based on frequency
  const getCellColor = (value: number, maxValue: number) => {
    if (value === 0) return 'bg-muted'
    const intensity = Math.min(value / Math.max(maxValue * 0.5, 1), 1)
    if (intensity < 0.25) return 'bg-orange-100 dark:bg-orange-900/30'
    if (intensity < 0.5) return 'bg-orange-300 dark:bg-orange-700/50'
    if (intensity < 0.75) return 'bg-orange-500 dark:bg-orange-600'
    return 'bg-orange-700 dark:bg-orange-500 text-white'
  }

  // Find max value in matrix for color scaling
  const maxMatrixValue = useMemo(() => {
    if (!matrixData?.matrix) return 1
    return Math.max(...matrixData.matrix.flat())
  }, [matrixData?.matrix])

  // Export matrix to CSV
  const exportMatrixToCSV = () => {
    if (!matrixData) return

    const header = ['', ...matrixData.glosses].join(',')
    const rows = matrixData.matrix.map((row, i) =>
      [matrixData.glosses[i], ...row].join(',')
    )
    const csv = [header, ...rows].join('\n')

    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `cooccurrence_matrix_${workspace}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  // Export search results to CSV
  const exportSearchToCSV = () => {
    if (!searchResults) return

    const csv = [
      ['Target', 'Collocate', 'Count'].join(','),
      ...searchResults.map((entry) =>
        [searchedGloss, entry.label, entry.count].join(',')
      ),
    ].join('\n')

    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `cooccurrence_${workspace}_${searchedGloss}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  // Export cross-tier matrix to CSV
  const exportCrossTierToCSV = () => {
    if (!crossTierData) return

    const header = ['', ...crossTierData.col_labels].join(',')
    const rows = crossTierData.matrix.map((row, i) =>
      [crossTierData.row_labels[i], ...row].join(',')
    )
    const csv = [header, ...rows].join('\n')

    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `cross_tier_cooccurrence_${workspace}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="p-6 max-w-7xl mx-auto">
      {/* Header */}
      <div className="mb-8">
        <Link
          to="/analysis"
          className="inline-flex items-center gap-2 text-muted-foreground hover:text-foreground mb-4"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to Analysis Hub
        </Link>
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-3xl font-bold flex items-center gap-3">
              <Grid3X3 className="w-8 h-8 text-orange-500" />
              Collocation Analysis
              <AnalysisHelp tool="cooccurrence" />
            </h1>
            <p className="text-muted-foreground mt-2">
              Discover gloss co-occurrence patterns and collocations
              {workspace && (
                <span className="ml-2 text-sm">
                  — workspace <span className="font-medium text-foreground">{workspace}</span>
                </span>
              )}
            </p>
          </div>
          {workspace && (
            <Button
              onClick={
                activeTab === 'cross-tier'
                  ? exportCrossTierToCSV
                  : activeTab === 'search' && searchResults
                    ? exportSearchToCSV
                    : exportMatrixToCSV
              }
              variant="outline"
              disabled={
                activeTab === 'cross-tier'
                  ? !crossTierData
                  : activeTab === 'search'
                    ? !searchResults
                    : !matrixData
              }
            >
              <Download className="w-4 h-4 mr-2" />
              Export CSV
            </Button>
          )}
        </div>
      </div>

      {workspace && (
        <div className="flex items-center gap-3 mb-6">
          <MetadataFilter filters={filters} onChange={setFilters} />
          <SourceFilter value={source} onChange={setSource} />
        </div>
      )}

      {/* Controls */}
      {workspace && (
        <Card className="mb-6">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm">Analysis Settings</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="flex flex-col gap-6">
              {/* Gloss Search */}
              <div>
                <label className="text-sm font-medium mb-2 block">
                  Search Collocates for a Gloss
                </label>
                <div className="flex gap-2">
                  <div className="relative flex-1 max-w-md">
                    <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
                    <input
                      type="text"
                      placeholder="Enter a gloss (e.g., HELLO, THANK-YOU)..."
                      value={targetGloss}
                      onChange={(e) => setTargetGloss(e.target.value)}
                      onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
                      className="w-full pl-10 pr-4 py-2 border rounded-sm text-sm"
                    />
                  </div>
                  <Button onClick={handleSearch} disabled={!targetGloss.trim()}>
                    Search
                  </Button>
                </div>
                <p className="text-xs text-muted-foreground mt-1">
                  Find signs that frequently appear near a target gloss
                </p>
              </div>

              <div className="flex flex-col md:flex-row gap-6">
                {/* Top N glosses */}
                <div className="flex-1">
                  <label className="text-sm font-medium mb-2 block">
                    Matrix Size: Top {topN} glosses
                  </label>
                  <input
                    type="range"
                    min="10"
                    max="100"
                    value={topN}
                    onChange={(e) => setTopN(parseInt(e.target.value))}
                    className="w-full h-2 bg-muted rounded-sm appearance-none cursor-pointer"
                  />
                  <div className="flex justify-between text-xs text-muted-foreground mt-1">
                    <span>10</span>
                    <span>50</span>
                    <span>100</span>
                  </div>
                </div>

                {/* Window Size */}
                <div className="flex-1">
                  <label className="text-sm font-medium mb-2 block">
                    Context Window: {windowSize} signs
                  </label>
                  <input
                    type="range"
                    min="1"
                    max="5"
                    value={windowSize}
                    onChange={(e) => setWindowSize(parseInt(e.target.value))}
                    className="w-full h-2 bg-muted rounded-sm appearance-none cursor-pointer"
                  />
                  <div className="flex justify-between text-xs text-muted-foreground mt-1">
                    <span>1</span>
                    <span>3</span>
                    <span>5</span>
                  </div>
                </div>
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Results */}
      {workspace ? (
        <Tabs value={activeTab} onValueChange={setActiveTab}>
          <TabsList>
            <TabsTrigger value="matrix">Co-occurrence Matrix</TabsTrigger>
            <TabsTrigger value="network">Network Graph</TabsTrigger>
            <TabsTrigger value="search" disabled={!searchedGloss}>
              Search Results {searchedGloss && `(${searchedGloss})`}
            </TabsTrigger>
            <TabsTrigger value="cross-tier">
              <Layers className="w-3.5 h-3.5 mr-1.5" />
              Cross-Tier
            </TabsTrigger>
          </TabsList>

          <TabsContent value="matrix" className="mt-4">
            {isLoadingMatrix ? (
              <div className="flex items-center justify-center py-12">
                <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
              </div>
            ) : isMatrixError ? (
              <Card>
                <CardContent className="py-8 text-center text-red-500">
                  Error: {(matrixError as Error).message}
                </CardContent>
              </Card>
            ) : matrixData ? (
              <div className="space-y-6">
                {/* Stats */}
                <div className="grid grid-cols-2 md:grid-cols-3 gap-4">
                  <Card>
                    <CardContent className="pt-4">
                      <p className="text-2xl font-bold">{matrixData.glosses.length}</p>
                      <p className="text-xs text-muted-foreground">Glosses in Matrix</p>
                    </CardContent>
                  </Card>
                  <Card>
                    <CardContent className="pt-4">
                      <p className="text-2xl font-bold">
                        {Object.values(matrixData.frequencies).reduce((a, b) => a + b, 0).toLocaleString()}
                      </p>
                      <p className="text-xs text-muted-foreground">Total Tokens</p>
                    </CardContent>
                  </Card>
                  <Card>
                    <CardContent className="pt-4">
                      <p className="text-2xl font-bold">{maxMatrixValue.toLocaleString()}</p>
                      <p className="text-xs text-muted-foreground">Max Co-occurrence</p>
                    </CardContent>
                  </Card>
                </div>

                {/* Matrix */}
                <Card>
                  <CardHeader>
                    <CardTitle>Co-occurrence Matrix</CardTitle>
                    <CardDescription>
                      Shows how often glosses appear together within a {windowSize}-sign window.
                      Darker colors indicate more frequent co-occurrence.
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="overflow-auto">
                      <div className="inline-block min-w-full">
                        {/* Column headers */}
                        <div className="flex">
                          <div className="w-32 flex-shrink-0" />
                          {matrixData.glosses.map((gloss) => (
                            <div
                              key={gloss}
                              className="w-9 h-32 flex items-end justify-center pb-1"
                            >
                              <span
                                className="text-xs font-mono transform -rotate-60 origin-bottom-left whitespace-nowrap truncate max-w-[120px]"
                                title={gloss}
                              >
                                {gloss.toUpperCase()}
                              </span>
                            </div>
                          ))}
                        </div>

                        {/* Rows */}
                        {matrixData.matrix.map((row, i) => (
                          <div key={i} className="flex">
                            <div className="w-32 flex-shrink-0 flex items-center justify-end pr-2">
                              <ClickableGloss
                                gloss={matrixData.glosses[i]}
                                category="gloss"
                                className="text-xs font-mono truncate hover:underline cursor-pointer"
                              />
                            </div>
                            {row.map((value, j) => (
                              <div
                                key={j}
                                className={`w-9 h-9 flex items-center justify-center text-[10px] ${getCellColor(
                                  value,
                                  maxMatrixValue
                                )} border border-background/50 cursor-pointer hover:ring-2 hover:ring-primary`}
                                title={`${matrixData.glosses[i]} + ${matrixData.glosses[j]}: ${value}`}
                                onClick={() => {
                                  setTargetGloss(matrixData.glosses[i])
                                  setSearchedGloss(matrixData.glosses[i])
                                  setActiveTab('search')
                                }}
                              >
                                {value > 0 && value}
                              </div>
                            ))}
                          </div>
                        ))}
                      </div>

                      {/* Legend */}
                      <div className="flex items-center gap-4 mt-4 text-sm">
                        <span className="text-muted-foreground">Frequency:</span>
                        <div className="flex items-center gap-1">
                          <div className="w-6 h-4 bg-muted rounded border" />
                          <span className="text-xs">0</span>
                        </div>
                        <div className="flex items-center gap-1">
                          <div className="w-6 h-4 bg-orange-100 dark:bg-orange-900/30 rounded" />
                          <span className="text-xs">Low</span>
                        </div>
                        <div className="flex items-center gap-1">
                          <div className="w-6 h-4 bg-orange-500 dark:bg-orange-600 rounded" />
                          <span className="text-xs">Med</span>
                        </div>
                        <div className="flex items-center gap-1">
                          <div className="w-6 h-4 bg-orange-700 dark:bg-orange-500 rounded" />
                          <span className="text-xs">High</span>
                        </div>
                      </div>
                      <p className="text-xs text-muted-foreground mt-2">
                        Click on a cell to search for all collocates of that gloss
                      </p>
                    </div>
                  </CardContent>
                </Card>
              </div>
            ) : null}
          </TabsContent>

          <TabsContent value="network" className="mt-4">
            {isLoadingMatrix ? (
              <div className="flex items-center justify-center py-12">
                <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
              </div>
            ) : isMatrixError ? (
              <Card>
                <CardContent className="py-8 text-center text-red-500">
                  Error: {(matrixError as Error).message}
                </CardContent>
              </Card>
            ) : matrixData ? (
              <Card>
                <CardHeader>
                  <CardTitle>Co-occurrence Network</CardTitle>
                  <CardDescription>
                    Force-directed graph showing co-occurrence relationships.
                    Larger nodes = higher frequency. Thicker edges = stronger co-occurrence.
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  <NetworkGraph
                    matrixData={matrixData}
                    onSelectGloss={(gloss) => {
                      setTargetGloss(gloss)
                      setSearchedGloss(gloss)
                      setActiveTab('search')
                    }}
                  />
                </CardContent>
              </Card>
            ) : null}
          </TabsContent>

          <TabsContent value="search" className="mt-4">
            {isLoadingSearch ? (
              <div className="flex items-center justify-center py-12">
                <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
              </div>
            ) : isSearchError ? (
              <Card>
                <CardContent className="py-8 text-center text-red-500">
                  Error: {(searchError as Error).message}
                </CardContent>
              </Card>
            ) : searchResults ? (
              <div className="space-y-6">
                {/* Stats */}
                <div className="grid grid-cols-2 gap-4">
                  <Card>
                    <CardContent className="pt-4">
                      <p className="text-2xl font-bold">{searchResults.length}</p>
                      <p className="text-xs text-muted-foreground">Unique Collocates</p>
                    </CardContent>
                  </Card>
                  <Card>
                    <CardContent className="pt-4">
                      <p className="text-2xl font-bold">
                        {searchResults.reduce((sum, r) => sum + r.count, 0).toLocaleString()}
                      </p>
                      <p className="text-xs text-muted-foreground">Total Co-occurrences</p>
                    </CardContent>
                  </Card>
                </div>

                {/* Results Table */}
                <Card>
                  <CardHeader>
                    <div className="flex items-center justify-between">
                      <div>
                        <CardTitle>Collocates of "{searchedGloss}"</CardTitle>
                        <CardDescription>
                          Signs appearing within {windowSize} positions of the target
                        </CardDescription>
                      </div>
                      <div className="relative">
                        <Filter className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
                        <input
                          type="text"
                          placeholder="Filter collocates..."
                          value={filterGloss}
                          onChange={(e) => setFilterGloss(e.target.value)}
                          className="pl-10 pr-4 py-2 border rounded-sm text-sm w-64"
                        />
                      </div>
                    </div>
                  </CardHeader>
                  <CardContent>
                    <div className="border rounded-sm overflow-hidden">
                      {/* Header */}
                      <div className="grid grid-cols-12 gap-4 p-3 bg-muted font-medium text-sm">
                        <div className="col-span-1">#</div>
                        <div className="col-span-7">Collocate</div>
                        <div className="col-span-4 text-right">Count</div>
                      </div>

                      {/* Rows */}
                      <div className="max-h-[500px] overflow-auto">
                        {filteredSearchData.length > 0 ? (
                          filteredSearchData.map((entry, index) => (
                            <div
                              key={index}
                              className="grid grid-cols-12 gap-4 p-3 border-t text-sm hover:bg-muted/50"
                            >
                              <div className="col-span-1 text-muted-foreground">
                                {index + 1}
                              </div>
                              <div className="col-span-7">
                                <TierBadge category="gloss">
                                  <ClickableGloss
                                    gloss={entry.label}
                                    category="gloss"
                                    className="hover:underline cursor-pointer"
                                  />
                                </TierBadge>
                              </div>
                              <div className="col-span-4 text-right font-mono">
                                {entry.count.toLocaleString()}
                              </div>
                            </div>
                          ))
                        ) : (
                          <div className="p-8 text-center text-muted-foreground">
                            {filterGloss ? 'No collocates match the filter' : 'No collocates found'}
                          </div>
                        )}
                      </div>
                    </div>
                  </CardContent>
                </Card>
              </div>
            ) : (
              <Card className="h-64 flex items-center justify-center">
                <div className="text-center text-muted-foreground">
                  <Search className="w-12 h-12 mx-auto mb-4 opacity-50" />
                  <p>Enter a gloss above to search for its collocates</p>
                </div>
              </Card>
            )}
          </TabsContent>

          <TabsContent value="cross-tier" className="mt-4">
            {/* Tier selection */}
            <Card className="mb-6">
              <CardHeader className="pb-3">
                <CardTitle className="text-sm">Tier Selection</CardTitle>
                <CardDescription>
                  Select tier types for each axis. The matrix shows how often labels on the row tiers
                  temporally overlap with labels on the column tiers.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <TierPicker
                    selected={rowTierIds}
                    onChange={setRowTierIds}
                    label="Row Axis (Y)"
                    suggestedCategories={['gloss', 'right_hand', 'left_hand']}
                  />
                  <TierPicker
                    selected={colTierIds}
                    onChange={setColTierIds}
                    label="Column Axis (X)"
                    suggestedCategories={['nonmanual', 'discourse', 'clause']}
                  />
                </div>
                <div className="flex flex-col md:flex-row gap-6 mt-4">
                  <div className="flex-1">
                    <label className="text-sm font-medium mb-2 block">
                      Top {topNRows} row labels
                    </label>
                    <input
                      type="range"
                      min="5"
                      max="100"
                      value={topNRows}
                      onChange={(e) => setTopNRows(parseInt(e.target.value))}
                      className="w-full h-2 bg-muted rounded-sm appearance-none cursor-pointer"
                    />
                  </div>
                  <div className="flex-1">
                    <label className="text-sm font-medium mb-2 block">
                      Top {topNCols} column labels
                    </label>
                    <input
                      type="range"
                      min="5"
                      max="100"
                      value={topNCols}
                      onChange={(e) => setTopNCols(parseInt(e.target.value))}
                      className="w-full h-2 bg-muted rounded-sm appearance-none cursor-pointer"
                    />
                  </div>
                </div>
              </CardContent>
            </Card>

            {isLoadingCrossTier ? (
              <div className="flex items-center justify-center py-12">
                <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
              </div>
            ) : isCrossTierError ? (
              <Card>
                <CardContent className="py-8 text-center text-red-500">
                  Error: {(crossTierError as Error).message}
                </CardContent>
              </Card>
            ) : crossTierData && crossTierData.row_labels.length > 0 ? (
              <div className="space-y-6">
                {/* Stats */}
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  <Card>
                    <CardContent className="pt-4">
                      <p className="text-2xl font-bold">{crossTierData.row_labels.length}</p>
                      <p className="text-xs text-muted-foreground">Row Labels</p>
                    </CardContent>
                  </Card>
                  <Card>
                    <CardContent className="pt-4">
                      <p className="text-2xl font-bold">{crossTierData.col_labels.length}</p>
                      <p className="text-xs text-muted-foreground">Column Labels</p>
                    </CardContent>
                  </Card>
                  <Card>
                    <CardContent className="pt-4">
                      <p className="text-2xl font-bold">{crossTierData.total_overlaps.toLocaleString()}</p>
                      <p className="text-xs text-muted-foreground">Total Overlaps</p>
                    </CardContent>
                  </Card>
                  <Card>
                    <CardContent className="pt-4">
                      <p className="text-2xl font-bold">
                        {Math.max(...crossTierData.matrix.flat(), 0).toLocaleString()}
                      </p>
                      <p className="text-xs text-muted-foreground">Max Co-occurrence</p>
                    </CardContent>
                  </Card>
                </div>

                {/* Asymmetric Matrix */}
                <Card>
                  <CardHeader>
                    <CardTitle>Cross-Tier Co-occurrence Matrix</CardTitle>
                    <CardDescription>
                      Rows = top labels from selected row tiers. Columns = top labels from selected column tiers.
                      Cell values = number of temporal overlaps.
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="overflow-auto">
                      <div className="inline-block min-w-full">
                        {/* Column headers */}
                        <div className="flex">
                          <div className="w-32 flex-shrink-0" />
                          {crossTierData.col_labels.map((label) => (
                            <div
                              key={label}
                              className="w-9 h-32 flex items-end justify-center pb-1"
                            >
                              <span
                                className={`text-xs font-mono transform -rotate-60 origin-bottom-left whitespace-nowrap truncate max-w-[120px] ${colAxisCategory ? getTierColors(colAxisCategory).text : ''}`}
                                title={`${label} (${crossTierData.col_frequencies[label] ?? 0})`}
                              >
                                {formatLabel(label, colAxisCategory)}
                              </span>
                            </div>
                          ))}
                        </div>

                        {/* Rows */}
                        {crossTierData.matrix.map((row, i) => {
                          const crossMaxVal = Math.max(...crossTierData.matrix.flat(), 1)
                          return (
                            <div key={i} className="flex">
                              <div className="w-32 flex-shrink-0 flex items-center justify-end pr-2">
                                <TierBadge
                                  category={rowAxisCategory}
                                  className="text-[10px] truncate max-w-[120px]"
                                >
                                  {formatLabel(crossTierData.row_labels[i], rowAxisCategory)}
                                </TierBadge>
                              </div>
                              {row.map((value, j) => (
                                <div
                                  key={j}
                                  className={`w-9 h-9 flex items-center justify-center text-[10px] ${getCellColor(
                                    value,
                                    crossMaxVal
                                  )} border border-background/50`}
                                  title={`${crossTierData.row_labels[i]} + ${crossTierData.col_labels[j]}: ${value}`}
                                >
                                  {value > 0 && value}
                                </div>
                              ))}
                            </div>
                          )
                        })}
                      </div>

                      {/* Legend */}
                      <div className="flex items-center gap-4 mt-4 text-sm">
                        <span className="text-muted-foreground">Frequency:</span>
                        <div className="flex items-center gap-1">
                          <div className="w-6 h-4 bg-muted rounded border" />
                          <span className="text-xs">0</span>
                        </div>
                        <div className="flex items-center gap-1">
                          <div className="w-6 h-4 bg-orange-100 dark:bg-orange-900/30 rounded" />
                          <span className="text-xs">Low</span>
                        </div>
                        <div className="flex items-center gap-1">
                          <div className="w-6 h-4 bg-orange-500 dark:bg-orange-600 rounded" />
                          <span className="text-xs">Med</span>
                        </div>
                        <div className="flex items-center gap-1">
                          <div className="w-6 h-4 bg-orange-700 dark:bg-orange-500 rounded" />
                          <span className="text-xs">High</span>
                        </div>
                      </div>
                    </div>
                  </CardContent>
                </Card>
              </div>
            ) : rowTierIds.length === 0 || colTierIds.length === 0 ? (
              <Card className="h-64 flex items-center justify-center">
                <div className="text-center text-muted-foreground">
                  <Layers className="w-12 h-12 mx-auto mb-4 opacity-50" />
                  <p>Select tiers for both axes above to generate the cross-tier matrix</p>
                </div>
              </Card>
            ) : null}
          </TabsContent>
        </Tabs>
      ) : (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>No active workspace. Select a workspace to analyze collocations.</p>
          </div>
        </Card>
      )}
    </div>
  )
}

export default CooccurrenceAnalysis
