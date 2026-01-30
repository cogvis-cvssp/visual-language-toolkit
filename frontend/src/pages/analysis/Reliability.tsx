import { useState, useMemo, useCallback } from 'react'
import { Link } from 'react-router-dom'
import {
  Users,
  Upload,
  Loader2,
  ArrowLeft,
  CheckCircle2,
  AlertTriangle,
  FileJson,
  X,
  BarChart3,
  Table2,
  Grid3X3,
  Download,
  Info,
} from 'lucide-react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/Tabs'
import { Tooltip as UITooltip } from '@/components/ui/Tooltip'

// ============================================================================
// Types
// ============================================================================

interface AnnotationFile {
  id: string
  name: string
  annotator: string
  file: File
  segments: AnnotationSegment[]
  loaded: boolean
}

interface AnnotationSegment {
  start: number
  end: number
  label: string
  tier?: string
}

interface KappaResult {
  kappa: number
  interpretation: string
  color: string
  annotator1: string
  annotator2: string
}

interface TierReliability {
  tier: string
  kappa: number
  interpretation: string
  totalSegments: number
  agreementCount: number
  disagreementCount: number
}

interface BoundaryAgreement {
  timestamp: number
  annotator1Label: string | null
  annotator2Label: string | null
  agreed: boolean
  offset?: number
}

interface ConfusionCell {
  label1: string
  label2: string
  count: number
}

// ============================================================================
// Utility Functions
// ============================================================================

function interpretKappa(kappa: number): { interpretation: string; color: string } {
  if (kappa < 0) return { interpretation: 'Poor', color: 'text-red-500' }
  if (kappa < 0.2) return { interpretation: 'Slight', color: 'text-red-400' }
  if (kappa < 0.4) return { interpretation: 'Fair', color: 'text-orange-500' }
  if (kappa < 0.6) return { interpretation: 'Moderate', color: 'text-yellow-500' }
  if (kappa < 0.8) return { interpretation: 'Substantial', color: 'text-green-500' }
  return { interpretation: 'Almost Perfect', color: 'text-green-600' }
}

function calculateKappa(
  segments1: AnnotationSegment[],
  segments2: AnnotationSegment[],
  toleranceSec: number = 0.1
): number {
  // Simple time-aligned kappa calculation
  const allTimestamps = new Set<number>()

  segments1.forEach(s => {
    allTimestamps.add(Math.round(s.start * 10) / 10)
    allTimestamps.add(Math.round(s.end * 10) / 10)
  })
  segments2.forEach(s => {
    allTimestamps.add(Math.round(s.start * 10) / 10)
    allTimestamps.add(Math.round(s.end * 10) / 10)
  })

  const sortedTimes = Array.from(allTimestamps).sort((a, b) => a - b)

  if (sortedTimes.length < 2) return 0

  // Sample at regular intervals
  const minTime = sortedTimes[0]
  const maxTime = sortedTimes[sortedTimes.length - 1]
  const sampleInterval = 0.1 // 100ms intervals

  const samples: Array<{ label1: string; label2: string }> = []

  for (let t = minTime; t <= maxTime; t += sampleInterval) {
    const label1 = segments1.find(s => t >= s.start - toleranceSec && t <= s.end + toleranceSec)?.label || '_NONE_'
    const label2 = segments2.find(s => t >= s.start - toleranceSec && t <= s.end + toleranceSec)?.label || '_NONE_'
    samples.push({ label1, label2 })
  }

  if (samples.length === 0) return 0

  // Calculate observed agreement
  const agreements = samples.filter(s => s.label1 === s.label2).length
  const Po = agreements / samples.length

  // Calculate expected agreement
  const labels = new Set<string>()
  samples.forEach(s => {
    labels.add(s.label1)
    labels.add(s.label2)
  })

  let Pe = 0
  labels.forEach(label => {
    const p1 = samples.filter(s => s.label1 === label).length / samples.length
    const p2 = samples.filter(s => s.label2 === label).length / samples.length
    Pe += p1 * p2
  })

  if (Pe === 1) return 1

  return (Po - Pe) / (1 - Pe)
}

function getBoundaryAgreements(
  segments1: AnnotationSegment[],
  segments2: AnnotationSegment[],
  toleranceSec: number = 0.2
): BoundaryAgreement[] {
  const agreements: BoundaryAgreement[] = []

  // Get all boundary timestamps
  const boundaries1 = new Map<number, string>()
  const boundaries2 = new Map<number, string>()

  segments1.forEach(s => {
    boundaries1.set(s.start, s.label)
    boundaries1.set(s.end, `/${s.label}`)
  })

  segments2.forEach(s => {
    boundaries2.set(s.start, s.label)
    boundaries2.set(s.end, `/${s.label}`)
  })

  const allTimes = new Set([...boundaries1.keys(), ...boundaries2.keys()])

  allTimes.forEach(t => {
    const label1 = boundaries1.get(t) || null
    let label2 = boundaries2.get(t) || null
    let agreed = label1 !== null && label2 !== null
    let offset: number | undefined

    // Check for near matches if not exact
    if (!agreed && label1) {
      for (const [t2, l2] of boundaries2) {
        if (Math.abs(t - t2) <= toleranceSec) {
          label2 = l2
          offset = Math.abs(t - t2)
          agreed = true
          break
        }
      }
    }

    agreements.push({
      timestamp: t,
      annotator1Label: label1,
      annotator2Label: label2,
      agreed,
      offset,
    })
  })

  return agreements.sort((a, b) => a.timestamp - b.timestamp)
}

function buildConfusionMatrix(
  segments1: AnnotationSegment[],
  segments2: AnnotationSegment[],
  toleranceSec: number = 0.1
): { matrix: ConfusionCell[]; labels: string[] } {
  const labelCounts = new Map<string, Map<string, number>>()
  const allLabels = new Set<string>()

  // Sample at regular intervals and build confusion counts
  const minTime = Math.min(
    ...segments1.map(s => s.start),
    ...segments2.map(s => s.start)
  )
  const maxTime = Math.max(
    ...segments1.map(s => s.end),
    ...segments2.map(s => s.end)
  )

  const sampleInterval = 0.1

  for (let t = minTime; t <= maxTime; t += sampleInterval) {
    const label1 = segments1.find(s => t >= s.start - toleranceSec && t <= s.end + toleranceSec)?.label || '_NONE_'
    const label2 = segments2.find(s => t >= s.start - toleranceSec && t <= s.end + toleranceSec)?.label || '_NONE_'

    allLabels.add(label1)
    allLabels.add(label2)

    if (!labelCounts.has(label1)) {
      labelCounts.set(label1, new Map())
    }
    const row = labelCounts.get(label1)!
    row.set(label2, (row.get(label2) || 0) + 1)
  }

  const labels = Array.from(allLabels).sort()
  const matrix: ConfusionCell[] = []

  labels.forEach(l1 => {
    labels.forEach(l2 => {
      const count = labelCounts.get(l1)?.get(l2) || 0
      if (count > 0) {
        matrix.push({ label1: l1, label2: l2, count })
      }
    })
  })

  return { matrix, labels }
}

// ============================================================================
// Main Component
// ============================================================================

export function ReliabilityAnalysis() {
  const [files, setFiles] = useState<AnnotationFile[]>([])
  const [toleranceSec, setToleranceSec] = useState(0.2)

  // File upload handler
  const handleFileUpload = useCallback(async (e: React.ChangeEvent<HTMLInputElement>) => {
    const uploadedFiles = e.target.files
    if (!uploadedFiles) return

    const newFiles: AnnotationFile[] = []

    for (let i = 0; i < uploadedFiles.length; i++) {
      const file = uploadedFiles[i]
      const id = `file-${Date.now()}-${i}`
      const annotator = `Annotator ${files.length + i + 1}`

      newFiles.push({
        id,
        name: file.name,
        annotator,
        file,
        segments: [],
        loaded: false,
      })
    }

    setFiles(prev => [...prev, ...newFiles])

    // Parse files
    for (const fileInfo of newFiles) {
      try {
        const text = await fileInfo.file.text()
        let segments: AnnotationSegment[] = []

        if (fileInfo.name.endsWith('.json')) {
          const data = JSON.parse(text)
          if (Array.isArray(data.segments)) {
            segments = data.segments.map((s: Record<string, unknown>) => ({
              start: Number(s.start) || Number(s.start_time) || 0,
              end: Number(s.end) || Number(s.end_time) || 0,
              label: String(s.label) || String(s.gloss) || '',
              tier: s.tier ? String(s.tier) : undefined,
            }))
          } else if (Array.isArray(data)) {
            segments = data.map((s: Record<string, unknown>) => ({
              start: Number(s.start) || Number(s.start_time) || 0,
              end: Number(s.end) || Number(s.end_time) || 0,
              label: String(s.label) || String(s.gloss) || '',
              tier: s.tier ? String(s.tier) : undefined,
            }))
          }
        }

        setFiles(prev => prev.map(f =>
          f.id === fileInfo.id
            ? { ...f, segments, loaded: true }
            : f
        ))
      } catch (err) {
        console.error('Failed to parse file:', fileInfo.name, err)
      }
    }

    // Reset input
    e.target.value = ''
  }, [files.length])

  const removeFile = useCallback((id: string) => {
    setFiles(prev => prev.filter(f => f.id !== id))
  }, [])

  const updateAnnotatorName = useCallback((id: string, name: string) => {
    setFiles(prev => prev.map(f => f.id === id ? { ...f, annotator: name } : f))
  }, [])

  // Calculate results
  const results = useMemo(() => {
    if (files.length < 2) return null

    const loadedFiles = files.filter(f => f.loaded && f.segments.length > 0)
    if (loadedFiles.length < 2) return null

    // Pairwise kappa calculations
    const kappaResults: KappaResult[] = []
    for (let i = 0; i < loadedFiles.length; i++) {
      for (let j = i + 1; j < loadedFiles.length; j++) {
        const kappa = calculateKappa(
          loadedFiles[i].segments,
          loadedFiles[j].segments,
          toleranceSec
        )
        const { interpretation, color } = interpretKappa(kappa)
        kappaResults.push({
          kappa,
          interpretation,
          color,
          annotator1: loadedFiles[i].annotator,
          annotator2: loadedFiles[j].annotator,
        })
      }
    }

    // Average kappa
    const avgKappa = kappaResults.reduce((sum, r) => sum + r.kappa, 0) / kappaResults.length
    const avgInterpretation = interpretKappa(avgKappa)

    // Per-tier analysis (if applicable)
    const allTiers = new Set<string>()
    loadedFiles.forEach(f => f.segments.forEach(s => {
      if (s.tier) allTiers.add(s.tier)
    }))

    const tierResults: TierReliability[] = []
    if (allTiers.size > 0) {
      allTiers.forEach(tier => {
        const tierSegments1 = loadedFiles[0].segments.filter(s => s.tier === tier)
        const tierSegments2 = loadedFiles[1].segments.filter(s => s.tier === tier)

        if (tierSegments1.length > 0 && tierSegments2.length > 0) {
          const kappa = calculateKappa(tierSegments1, tierSegments2, toleranceSec)
          const { interpretation } = interpretKappa(kappa)

          tierResults.push({
            tier,
            kappa,
            interpretation,
            totalSegments: tierSegments1.length + tierSegments2.length,
            agreementCount: Math.round((kappa + 1) / 2 * (tierSegments1.length + tierSegments2.length) / 2),
            disagreementCount: Math.round((1 - (kappa + 1) / 2) * (tierSegments1.length + tierSegments2.length) / 2),
          })
        }
      })
    }

    // Boundary agreement (first two annotators)
    const boundaryAgreements = getBoundaryAgreements(
      loadedFiles[0].segments,
      loadedFiles[1].segments,
      toleranceSec
    )

    // Confusion matrix (first two annotators)
    const confusion = buildConfusionMatrix(
      loadedFiles[0].segments,
      loadedFiles[1].segments,
      toleranceSec
    )

    return {
      kappaResults,
      avgKappa,
      avgInterpretation,
      tierResults,
      boundaryAgreements,
      confusion,
      annotators: loadedFiles.map(f => f.annotator),
    }
  }, [files, toleranceSec])

  // Export results
  const exportResults = useCallback(() => {
    if (!results) return

    const exportData = {
      timestamp: new Date().toISOString(),
      tolerance_sec: toleranceSec,
      annotators: results.annotators,
      overall_kappa: results.avgKappa,
      interpretation: results.avgInterpretation.interpretation,
      pairwise_results: results.kappaResults,
      tier_results: results.tierResults,
      boundary_agreements: results.boundaryAgreements.filter(b => b.agreed).length,
      boundary_disagreements: results.boundaryAgreements.filter(b => !b.agreed).length,
    }

    const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `reliability_analysis_${new Date().toISOString().split('T')[0]}.json`
    a.click()
    URL.revokeObjectURL(url)
  }, [results, toleranceSec])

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
              <Users className="w-8 h-8 text-purple-500" />
              Inter-Rater Reliability
            </h1>
            <p className="text-muted-foreground mt-2">
              Compare annotations from multiple annotators and calculate agreement metrics
            </p>
          </div>
          {results && (
            <Button onClick={exportResults} variant="outline">
              <Download className="w-4 h-4 mr-2" />
              Export Results
            </Button>
          )}
        </div>
      </div>

      {/* File Upload */}
      <Card className="mb-6">
        <CardHeader className="pb-3">
          <CardTitle className="text-sm flex items-center gap-2">
            <Upload className="w-4 h-4" />
            Annotation Files
          </CardTitle>
          <CardDescription>
            Upload annotation files from different annotators (JSON format with segments array)
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="space-y-4">
            {/* Upload area */}
            <div className="border-2 border-dashed border-muted rounded-lg p-6 text-center">
              <input
                type="file"
                accept=".json"
                multiple
                onChange={handleFileUpload}
                className="hidden"
                id="file-upload"
              />
              <label
                htmlFor="file-upload"
                className="cursor-pointer flex flex-col items-center gap-2"
              >
                <FileJson className="w-10 h-10 text-muted-foreground" />
                <span className="text-sm text-muted-foreground">
                  Click to upload annotation files or drag and drop
                </span>
                <span className="text-xs text-muted-foreground">
                  Supports JSON files with segments array
                </span>
              </label>
            </div>

            {/* Uploaded files list */}
            {files.length > 0 && (
              <div className="space-y-2">
                {files.map(file => (
                  <div
                    key={file.id}
                    className="flex items-center gap-4 p-3 bg-muted/50 rounded-lg"
                  >
                    <div className="flex-1">
                      <div className="flex items-center gap-2">
                        {file.loaded ? (
                          <CheckCircle2 className="w-4 h-4 text-green-500" />
                        ) : (
                          <Loader2 className="w-4 h-4 animate-spin" />
                        )}
                        <span className="font-mono text-sm">{file.name}</span>
                      </div>
                      {file.loaded && (
                        <span className="text-xs text-muted-foreground">
                          {file.segments.length} segments
                        </span>
                      )}
                    </div>
                    <input
                      type="text"
                      value={file.annotator}
                      onChange={(e) => updateAnnotatorName(file.id, e.target.value)}
                      className="px-2 py-1 text-sm border rounded bg-background w-40"
                      placeholder="Annotator name"
                    />
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => removeFile(file.id)}
                    >
                      <X className="w-4 h-4" />
                    </Button>
                  </div>
                ))}
              </div>
            )}

            {/* Tolerance setting */}
            <div className="flex items-center gap-4">
              <label className="text-sm font-medium">
                Boundary Tolerance: {(toleranceSec * 1000).toFixed(0)}ms
              </label>
              <input
                type="range"
                min="0.05"
                max="0.5"
                step="0.05"
                value={toleranceSec}
                onChange={(e) => setToleranceSec(parseFloat(e.target.value))}
                className="w-48"
              />
              <UITooltip content="Maximum time difference (in seconds) to consider boundaries as matching">
                <Info className="w-4 h-4 text-muted-foreground" />
              </UITooltip>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Results */}
      {files.length < 2 ? (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Users className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>Upload at least two annotation files to calculate reliability</p>
          </div>
        </Card>
      ) : !results ? (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Loader2 className="w-12 h-12 mx-auto mb-4 animate-spin" />
            <p>Processing annotations...</p>
          </div>
        </Card>
      ) : (
        <div className="space-y-6">
          {/* Summary Stats */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <Card>
              <CardContent className="pt-4">
                <p className={`text-3xl font-bold ${results.avgInterpretation.color}`}>
                  {results.avgKappa.toFixed(3)}
                </p>
                <p className="text-xs text-muted-foreground">Cohen's Kappa</p>
                <p className={`text-sm font-medium ${results.avgInterpretation.color}`}>
                  {results.avgInterpretation.interpretation}
                </p>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <p className="text-3xl font-bold">{results.annotators.length}</p>
                <p className="text-xs text-muted-foreground">Annotators</p>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <p className="text-3xl font-bold text-green-500">
                  {results.boundaryAgreements.filter(b => b.agreed).length}
                </p>
                <p className="text-xs text-muted-foreground">Agreed Boundaries</p>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="pt-4">
                <p className="text-3xl font-bold text-red-500">
                  {results.boundaryAgreements.filter(b => !b.agreed).length}
                </p>
                <p className="text-xs text-muted-foreground">Disagreed Boundaries</p>
              </CardContent>
            </Card>
          </div>

          {/* Kappa Interpretation Guide */}
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm">Kappa Interpretation Guide</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="flex flex-wrap gap-3 text-sm">
                <span className="px-2 py-1 bg-red-500/10 text-red-500 rounded">
                  Poor (&lt; 0)
                </span>
                <span className="px-2 py-1 bg-red-400/10 text-red-400 rounded">
                  Slight (0.0-0.2)
                </span>
                <span className="px-2 py-1 bg-orange-500/10 text-orange-500 rounded">
                  Fair (0.2-0.4)
                </span>
                <span className="px-2 py-1 bg-yellow-500/10 text-yellow-500 rounded">
                  Moderate (0.4-0.6)
                </span>
                <span className="px-2 py-1 bg-green-500/10 text-green-500 rounded">
                  Substantial (0.6-0.8)
                </span>
                <span className="px-2 py-1 bg-green-600/10 text-green-600 rounded">
                  Almost Perfect (0.8-1.0)
                </span>
              </div>
            </CardContent>
          </Card>

          <Tabs defaultValue="pairwise">
            <TabsList>
              <TabsTrigger value="pairwise">
                <BarChart3 className="w-4 h-4 mr-2" />
                Pairwise Agreement
              </TabsTrigger>
              <TabsTrigger value="tiers">
                <Table2 className="w-4 h-4 mr-2" />
                Per-Tier Breakdown
              </TabsTrigger>
              <TabsTrigger value="boundaries">
                Boundary Agreement
              </TabsTrigger>
              <TabsTrigger value="confusion">
                <Grid3X3 className="w-4 h-4 mr-2" />
                Confusion Matrix
              </TabsTrigger>
            </TabsList>

            <TabsContent value="pairwise" className="mt-4">
              <Card>
                <CardHeader>
                  <CardTitle>Pairwise Kappa Values</CardTitle>
                  <CardDescription>
                    Agreement between each pair of annotators
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="space-y-4">
                    {results.kappaResults.map((result, i) => (
                      <div
                        key={i}
                        className="flex items-center gap-4 p-4 bg-muted/50 rounded-lg"
                      >
                        <div className="flex-1">
                          <p className="font-medium">
                            {result.annotator1} vs {result.annotator2}
                          </p>
                        </div>
                        <div className="text-right">
                          <p className={`text-2xl font-bold ${result.color}`}>
                            {result.kappa.toFixed(3)}
                          </p>
                          <p className={`text-sm ${result.color}`}>
                            {result.interpretation}
                          </p>
                        </div>
                        {/* Visual bar */}
                        <div className="w-32 h-4 bg-muted rounded-full overflow-hidden">
                          <div
                            className={`h-full ${
                              result.kappa >= 0.8 ? 'bg-green-500' :
                              result.kappa >= 0.6 ? 'bg-green-400' :
                              result.kappa >= 0.4 ? 'bg-yellow-500' :
                              result.kappa >= 0.2 ? 'bg-orange-500' :
                              'bg-red-500'
                            }`}
                            style={{ width: `${Math.max(0, result.kappa) * 100}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </CardContent>
              </Card>
            </TabsContent>

            <TabsContent value="tiers" className="mt-4">
              <Card>
                <CardHeader>
                  <CardTitle>Per-Tier Reliability</CardTitle>
                  <CardDescription>
                    Agreement broken down by annotation tier
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  {results.tierResults.length > 0 ? (
                    <div className="overflow-x-auto">
                      <table className="w-full text-sm">
                        <thead>
                          <tr className="border-b">
                            <th className="text-left py-2 px-3">Tier</th>
                            <th className="text-right py-2 px-3">Kappa</th>
                            <th className="text-center py-2 px-3">Interpretation</th>
                            <th className="text-right py-2 px-3">Segments</th>
                            <th className="text-right py-2 px-3">Agreed</th>
                            <th className="text-right py-2 px-3">Disagreed</th>
                          </tr>
                        </thead>
                        <tbody>
                          {results.tierResults.map((tier, i) => {
                            const { color } = interpretKappa(tier.kappa)
                            return (
                              <tr key={i} className="border-b hover:bg-muted/50">
                                <td className="py-2 px-3 font-mono">{tier.tier}</td>
                                <td className={`py-2 px-3 text-right font-bold ${color}`}>
                                  {tier.kappa.toFixed(3)}
                                </td>
                                <td className={`py-2 px-3 text-center ${color}`}>
                                  {tier.interpretation}
                                </td>
                                <td className="py-2 px-3 text-right">
                                  {tier.totalSegments}
                                </td>
                                <td className="py-2 px-3 text-right text-green-500">
                                  {tier.agreementCount}
                                </td>
                                <td className="py-2 px-3 text-right text-red-500">
                                  {tier.disagreementCount}
                                </td>
                              </tr>
                            )
                          })}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <div className="text-center py-8 text-muted-foreground">
                      <AlertTriangle className="w-8 h-8 mx-auto mb-2" />
                      <p>No tier information available in the annotation files</p>
                    </div>
                  )}
                </CardContent>
              </Card>
            </TabsContent>

            <TabsContent value="boundaries" className="mt-4">
              <Card>
                <CardHeader>
                  <CardTitle>Boundary Agreement Visualization</CardTitle>
                  <CardDescription>
                    Shows where annotators agree/disagree on segment boundaries
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="space-y-4">
                    {/* Summary bar */}
                    <div className="flex items-center gap-2">
                      <span className="text-sm">Agreement Rate:</span>
                      <div className="flex-1 h-6 bg-muted rounded-full overflow-hidden flex">
                        <div
                          className="bg-green-500 h-full"
                          style={{
                            width: `${
                              (results.boundaryAgreements.filter(b => b.agreed).length /
                                results.boundaryAgreements.length) *
                              100
                            }%`,
                          }}
                        />
                        <div
                          className="bg-red-500 h-full"
                          style={{
                            width: `${
                              (results.boundaryAgreements.filter(b => !b.agreed).length /
                                results.boundaryAgreements.length) *
                              100
                            }%`,
                          }}
                        />
                      </div>
                      <span className="text-sm font-mono">
                        {(
                          (results.boundaryAgreements.filter(b => b.agreed).length /
                            results.boundaryAgreements.length) *
                          100
                        ).toFixed(1)}%
                      </span>
                    </div>

                    {/* Timeline visualization */}
                    <div className="border rounded-lg p-4 overflow-x-auto">
                      <div className="flex gap-1 min-w-max">
                        {results.boundaryAgreements.slice(0, 100).map((b, i) => (
                          <UITooltip
                            key={i}
                            content={
                              <div className="text-xs">
                                <p>Time: {b.timestamp.toFixed(2)}s</p>
                                <p>Ann 1: {b.annotator1Label || '-'}</p>
                                <p>Ann 2: {b.annotator2Label || '-'}</p>
                                {b.offset !== undefined && (
                                  <p>Offset: {(b.offset * 1000).toFixed(0)}ms</p>
                                )}
                              </div>
                            }
                          >
                            <div
                              className={`w-2 h-8 rounded-sm ${
                                b.agreed ? 'bg-green-500' : 'bg-red-500'
                              }`}
                            />
                          </UITooltip>
                        ))}
                        {results.boundaryAgreements.length > 100 && (
                          <span className="text-xs text-muted-foreground self-center ml-2">
                            +{results.boundaryAgreements.length - 100} more
                          </span>
                        )}
                      </div>
                    </div>

                    {/* Legend */}
                    <div className="flex gap-4 text-sm">
                      <div className="flex items-center gap-2">
                        <div className="w-4 h-4 bg-green-500 rounded" />
                        <span>Agreed</span>
                      </div>
                      <div className="flex items-center gap-2">
                        <div className="w-4 h-4 bg-red-500 rounded" />
                        <span>Disagreed</span>
                      </div>
                    </div>
                  </div>
                </CardContent>
              </Card>
            </TabsContent>

            <TabsContent value="confusion" className="mt-4">
              <Card>
                <CardHeader>
                  <CardTitle>Confusion Matrix Heatmap</CardTitle>
                  <CardDescription>
                    Shows label agreement patterns (rows: Annotator 1, columns: Annotator 2)
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  {results.confusion.labels.length > 0 ? (
                    <div className="overflow-x-auto">
                      <div className="inline-block min-w-max">
                        {/* Header row */}
                        <div className="flex">
                          <div className="w-24" />
                          {results.confusion.labels.slice(0, 20).map(label => (
                            <div
                              key={label}
                              className="w-12 h-20 flex items-end justify-center"
                              title={label}
                            >
                              <span className="text-xs font-mono transform -rotate-45 origin-bottom-left whitespace-nowrap max-w-16 truncate">
                                {label}
                              </span>
                            </div>
                          ))}
                        </div>

                        {/* Matrix rows */}
                        {results.confusion.labels.slice(0, 20).map(label1 => {
                          const maxCount = Math.max(...results.confusion.matrix.map(c => c.count))
                          return (
                            <div key={label1} className="flex">
                              <div className="w-24 text-xs font-mono flex items-center justify-end pr-2 truncate" title={label1}>
                                {label1}
                              </div>
                              {results.confusion.labels.slice(0, 20).map(label2 => {
                                const cell = results.confusion.matrix.find(
                                  c => c.label1 === label1 && c.label2 === label2
                                )
                                const count = cell?.count || 0
                                const intensity = count > 0 ? Math.min(count / (maxCount * 0.5), 1) : 0
                                const isDiagonal = label1 === label2

                                return (
                                  <UITooltip
                                    key={label2}
                                    content={`${label1} -> ${label2}: ${count}`}
                                  >
                                    <div
                                      className={`w-12 h-12 flex items-center justify-center text-xs font-mono border border-background/50 ${
                                        isDiagonal
                                          ? intensity > 0.5
                                            ? 'bg-green-500 text-white'
                                            : intensity > 0.25
                                            ? 'bg-green-400'
                                            : intensity > 0
                                            ? 'bg-green-200'
                                            : 'bg-muted/30'
                                          : intensity > 0.5
                                          ? 'bg-red-500 text-white'
                                          : intensity > 0.25
                                          ? 'bg-red-300'
                                          : intensity > 0
                                          ? 'bg-red-100'
                                          : 'bg-muted/30'
                                      }`}
                                    >
                                      {count > 0 ? count : ''}
                                    </div>
                                  </UITooltip>
                                )
                              })}
                            </div>
                          )
                        })}
                      </div>
                      {results.confusion.labels.length > 20 && (
                        <p className="text-xs text-muted-foreground mt-2">
                          Showing first 20 labels. {results.confusion.labels.length - 20} more labels hidden.
                        </p>
                      )}
                    </div>
                  ) : (
                    <div className="text-center py-8 text-muted-foreground">
                      <AlertTriangle className="w-8 h-8 mx-auto mb-2" />
                      <p>No label data available for confusion matrix</p>
                    </div>
                  )}
                </CardContent>
              </Card>
            </TabsContent>
          </Tabs>
        </div>
      )}
    </div>
  )
}

export default ReliabilityAnalysis
