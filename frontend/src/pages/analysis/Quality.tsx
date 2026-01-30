import { useState, useMemo } from 'react'
import { useSearchParams, Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Activity,
  Database,
  Loader2,
  ArrowLeft,
  AlertTriangle,
  CheckCircle2,
  XCircle,
  TrendingUp,
  Eye,
  Hand,
  User,
} from 'lucide-react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
} from 'recharts'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/Tabs'
import * as api from '@/api'
import { useDatasetQuality, type VideoQualityMetrics } from '@/hooks/useQuality'
import { formatTime } from '@/lib/utils'

const COLORS = ['#10b981', '#f59e0b', '#ef4444']
const THRESHOLD_GOOD = 90
const THRESHOLD_WARNING = 70

export function QualityAnalysis() {
  const [searchParams] = useSearchParams()
  const [selectedDataset, setSelectedDataset] = useState<string | null>(
    searchParams.get('dataset')
  )
  const [selectedVideo, setSelectedVideo] = useState<VideoQualityMetrics | null>(null)

  // Fetch available datasets from API
  const { data: datasets, isLoading: isLoadingDatasets } = useQuery({
    queryKey: ['datasets-list'],
    queryFn: api.listDatasets,
  })

  // Fetch quality metrics
  const { data: qualityData, isLoading, isError, error } = useDatasetQuality(
    selectedDataset,
    100
  )

  // Calculate summary statistics
  const summaryStats = useMemo(() => {
    if (!qualityData?.per_video_metrics) return null

    const metrics = qualityData.per_video_metrics
    const goodCount = metrics.filter((m) => m.hand_detection_rate >= THRESHOLD_GOOD).length
    const warningCount = metrics.filter(
      (m) =>
        m.hand_detection_rate >= THRESHOLD_WARNING && m.hand_detection_rate < THRESHOLD_GOOD
    ).length
    const problemCount = metrics.filter((m) => m.hand_detection_rate < THRESHOLD_WARNING).length

    return {
      good: goodCount,
      warning: warningCount,
      problem: problemCount,
      total: metrics.length,
      goodPercentage: (goodCount / metrics.length) * 100,
    }
  }, [qualityData?.per_video_metrics])

  // Prepare pie chart data
  const pieData = useMemo(() => {
    if (!summaryStats) return []
    return [
      { name: 'Good (>90%)', value: summaryStats.good },
      { name: 'Warning (70-90%)', value: summaryStats.warning },
      { name: 'Problem (<70%)', value: summaryStats.problem },
    ].filter((d) => d.value > 0)
  }, [summaryStats])

  // Prepare histogram data
  const histogramData = useMemo(() => {
    if (!qualityData?.per_video_metrics) return []

    const bins = [
      { range: '0-20%', min: 0, max: 20, count: 0 },
      { range: '20-40%', min: 20, max: 40, count: 0 },
      { range: '40-60%', min: 40, max: 60, count: 0 },
      { range: '60-80%', min: 60, max: 80, count: 0 },
      { range: '80-100%', min: 80, max: 100, count: 0 },
    ]

    qualityData.per_video_metrics.forEach((m) => {
      const rate = m.hand_detection_rate
      const bin = bins.find((b) => rate >= b.min && rate < b.max + (b.max === 100 ? 1 : 0))
      if (bin) bin.count++
    })

    return bins
  }, [qualityData?.per_video_metrics])

  // Sort videos by detection rate for display
  const sortedVideos = useMemo(() => {
    if (!qualityData?.per_video_metrics) return []
    return [...qualityData.per_video_metrics].sort(
      (a, b) => a.hand_detection_rate - b.hand_detection_rate
    )
  }, [qualityData?.per_video_metrics])

  // Get status icon
  const getStatusIcon = (rate: number) => {
    if (rate >= THRESHOLD_GOOD) return <CheckCircle2 className="w-4 h-4 text-green-500" />
    if (rate >= THRESHOLD_WARNING) return <AlertTriangle className="w-4 h-4 text-yellow-500" />
    return <XCircle className="w-4 h-4 text-red-500" />
  }

  // Get status color
  const getStatusColor = (rate: number) => {
    if (rate >= THRESHOLD_GOOD) return 'text-green-500'
    if (rate >= THRESHOLD_WARNING) return 'text-yellow-500'
    return 'text-red-500'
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
        <h1 className="text-3xl font-bold flex items-center gap-3">
          <Activity className="w-8 h-8 text-pink-500" />
          Extraction Quality
        </h1>
        <p className="text-muted-foreground mt-2">
          Monitor pose extraction quality and identify problem videos
        </p>
      </div>

      {/* Dataset Selector */}
      <Card className="mb-6">
        <CardHeader className="pb-3">
          <CardTitle className="text-sm flex items-center gap-2">
            <Database className="w-4 h-4" />
            Dataset
          </CardTitle>
        </CardHeader>
        <CardContent>
          {isLoadingDatasets ? (
            <div className="flex items-center gap-2 text-muted-foreground">
              <Loader2 className="w-4 h-4 animate-spin" />
              Loading datasets...
            </div>
          ) : datasets && datasets.length > 0 ? (
            <div className="flex flex-wrap gap-2">
              {datasets.map((dataset) => (
                <Button
                  key={dataset.name}
                  variant={selectedDataset === dataset.name ? 'default' : 'outline'}
                  size="sm"
                  onClick={() => {
                    setSelectedDataset(dataset.name)
                    setSelectedVideo(null)
                  }}
                >
                  {dataset.name.toUpperCase()}
                </Button>
              ))}
            </div>
          ) : (
            <div className="text-muted-foreground">No datasets available</div>
          )}
        </CardContent>
      </Card>

      {/* Results */}
      {selectedDataset ? (
        isLoading ? (
          <div className="flex items-center justify-center py-12">
            <Loader2 className="w-8 h-8 animate-spin text-muted-foreground" />
          </div>
        ) : isError ? (
          <Card>
            <CardContent className="py-8 text-center text-red-500">
              Error: {(error as Error).message}
            </CardContent>
          </Card>
        ) : qualityData ? (
          <div className="space-y-6">
            {/* Overview Stats */}
            <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-4">
              <Card>
                <CardContent className="pt-4">
                  <div className="flex items-center gap-2">
                    <Eye className="w-5 h-5 text-blue-500" />
                    <div>
                      <p className="text-2xl font-bold">
                        {qualityData.total_videos.toLocaleString()}
                      </p>
                      <p className="text-xs text-muted-foreground">Total Videos</p>
                    </div>
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardContent className="pt-4">
                  <div className="flex items-center gap-2">
                    <TrendingUp className="w-5 h-5 text-green-500" />
                    <div>
                      <p className={`text-2xl font-bold ${getStatusColor(qualityData.overall_hand_detection_rate)}`}>
                        {qualityData.overall_hand_detection_rate.toFixed(1)}%
                      </p>
                      <p className="text-xs text-muted-foreground">Hand Detection</p>
                    </div>
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardContent className="pt-4">
                  <div className="flex items-center gap-2">
                    <User className="w-5 h-5 text-purple-500" />
                    <div>
                      <p className={`text-2xl font-bold ${getStatusColor(qualityData.overall_body_detection_rate)}`}>
                        {qualityData.overall_body_detection_rate.toFixed(1)}%
                      </p>
                      <p className="text-xs text-muted-foreground">Body Detection</p>
                    </div>
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardContent className="pt-4">
                  <div className="flex items-center gap-2">
                    <Hand className="w-5 h-5 text-orange-500" />
                    <div>
                      <p className="text-2xl font-bold">
                        {qualityData.mean_confidence.toFixed(1)}%
                      </p>
                      <p className="text-xs text-muted-foreground">Mean Confidence</p>
                    </div>
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardContent className="pt-4">
                  <div className="flex items-center gap-2">
                    <CheckCircle2 className="w-5 h-5 text-green-500" />
                    <div>
                      <p className="text-2xl font-bold text-green-500">
                        {summaryStats?.good || 0}
                      </p>
                      <p className="text-xs text-muted-foreground">Good Videos</p>
                    </div>
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardContent className="pt-4">
                  <div className="flex items-center gap-2">
                    <AlertTriangle className="w-5 h-5 text-red-500" />
                    <div>
                      <p className="text-2xl font-bold text-red-500">
                        {qualityData.videos_with_issues}
                      </p>
                      <p className="text-xs text-muted-foreground">With Issues</p>
                    </div>
                  </div>
                </CardContent>
              </Card>
            </div>

            <Tabs defaultValue="overview">
              <TabsList>
                <TabsTrigger value="overview">Overview</TabsTrigger>
                <TabsTrigger value="videos">Per-Video Breakdown</TabsTrigger>
                <TabsTrigger value="problems">Problem Frames</TabsTrigger>
              </TabsList>

              <TabsContent value="overview" className="mt-4">
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  {/* Pie Chart */}
                  <Card>
                    <CardHeader>
                      <CardTitle>Quality Distribution</CardTitle>
                      <CardDescription>
                        Videos categorized by hand detection rate
                      </CardDescription>
                    </CardHeader>
                    <CardContent>
                      <ResponsiveContainer width="100%" height={300}>
                        <PieChart>
                          <Pie
                            data={pieData}
                            cx="50%"
                            cy="50%"
                            innerRadius={60}
                            outerRadius={100}
                            paddingAngle={2}
                            dataKey="value"
                            label={({ name, percent }) =>
                              `${name} ${(percent * 100).toFixed(0)}%`
                            }
                          >
                            {pieData.map((_, index) => (
                              <Cell key={`cell-${index}`} fill={COLORS[index]} />
                            ))}
                          </Pie>
                          <Tooltip />
                        </PieChart>
                      </ResponsiveContainer>
                    </CardContent>
                  </Card>

                  {/* Histogram */}
                  <Card>
                    <CardHeader>
                      <CardTitle>Detection Rate Distribution</CardTitle>
                      <CardDescription>
                        Number of videos in each detection rate range
                      </CardDescription>
                    </CardHeader>
                    <CardContent>
                      <ResponsiveContainer width="100%" height={300}>
                        <BarChart data={histogramData}>
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis dataKey="range" />
                          <YAxis />
                          <Tooltip
                            formatter={(value: number) => [value, 'Videos']}
                          />
                          <Bar
                            dataKey="count"
                            fill="#8b5cf6"
                            radius={[4, 4, 0, 0]}
                          />
                        </BarChart>
                      </ResponsiveContainer>
                    </CardContent>
                  </Card>
                </div>
              </TabsContent>

              <TabsContent value="videos" className="mt-4">
                <Card>
                  <CardHeader>
                    <CardTitle>Per-Video Quality Metrics</CardTitle>
                    <CardDescription>
                      Sorted by hand detection rate (lowest first)
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="border rounded-lg overflow-hidden">
                      {/* Header */}
                      <div className="grid grid-cols-12 gap-2 p-3 bg-muted font-medium text-sm">
                        <div className="col-span-1">Status</div>
                        <div className="col-span-4">Video</div>
                        <div className="col-span-1 text-right">Frames</div>
                        <div className="col-span-2 text-right">Hand %</div>
                        <div className="col-span-2 text-right">Body %</div>
                        <div className="col-span-2 text-right">Confidence</div>
                      </div>

                      {/* Rows */}
                      <div className="max-h-[500px] overflow-auto">
                        {sortedVideos.map((video: VideoQualityMetrics, index: number) => (
                          <div
                            key={index}
                            className={`grid grid-cols-12 gap-2 p-3 border-t text-sm hover:bg-muted/50 cursor-pointer ${
                              selectedVideo?.video_id === video.video_id
                                ? 'bg-primary/10'
                                : ''
                            }`}
                            onClick={() => setSelectedVideo(video)}
                          >
                            <div className="col-span-1">
                              {getStatusIcon(video.hand_detection_rate)}
                            </div>
                            <div className="col-span-4 truncate font-mono text-xs">
                              {video.video_id}
                            </div>
                            <div className="col-span-1 text-right text-muted-foreground">
                              {video.total_frames.toLocaleString()}
                            </div>
                            <div
                              className={`col-span-2 text-right font-mono ${getStatusColor(
                                video.hand_detection_rate
                              )}`}
                            >
                              {video.hand_detection_rate.toFixed(1)}%
                            </div>
                            <div
                              className={`col-span-2 text-right font-mono ${getStatusColor(
                                video.body_detection_rate
                              )}`}
                            >
                              {video.body_detection_rate.toFixed(1)}%
                            </div>
                            <div className="col-span-2 text-right font-mono">
                              {video.mean_hand_confidence.toFixed(1)}%
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </CardContent>
                </Card>

                {/* Selected Video Detail */}
                {selectedVideo && (
                  <Card className="mt-6">
                    <CardHeader>
                      <CardTitle className="flex items-center gap-2">
                        {getStatusIcon(selectedVideo.hand_detection_rate)}
                        Video Details: {selectedVideo.video_id}
                      </CardTitle>
                    </CardHeader>
                    <CardContent>
                      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
                        <div className="p-4 bg-muted rounded-lg">
                          <p className="text-2xl font-bold">
                            {selectedVideo.total_frames.toLocaleString()}
                          </p>
                          <p className="text-xs text-muted-foreground">Total Frames</p>
                        </div>
                        <div className="p-4 bg-muted rounded-lg">
                          <p
                            className={`text-2xl font-bold ${getStatusColor(
                              selectedVideo.hand_detection_rate
                            )}`}
                          >
                            {selectedVideo.hand_detection_rate.toFixed(1)}%
                          </p>
                          <p className="text-xs text-muted-foreground">Hand Detection</p>
                        </div>
                        <div className="p-4 bg-muted rounded-lg">
                          <p
                            className={`text-2xl font-bold ${getStatusColor(
                              selectedVideo.body_detection_rate
                            )}`}
                          >
                            {selectedVideo.body_detection_rate.toFixed(1)}%
                          </p>
                          <p className="text-xs text-muted-foreground">Body Detection</p>
                        </div>
                        <div className="p-4 bg-muted rounded-lg">
                          <p className="text-2xl font-bold">
                            {selectedVideo.mean_hand_confidence.toFixed(1)}%
                          </p>
                          <p className="text-xs text-muted-foreground">Hand Confidence</p>
                        </div>
                      </div>

                      <div className="flex gap-4 mb-4">
                        <div className="flex items-center gap-2">
                          <Hand className="w-4 h-4" />
                          <span className="text-sm">
                            Left Hand:{' '}
                            {selectedVideo.has_left_hand ? (
                              <CheckCircle2 className="w-4 h-4 text-green-500 inline" />
                            ) : (
                              <XCircle className="w-4 h-4 text-red-500 inline" />
                            )}
                          </span>
                        </div>
                        <div className="flex items-center gap-2">
                          <Hand className="w-4 h-4 transform scale-x-[-1]" />
                          <span className="text-sm">
                            Right Hand:{' '}
                            {selectedVideo.has_right_hand ? (
                              <CheckCircle2 className="w-4 h-4 text-green-500 inline" />
                            ) : (
                              <XCircle className="w-4 h-4 text-red-500 inline" />
                            )}
                          </span>
                        </div>
                      </div>

                      {selectedVideo.problem_frames.length > 0 && (
                        <div>
                          <h4 className="font-medium mb-2">
                            Problem Frames ({selectedVideo.problem_frames.length})
                          </h4>
                          <div className="flex flex-wrap gap-2 max-h-32 overflow-auto">
                            {selectedVideo.problem_frames.slice(0, 50).map((pf, i) => (
                              <span
                                key={i}
                                className="px-2 py-1 bg-red-500/10 text-red-500 text-xs rounded"
                                title={pf.issues.join(', ')}
                              >
                                Frame {pf.frame} ({formatTime(pf.time)})
                              </span>
                            ))}
                            {selectedVideo.problem_frames.length > 50 && (
                              <span className="text-xs text-muted-foreground">
                                +{selectedVideo.problem_frames.length - 50} more
                              </span>
                            )}
                          </div>
                        </div>
                      )}
                    </CardContent>
                  </Card>
                )}
              </TabsContent>

              <TabsContent value="problems" className="mt-4">
                <Card>
                  <CardHeader>
                    <CardTitle>Problem Frame Analysis</CardTitle>
                    <CardDescription>
                      Frames with detection issues across the dataset
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    {qualityData.per_video_metrics.some((v) => v.problem_frames.length > 0) ? (
                      <div className="space-y-4">
                        {qualityData.per_video_metrics
                          .filter((v) => v.problem_frames.length > 0)
                          .sort((a, b) => b.problem_frames.length - a.problem_frames.length)
                          .slice(0, 20)
                          .map((video) => (
                            <div
                              key={video.video_id}
                              className="p-4 border rounded-lg"
                            >
                              <div className="flex items-center justify-between mb-2">
                                <div className="flex items-center gap-2">
                                  {getStatusIcon(video.hand_detection_rate)}
                                  <span className="font-medium font-mono text-sm">
                                    {video.video_id}
                                  </span>
                                </div>
                                <span className="text-sm text-red-500">
                                  {video.problem_frames.length} problem frames
                                </span>
                              </div>
                              <div className="flex flex-wrap gap-1">
                                {video.problem_frames.slice(0, 20).map((pf, i) => (
                                  <span
                                    key={i}
                                    className="px-1.5 py-0.5 bg-muted text-xs rounded"
                                    title={pf.issues.join(', ')}
                                  >
                                    {pf.frame}
                                  </span>
                                ))}
                                {video.problem_frames.length > 20 && (
                                  <span className="text-xs text-muted-foreground">
                                    +{video.problem_frames.length - 20}
                                  </span>
                                )}
                              </div>
                            </div>
                          ))}
                      </div>
                    ) : (
                      <div className="text-center py-8 text-green-500">
                        <CheckCircle2 className="w-12 h-12 mx-auto mb-4" />
                        <p className="font-medium">No problem frames detected</p>
                        <p className="text-sm text-muted-foreground mt-2">
                          All frames have acceptable detection rates
                        </p>
                      </div>
                    )}
                  </CardContent>
                </Card>
              </TabsContent>
            </Tabs>
          </div>
        ) : null
      ) : (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>Select a dataset above to view extraction quality metrics</p>
          </div>
        </Card>
      )}
    </div>
  )
}

export default QualityAnalysis
