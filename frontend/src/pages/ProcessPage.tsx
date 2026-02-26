import { useState, useMemo, useCallback } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Cpu,
  CheckSquare,
  Square,
  Play,
  Loader2,
  FileText,
  Video,
  CheckCircle2,
  XCircle,
  Clock,
  RefreshCw,
  Download,
  BarChart3,
  FolderOpen,
  AlertCircle,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Progress } from '@/components/ui/Progress'
import { WorkspaceSwitcher } from '@/components/WorkspaceSwitcher'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import { useSubmitProcessing, useProcessingJobs, useSignRepDictionaries } from '@/hooks/useProcessing'
import { getProcessingOutputUrl } from '@/api'
import { cn } from '@/lib/utils'

type ProcessingType = 'segments' | 'spots' | 'both'
type ModelChoice = 'SIGNREP' | 'SIGNREP-BSLCP'

export function ProcessPage() {
  const navigate = useNavigate()
  const { matches, unmatchedVideos, sourcePath, sourceType } = useWorkspaceStore()

  // Selection state
  const [selectedPaths, setSelectedPaths] = useState<Set<string>>(new Set())
  const [processingType, setProcessingType] = useState<ProcessingType>('segments')
  const [model, setModel] = useState<ModelChoice>('SIGNREP')
  const [mergeIntoExisting, setMergeIntoExisting] = useState(true)
  const [selectedDicts, setSelectedDicts] = useState<string[]>([])

  const submitMutation = useSubmitProcessing()
  const { data: jobsData, isLoading: isLoadingJobs } = useProcessingJobs()

  // Only fetch dictionaries when spotting mode is relevant
  const needsDicts = processingType === 'spots' || processingType === 'both'
  const { data: dictionaries, isLoading: isLoadingDicts } = useSignRepDictionaries()

  // Build items list: all videos with ELAN pairing info
  const videoItems = useMemo(() => {
    const items: Array<{
      path: string
      name: string
      hasElan: boolean
      elanName?: string
    }> = []
    for (const m of matches) {
      items.push({
        path: m.video.path,
        name: m.video.name,
        hasElan: !!m.elan,
        elanName: m.elan?.name,
      })
    }
    for (const v of unmatchedVideos) {
      items.push({
        path: v.path,
        name: v.name,
        hasElan: false,
      })
    }
    return items
  }, [matches, unmatchedVideos])

  const anySelectedHasElan = useMemo(
    () => videoItems.some((v) => selectedPaths.has(v.path) && v.hasElan),
    [videoItems, selectedPaths]
  )

  const toggleSelect = useCallback((path: string) => {
    setSelectedPaths((prev) => {
      const next = new Set(prev)
      if (next.has(path)) next.delete(path)
      else next.add(path)
      return next
    })
  }, [])

  const selectAll = useCallback(() => {
    setSelectedPaths(new Set(videoItems.map((v) => v.path)))
  }, [videoItems])

  const deselectAll = useCallback(() => {
    setSelectedPaths(new Set())
  }, [])

  const toggleDict = useCallback((dictPath: string) => {
    setSelectedDicts((prev) =>
      prev.includes(dictPath) ? prev.filter((d) => d !== dictPath) : [...prev, dictPath]
    )
  }, [])

  const handleSubmit = useCallback(() => {
    if (selectedPaths.size === 0) return
    const currentWorkspace = useWorkspaceStore.getState().activeWorkspaceName
    submitMutation.mutate({
      video_paths: Array.from(selectedPaths),
      type: processingType,
      model,
      merge_into_existing: mergeIntoExisting,
      workspace: currentWorkspace || undefined,
      dictionary_dirs: needsDicts ? selectedDicts : undefined,
      top_k: needsDicts ? 5 : undefined,
    })
  }, [selectedPaths, processingType, model, mergeIntoExisting, submitMutation, needsDicts, selectedDicts])

  const hasWorkspace = sourceType !== 'none' && sourcePath

  if (!hasWorkspace) {
    return (
      <div className="h-full flex items-center justify-center p-6">
        <div className="text-center">
          <Cpu className="w-12 h-12 mx-auto mb-4 text-muted-foreground" />
          <h1 className="text-2xl font-bold mb-2">Process</h1>
          <p className="text-muted-foreground">
            Open a workspace first to process videos.
          </p>
        </div>
      </div>
    )
  }

  return (
    <div className="p-8 space-y-6 max-w-[1200px] mx-auto">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <div className="flex items-center gap-3 mb-1">
            <WorkspaceSwitcher />
          </div>
          <p className="text-sm text-muted-foreground">
            Select videos to extract features and segment signs.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Video selection - 2 cols */}
        <div className="lg:col-span-2 space-y-4">
          {/* Select controls */}
          <div className="flex items-center justify-between">
            <span className="text-sm font-medium">
              {selectedPaths.size} of {videoItems.length} videos selected
            </span>
            <div className="flex gap-2">
              <Button variant="ghost" size="sm" onClick={selectAll}>
                Select All
              </Button>
              <Button variant="ghost" size="sm" onClick={deselectAll}>
                Clear
              </Button>
            </div>
          </div>

          {/* Video grid */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 max-h-[500px] overflow-auto">
            {videoItems.map((item) => {
              const isSelected = selectedPaths.has(item.path)
              return (
                <button
                  key={item.path}
                  onClick={() => toggleSelect(item.path)}
                  className={cn(
                    'flex items-center gap-3 p-3 border text-left transition-colors',
                    isSelected
                      ? 'bg-primary/10 border-primary'
                      : 'bg-background hover:bg-muted border-border'
                  )}
                >
                  {isSelected ? (
                    <CheckSquare className="w-4 h-4 text-primary flex-shrink-0" />
                  ) : (
                    <Square className="w-4 h-4 text-muted-foreground flex-shrink-0" />
                  )}
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <Video className="w-3.5 h-3.5 text-muted-foreground flex-shrink-0" />
                      <span className="font-mono text-sm truncate">{item.name}</span>
                    </div>
                    {item.hasElan && (
                      <div className="flex items-center gap-1.5 mt-1">
                        <FileText className="w-3 h-3 text-green-500" />
                        <span className="text-xs text-green-600 dark:text-green-400 font-mono truncate">
                          {item.elanName}
                        </span>
                      </div>
                    )}
                  </div>
                </button>
              )
            })}
          </div>
        </div>

        {/* Processing options - 1 col */}
        <div className="space-y-4">
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm">Processing Options</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              {/* Type */}
              <div>
                <label className="text-xs font-medium text-muted-foreground mb-2 block">
                  Type
                </label>
                <div className="space-y-1.5">
                  {(['segments', 'spots', 'both'] as ProcessingType[]).map((t) => (
                    <label
                      key={t}
                      className={cn(
                        'flex items-center gap-2 px-3 py-2 border cursor-pointer transition-colors',
                        processingType === t
                          ? 'bg-primary/10 border-primary'
                          : 'hover:bg-muted border-border'
                      )}
                    >
                      <input
                        type="radio"
                        name="processingType"
                        value={t}
                        checked={processingType === t}
                        onChange={() => setProcessingType(t)}
                        className="sr-only"
                      />
                      <span className="text-sm capitalize">{t}</span>
                    </label>
                  ))}
                </div>
              </div>

              {/* Model */}
              <div>
                <label className="text-xs font-medium text-muted-foreground mb-2 block">
                  Model
                </label>
                <select
                  value={model}
                  onChange={(e) => setModel(e.target.value as ModelChoice)}
                  className="w-full px-3 py-2 border bg-background text-sm font-mono"
                >
                  <option value="SIGNREP">SIGNREP</option>
                  <option value="SIGNREP-BSLCP">SIGNREP-BSLCP</option>
                </select>
              </div>

              {/* Dictionary selector -- shown for spots/both */}
              {needsDicts && (
                <div>
                  <label className="text-xs font-medium text-muted-foreground mb-2 block">
                    Dictionaries
                  </label>
                  {isLoadingDicts ? (
                    <div className="flex items-center gap-2 text-xs text-muted-foreground py-2">
                      <Loader2 className="w-3 h-3 animate-spin" />
                      Loading dictionaries...
                    </div>
                  ) : dictionaries && dictionaries.length > 0 ? (
                    <div className="space-y-1.5 max-h-[160px] overflow-auto">
                      {dictionaries.map((dict) => {
                        const isSelected = selectedDicts.includes(dict.path)
                        return (
                          <button
                            key={dict.path}
                            onClick={() => toggleDict(dict.path)}
                            className={cn(
                              'flex items-center gap-2 w-full px-3 py-2 border text-left text-xs transition-colors',
                              isSelected
                                ? 'bg-primary/10 border-primary'
                                : 'hover:bg-muted border-border'
                            )}
                          >
                            {isSelected ? (
                              <CheckSquare className="w-3.5 h-3.5 text-primary flex-shrink-0" />
                            ) : (
                              <Square className="w-3.5 h-3.5 text-muted-foreground flex-shrink-0" />
                            )}
                            <div className="min-w-0 flex-1">
                              <div className="font-medium truncate">{dict.name}</div>
                              <div className="text-muted-foreground">
                                {dict.dataset} -- {dict.num_files} files ({dict.format})
                              </div>
                            </div>
                          </button>
                        )
                      })}
                    </div>
                  ) : (
                    <div className="flex items-center gap-2 text-xs text-muted-foreground py-2">
                      <FolderOpen className="w-3 h-3" />
                      No dictionaries found
                    </div>
                  )}
                </div>
              )}

              {/* Merge checkbox */}
              {anySelectedHasElan && (
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={mergeIntoExisting}
                    onChange={(e) => setMergeIntoExisting(e.target.checked)}
                    className="rounded border-border"
                  />
                  <span className="text-sm">Merge into existing ELAN</span>
                </label>
              )}

              {/* Submit */}
              <Button
                className="w-full"
                onClick={handleSubmit}
                disabled={selectedPaths.size === 0 || submitMutation.isPending}
              >
                {submitMutation.isPending ? (
                  <>
                    <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                    Submitting...
                  </>
                ) : (
                  <>
                    <Play className="w-4 h-4 mr-2" />
                    Process {selectedPaths.size} Video{selectedPaths.size !== 1 ? 's' : ''}
                  </>
                )}
              </Button>

              {submitMutation.isError && (
                <p className="text-xs text-destructive">
                  {(submitMutation.error as Error).message}
                </p>
              )}

              {submitMutation.isSuccess && (
                <p className="text-xs text-green-600 dark:text-green-400">
                  Job submitted: {submitMutation.data.job_id}
                </p>
              )}
            </CardContent>
          </Card>

          {/* Recent jobs */}
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm flex items-center gap-2">
                Recent Jobs
                {isLoadingJobs && <Loader2 className="w-3 h-3 animate-spin" />}
              </CardTitle>
            </CardHeader>
            <CardContent>
              {jobsData?.jobs && jobsData.jobs.length > 0 ? (
                <div className="space-y-2 max-h-[400px] overflow-auto">
                  {jobsData.jobs.map((job) => (
                    <JobCard key={job.job_id} job={job} onEvaluate={() => navigate('/evaluation')} />
                  ))}
                </div>
              ) : (
                <p className="text-xs text-muted-foreground">No recent jobs</p>
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  )
}

// Individual job card with expanded output for completed jobs
function JobCard({
  job,
  onEvaluate,
}: {
  job: { job_id: string; status: string; type: string; model: string; total_videos: number; processed_videos: number; output_files?: string[]; error?: string }
  onEvaluate: () => void
}) {
  const [expanded, setExpanded] = useState(false)
  const isCompleted = job.status === 'completed'
  const isFailed = job.status === 'failed'
  const outputFiles = (job as any).output_files as string[] | undefined

  return (
    <div className="p-2 border text-xs space-y-1">
      <div className="flex items-center justify-between">
        <button
          onClick={() => isCompleted && setExpanded(!expanded)}
          className={cn(
            'font-mono truncate max-w-[120px] text-left',
            isCompleted && 'hover:text-primary cursor-pointer'
          )}
        >
          {job.job_id.slice(0, 8)}
        </button>
        <JobStatusBadge status={job.status} />
      </div>
      <div className="text-muted-foreground">
        {job.type} / {job.model}
      </div>
      {job.total_videos > 0 && (
        <Progress
          value={
            (job.processed_videos / job.total_videos) * 100
          }
          className="h-1.5"
        />
      )}
      <div className="text-muted-foreground">
        {job.processed_videos}/{job.total_videos} videos
      </div>

      {/* Failed job: show error */}
      {isFailed && (job as any).error && (
        <div className="flex items-start gap-1.5 mt-1 p-1.5 bg-destructive/10 border border-destructive/20">
          <AlertCircle className="w-3 h-3 text-destructive flex-shrink-0 mt-0.5" />
          <span className="text-destructive break-all">{(job as any).error}</span>
        </div>
      )}

      {/* Completed job: show actions and output files */}
      {isCompleted && (
        <div className="mt-1.5 pt-1.5 border-t border-border space-y-1.5">
          <Button
            variant="outline"
            size="sm"
            className="w-full h-7 text-xs"
            onClick={onEvaluate}
          >
            <BarChart3 className="w-3 h-3 mr-1.5" />
            Evaluate
          </Button>

          {expanded && outputFiles && outputFiles.length > 0 && (
            <div className="space-y-1">
              <span className="text-muted-foreground font-medium">Output files:</span>
              {outputFiles.map((filename) => (
                <a
                  key={filename}
                  href={getProcessingOutputUrl(job.job_id, filename)}
                  download
                  className="flex items-center gap-1.5 px-2 py-1 bg-muted hover:bg-muted/80 transition-colors truncate"
                >
                  <Download className="w-3 h-3 flex-shrink-0" />
                  <span className="font-mono truncate">{filename}</span>
                </a>
              ))}
            </div>
          )}

          {expanded && (!outputFiles || outputFiles.length === 0) && (
            <p className="text-muted-foreground">No output files recorded.</p>
          )}
        </div>
      )}
    </div>
  )
}

function JobStatusBadge({ status }: { status: string }) {
  switch (status) {
    case 'completed':
      return (
        <span className="flex items-center gap-1 text-green-600 dark:text-green-400">
          <CheckCircle2 className="w-3 h-3" />
          Done
        </span>
      )
    case 'failed':
      return (
        <span className="flex items-center gap-1 text-destructive">
          <XCircle className="w-3 h-3" />
          Failed
        </span>
      )
    case 'running':
      return (
        <span className="flex items-center gap-1 text-blue-500">
          <RefreshCw className="w-3 h-3 animate-spin" />
          Running
        </span>
      )
    default:
      return (
        <span className="flex items-center gap-1 text-muted-foreground">
          <Clock className="w-3 h-3" />
          {status}
        </span>
      )
  }
}

export default ProcessPage
