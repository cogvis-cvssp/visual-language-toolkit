import {
  Play,
  Loader2,
  ExternalLink,
  ChevronLeft,
  Cpu,
} from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Progress } from '@/components/ui/Progress'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { formatFileSize } from '@/lib/utils'
import type { Step4Props } from '../types'

export function RunExtraction({
  config,
  outputPath,
  selectedCount,
  totalSize,
  isStarting,
  activeJob,
  onStart,
  onBack,
  onViewJobs,
}: Step4Props) {
  const enabledExtractors = [
    config.enable_mediapipe && 'MediaPipe',
    config.enable_wilor && 'WiLoR',
    config.enable_nlf && 'NLF',
    config.enable_segmentation && 'Segmentation',
  ].filter(Boolean)

  const hasActiveJob = activeJob && (activeJob.status === 'running' || activeJob.status === 'pending')

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div>
        <h2 className="text-lg font-semibold mb-1">Review & Start Extraction</h2>
        <p className="text-sm text-muted-foreground">
          Verify your configuration and start the extraction process
        </p>
      </div>

      {/* Summary Card */}
      <Card>
        <CardHeader bordered compact>
          <CardTitle className="text-sm">Extraction Summary</CardTitle>
        </CardHeader>
        <CardContent className="p-4">
          <div className="grid grid-cols-2 gap-4">
            <div>
              <p className="text-xs text-muted-foreground uppercase">Videos</p>
              <p className="text-lg font-bold font-mono">{selectedCount}</p>
            </div>
            <div>
              <p className="text-xs text-muted-foreground uppercase">Total Size</p>
              <p className="text-lg font-bold font-mono">{formatFileSize(totalSize)}</p>
            </div>
            <div>
              <p className="text-xs text-muted-foreground uppercase">Output Path</p>
              <p className="text-sm font-mono truncate">{outputPath}</p>
            </div>
            <div>
              <p className="text-xs text-muted-foreground uppercase">Device</p>
              <p className="text-sm font-mono flex items-center gap-2">
                <Cpu className="w-4 h-4" />
                {config.device}
              </p>
            </div>
          </div>

          <div className="mt-4 pt-4 border-t">
            <p className="text-xs text-muted-foreground uppercase mb-2">Extractors</p>
            <div className="flex flex-wrap gap-2">
              {enabledExtractors.map((name) => (
                <span
                  key={name as string}
                  className="px-2 py-1 bg-primary/10 text-primary text-sm font-medium rounded"
                >
                  {name}
                </span>
              ))}
              {enabledExtractors.length === 0 && (
                <span className="text-sm text-muted-foreground">No extractors selected</span>
              )}
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Active Job Status */}
      {hasActiveJob && (
        <Card className="border-primary">
          <CardHeader bordered compact className="bg-primary/5">
            <CardTitle className="text-sm flex items-center gap-2">
              <Loader2 className="w-4 h-4 animate-spin" />
              Extraction in Progress
            </CardTitle>
          </CardHeader>
          <CardContent className="p-4">
            <div className="space-y-3">
              <div className="flex items-center justify-between text-sm">
                <span className="text-muted-foreground">Job ID</span>
                <span className="font-mono">{activeJob.job_id.slice(0, 12)}</span>
              </div>
              <div className="flex items-center justify-between text-sm">
                <span className="text-muted-foreground">Progress</span>
                <span className="font-mono">
                  {activeJob.processed_videos} / {activeJob.total_videos} videos
                </span>
              </div>
              <Progress
                value={(activeJob.processed_videos / activeJob.total_videos) * 100}
                className="h-2"
              />
              {activeJob.current_video && (
                <p className="text-xs text-muted-foreground truncate">
                  Processing: {activeJob.current_video}
                </p>
              )}
              {activeJob.current_stage && (
                <p className="text-xs text-primary">
                  Stage: {activeJob.current_stage}
                </p>
              )}
            </div>
          </CardContent>
        </Card>
      )}

      {/* Start Button */}
      <div className="flex items-center gap-4">
        <Button
          size="lg"
          onClick={onStart}
          disabled={isStarting || hasActiveJob || enabledExtractors.length === 0}
          className="flex-1"
        >
          {isStarting ? (
            <>
              <Loader2 className="w-5 h-5 mr-2 animate-spin" />
              Starting...
            </>
          ) : hasActiveJob ? (
            <>
              <Loader2 className="w-5 h-5 mr-2 animate-spin" />
              Extraction Running
            </>
          ) : (
            <>
              <Play className="w-5 h-5 mr-2" />
              Start Extraction
            </>
          )}
        </Button>
        <Button variant="outline" size="lg" onClick={onViewJobs}>
          <ExternalLink className="w-4 h-4 mr-2" />
          View All Jobs
        </Button>
      </div>

      {/* Navigation */}
      <div className="flex items-center justify-between pt-4 border-t">
        <Button variant="outline" onClick={onBack}>
          <ChevronLeft className="w-4 h-4 mr-2" />
          Back to Config
        </Button>
      </div>
    </div>
  )
}
