import { useNavigate } from 'react-router-dom'
import { X, Terminal } from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { cn } from '@/lib/utils'

import {
  SourceSelection,
  VideoSelection,
  ExtractionConfigStep,
  RunExtraction,
  JobMonitorPanel,
} from './components'
import { useExtractionWizard } from './hooks'
import type { WizardStep } from './types'

/**
 * Extract Page - Orchestrates the extraction wizard workflow
 *
 * The wizard has 4 steps:
 * 1. Source Selection - Choose workspace, local path, or upload
 * 2. Video Selection - Select which videos to process
 * 3. Configuration - Configure extractors and output
 * 4. Run - Review and start extraction
 */
export function ExtractPage() {
  const navigate = useNavigate()

  const {
    // State
    currentStep,
    setCurrentStep,
    sourceType,
    customPath,
    setCustomPath,
    isScanning,
    activeJobId,
    setActiveJobId,
    showJobPanel,
    setShowJobPanel,
    config,
    setConfig,

    // Store values
    dataSource,
    selectedVideoFiles,
    outputPath,
    setOutputPath,
    extractionPaths,
    setExtractionPaths,

    // Computed
    hasDataSource,
    hasWorkspace,
    workspaceVideoCount,
    workspacePath,
    videos,
    featureMap,
    detectingFeatures,
    selectedCount,
    totalVideos,
    totalSize,

    // Query data
    jobs,
    activeJobData,

    // Handlers
    handleUseWorkspace,
    handleScanPath,
    handleFilesUploaded,
    handleSelectAll,
    handleSelectNone,
    handleStartExtraction,
    handleReset,
    toggleVideoSelection,
    refetchFeatures,
    refetchJobs,
    cancelJob,
    canProceedToStep,

    // Mutation states
    isStarting,
  } = useExtractionWizard()

  return (
    <div className="h-full flex flex-col min-h-0">
      {/* Header */}
      <div className="flex-none border-b border-border bg-background px-6 py-4">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight">Process</h1>
            <p className="text-sm text-muted-foreground mt-1">
              Extract pose features from video datasets
            </p>
          </div>
          <div className="flex items-center gap-3">
            {hasDataSource && (
              <Button variant="outline" size="sm" onClick={handleReset}>
                <X className="w-4 h-4 mr-2" />
                Reset
              </Button>
            )}
            {jobs && jobs.length > 0 && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => setShowJobPanel(!showJobPanel)}
              >
                <Terminal className="w-4 h-4 mr-2" />
                {jobs.filter(j => j.status === 'running').length > 0
                  ? `${jobs.filter(j => j.status === 'running').length} Running`
                  : `${jobs.length} Jobs`}
              </Button>
            )}
          </div>
        </div>

        {/* Step Indicator */}
        <div className="flex items-center gap-2 mt-4">
          {([1, 2, 3, 4] as WizardStep[]).map((step) => (
            <button
              key={step}
              onClick={() => canProceedToStep(step) && setCurrentStep(step)}
              disabled={!canProceedToStep(step)}
              className={cn(
                'flex items-center gap-2 px-3 py-1.5 text-sm font-medium transition-colors',
                currentStep === step
                  ? 'bg-primary text-primary-foreground'
                  : canProceedToStep(step)
                    ? 'bg-muted hover:bg-muted/80 text-foreground'
                    : 'bg-muted/50 text-muted-foreground cursor-not-allowed'
              )}
            >
              <span className="w-5 h-5 flex items-center justify-center bg-background/20 rounded-full text-xs">
                {step}
              </span>
              {step === 1 && 'Source'}
              {step === 2 && 'Videos'}
              {step === 3 && 'Config'}
              {step === 4 && 'Run'}
            </button>
          ))}
        </div>
      </div>

      {/* Main Content */}
      <div className={cn(
        'flex-1 min-h-0',
        showJobPanel ? 'grid grid-cols-[1fr_400px]' : 'flex flex-col'
      )}>
        {/* Wizard Content */}
        <div className="flex-1 overflow-y-auto p-6">
          {currentStep === 1 && (
            <SourceSelection
              hasWorkspace={hasWorkspace}
              workspaceVideoCount={workspaceVideoCount}
              workspacePath={workspacePath}
              onUseWorkspace={handleUseWorkspace}
              customPath={customPath}
              isScanning={isScanning}
              onCustomPathChange={setCustomPath}
              onScanPath={handleScanPath}
              onFilesUploaded={handleFilesUploaded}
              sourceType={sourceType}
            />
          )}

          {currentStep === 2 && (
            <VideoSelection
              videos={videos}
              selectedVideos={selectedVideoFiles}
              featureMap={featureMap}
              detectingFeatures={detectingFeatures}
              onToggleVideo={toggleVideoSelection}
              onSelectAll={handleSelectAll}
              onSelectNone={handleSelectNone}
              onRefreshFeatures={() => refetchFeatures()}
              onNext={() => setCurrentStep(3)}
              onBack={() => setCurrentStep(1)}
              dataSourceName={dataSource.datasetName || dataSource.rootPath || 'Uploaded Files'}
            />
          )}

          {currentStep === 3 && (
            <ExtractionConfigStep
              config={config}
              setConfig={setConfig}
              outputPath={outputPath}
              setOutputPath={setOutputPath}
              extractionPaths={extractionPaths}
              setExtractionPaths={setExtractionPaths}
              dataSourceName={dataSource.datasetName}
              selectedCount={selectedCount || totalVideos}
              totalSize={totalSize}
              onNext={() => setCurrentStep(4)}
              onBack={() => setCurrentStep(2)}
            />
          )}

          {currentStep === 4 && (
            <RunExtraction
              config={config}
              outputPath={outputPath}
              selectedCount={selectedCount || totalVideos}
              totalSize={totalSize}
              isStarting={isStarting}
              activeJob={activeJobData || jobs?.find(j => j.job_id === activeJobId)}
              onStart={handleStartExtraction}
              onBack={() => setCurrentStep(3)}
              onViewJobs={() => navigate('/')}
            />
          )}
        </div>

        {/* Job Monitor Panel */}
        {showJobPanel && (
          <JobMonitorPanel
            jobs={jobs || []}
            activeJobId={activeJobId}
            activeJob={activeJobData}
            onSelectJob={setActiveJobId}
            onCancelJob={(id) => cancelJob(id)}
            onRefresh={() => refetchJobs()}
            onClose={() => setShowJobPanel(false)}
          />
        )}
      </div>
    </div>
  )
}
