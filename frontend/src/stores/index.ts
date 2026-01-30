/**
 * Store exports
 *
 * The stores have been split into domain-specific modules:
 * - useUIStore: theme, sidebar, notifications
 * - useDataSourceStore: data source, workspace context, recent items, video selection
 * - useExtractionStore: extraction paths, output, jobs, extracted features
 * - useViewerStore: playback, paths, timeline, navigation
 * - useAnalysisStore: analysis dataset selection, API health
 *
 * The original useAppStore is maintained for backward compatibility but
 * new code should prefer the domain-specific stores.
 */

// Domain-specific stores
export { useUIStore } from './useUIStore'
export type { AppNotification } from './useUIStore'

export { useDataSourceStore } from './useDataSourceStore'
export type { DataSource, DataSourceType, RecentItem, WorkspaceContext } from './useDataSourceStore'

export { useExtractionStore } from './useExtractionStore'
export type { ExtractionPaths, ExtractedFeatures } from './useExtractionStore'

export { useViewerStore } from './useViewerStore'

export { useAnalysisStore } from './useAnalysisStore'
export type { ApiHealthStatus } from './useAnalysisStore'

// Backward compatibility - re-export useAppStore
export { useAppStore } from './appStore'
