/**
 * Extract Page
 *
 * This file re-exports the refactored ExtractPage from the features folder.
 * The extraction feature has been modularized into:
 *
 * - frontend/src/features/extraction/
 *   - ExtractPage.tsx - Main orchestrator (<200 lines)
 *   - components/
 *     - SourceSelection.tsx - Step 1: Select data source
 *     - VideoSelection.tsx - Step 2: Select videos
 *     - ExtractionConfig.tsx - Step 3: Configure extraction
 *     - RunExtraction.tsx - Step 4: Review and run
 *     - JobMonitor.tsx - Job monitoring panel
 *   - hooks/
 *     - useExtractionWizard.ts - Wizard state management
 *     - useJobMonitoring.ts - Job polling and state
 *   - types.ts - TypeScript interfaces
 */

export { ExtractPage as Extract } from '@/features/extraction'
