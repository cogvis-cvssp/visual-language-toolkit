/**
 * Vitest Configuration for SLTK Frontend
 *
 * This configuration sets up the test environment for React component testing.
 * It uses jsdom to simulate a browser environment and integrates with
 * @testing-library/react for component testing.
 *
 * To install dependencies:
 * npm install -D vitest @testing-library/react @testing-library/jest-dom @testing-library/user-event jsdom @vitest/coverage-v8
 *
 * To run tests:
 * npm run test        - Run in watch mode
 * npm run test:run    - Run once
 * npm run test:ui     - Run with UI
 * npm run test:coverage - Run with coverage report
 */

import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import path from 'path'

export default defineConfig({
  plugins: [react()],
  test: {
    // Use jsdom to simulate browser environment
    environment: 'jsdom',

    // Enable global test utilities (describe, it, expect, vi)
    globals: true,

    // Setup files run before each test file
    setupFiles: ['./src/test/setup.ts'],

    // Test file patterns
    include: [
      'src/**/*.{test,spec}.{ts,tsx}',
      'src/**/__tests__/**/*.{ts,tsx}',
    ],

    // Files to exclude from testing
    exclude: [
      'node_modules/**',
      'dist/**',
      'src/test/fixtures/**',
      '**/*.d.ts',
    ],

    // Coverage configuration
    coverage: {
      provider: 'v8',
      reporter: ['text', 'json', 'html', 'lcov'],
      reportsDirectory: './coverage',
      include: [
        'src/components/segmenter/**/*',
        'src/components/Timeline.tsx',
        'src/hooks/useSegments.ts',
      ],
      exclude: [
        'src/**/*.test.{ts,tsx}',
        'src/**/*.spec.{ts,tsx}',
        'src/**/__tests__/**',
        'src/test/**',
        '**/*.d.ts',
        '**/types.ts',
      ],
      // Minimum coverage thresholds
      thresholds: {
        lines: 80,
        branches: 75,
        functions: 85,
        statements: 80,
      },
    },

    // Test timeout (milliseconds)
    testTimeout: 10000,

    // Hook timeout
    hookTimeout: 10000,

    // Number of tests to run in parallel
    pool: 'threads',
    poolOptions: {
      threads: {
        singleThread: false,
        isolate: true,
      },
    },

    // Reporter configuration
    reporters: ['default', 'html'],

    // Output directory for test reports
    outputFile: {
      html: './test-reports/index.html',
    },

    // Watch mode configuration
    watch: true,
    watchExclude: ['node_modules/**', 'dist/**'],

    // Fail if no tests found
    passWithNoTests: false,

    // Restore mocks between tests
    restoreMocks: true,
    clearMocks: true,
    mockReset: true,

    // Snapshot configuration
    snapshotFormat: {
      printBasicPrototype: false,
    },

    // Type checking (optional - requires additional setup)
    // typecheck: {
    //   checker: 'tsc',
    //   include: ['src/**/*.{test,spec}.{ts,tsx}'],
    // },

    // Dependencies to inline (needed for some ESM packages)
    deps: {
      optimizer: {
        web: {
          include: ['@tanstack/react-query'],
        },
      },
    },
  },

  // Path resolution (must match vite.config.ts and tsconfig.json)
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
})
