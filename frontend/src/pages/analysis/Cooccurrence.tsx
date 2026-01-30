import { useState, useMemo } from 'react'
import { useSearchParams, Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Grid3X3,
  Database,
  Loader2,
  ArrowLeft,
  Download,
  Filter,
  Search,
} from 'lucide-react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/Tabs'
import * as api from '@/api'
import { useCooccurrenceMatrix, useCooccurrence } from '@/hooks/useLinguistic'

export function CooccurrenceAnalysis() {
  const [searchParams] = useSearchParams()
  const [selectedDataset, setSelectedDataset] = useState<string | null>(
    searchParams.get('dataset')
  )
  const [topN, setTopN] = useState(30)
  const [windowSize, setWindowSize] = useState(2)
  const [targetGloss, setTargetGloss] = useState('')
  const [searchedGloss, setSearchedGloss] = useState('')
  const [filterGloss, setFilterGloss] = useState('')
  const [activeTab, setActiveTab] = useState('matrix')

  // Fetch available datasets from API
  const { data: datasets, isLoading: isLoadingDatasets } = useQuery({
    queryKey: ['datasets-list'],
    queryFn: api.listDatasets,
  })

  // Fetch co-occurrence matrix data (for matrix visualization)
  const {
    data: matrixData,
    isLoading: isLoadingMatrix,
    isError: isMatrixError,
    error: matrixError
  } = useCooccurrenceMatrix(selectedDataset, topN, windowSize)

  // Fetch co-occurrence data for specific target gloss (for search)
  const {
    data: searchData,
    isLoading: isLoadingSearch,
    isError: isSearchError,
    error: searchError,
  } = useCooccurrence(selectedDataset, searchedGloss, windowSize, 2)

  // Handle gloss search
  const handleSearch = () => {
    if (targetGloss.trim()) {
      setSearchedGloss(targetGloss.trim())
      setActiveTab('search')
    }
  }

  // Filter search results
  const filteredSearchData = useMemo(() => {
    if (!searchData?.cooccurrences) return []
    let pairs = [...searchData.cooccurrences]

    if (filterGloss) {
      const filter = filterGloss.toLowerCase()
      pairs = pairs.filter((p) => p.gloss2.toLowerCase().includes(filter))
    }

    return pairs.sort((a, b) => b.count - a.count)
  }, [searchData?.cooccurrences, filterGloss])

  // Get PMI color
  const getCellColor = (value: number, maxValue: number) => {
    if (value === 0) return 'bg-gray-100 dark:bg-gray-800'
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
    a.download = `cooccurrence_matrix_${selectedDataset}.csv`
    a.click()
    URL.revokeObjectURL(url)
  }

  // Export search results to CSV
  const exportSearchToCSV = () => {
    if (!searchData?.cooccurrences) return

    const csv = [
      ['Target', 'Collocate', 'Count'].join(','),
      ...searchData.cooccurrences.map((entry) =>
        [searchedGloss, entry.gloss2, entry.count].join(',')
      ),
    ].join('\n')

    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `cooccurrence_${selectedDataset}_${searchedGloss}.csv`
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
            </h1>
            <p className="text-muted-foreground mt-2">
              Discover gloss co-occurrence patterns and collocations
            </p>
          </div>
          {selectedDataset && (
            <Button
              onClick={activeTab === 'search' && searchData ? exportSearchToCSV : exportMatrixToCSV}
              variant="outline"
              disabled={activeTab === 'matrix' ? !matrixData : !searchData}
            >
              <Download className="w-4 h-4 mr-2" />
              Export CSV
            </Button>
          )}
        </div>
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
                    setSearchedGloss('')
                    setTargetGloss('')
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

      {/* Controls */}
      {selectedDataset && (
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
                      className="w-full pl-10 pr-4 py-2 border rounded-md text-sm"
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
                    max="50"
                    value={topN}
                    onChange={(e) => setTopN(parseInt(e.target.value))}
                    className="w-full h-2 bg-muted rounded-lg appearance-none cursor-pointer"
                  />
                  <div className="flex justify-between text-xs text-muted-foreground mt-1">
                    <span>10</span>
                    <span>30</span>
                    <span>50</span>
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
                    className="w-full h-2 bg-muted rounded-lg appearance-none cursor-pointer"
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
      {selectedDataset ? (
        <Tabs value={activeTab} onValueChange={setActiveTab}>
          <TabsList>
            <TabsTrigger value="matrix">Co-occurrence Matrix</TabsTrigger>
            <TabsTrigger value="search" disabled={!searchedGloss}>
              Search Results {searchedGloss && `(${searchedGloss})`}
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
                          <div className="w-28 flex-shrink-0" />
                          {matrixData.glosses.map((gloss) => (
                            <div
                              key={gloss}
                              className="w-8 h-28 flex items-end justify-center pb-1"
                            >
                              <span
                                className="text-[10px] font-mono transform -rotate-60 origin-bottom-left whitespace-nowrap truncate max-w-[100px]"
                                title={gloss}
                              >
                                {gloss}
                              </span>
                            </div>
                          ))}
                        </div>

                        {/* Rows */}
                        {matrixData.matrix.map((row, i) => (
                          <div key={i} className="flex">
                            <div className="w-28 flex-shrink-0 flex items-center justify-end pr-2">
                              <span
                                className="text-[10px] font-mono truncate"
                                title={matrixData.glosses[i]}
                              >
                                {matrixData.glosses[i]}
                              </span>
                            </div>
                            {row.map((value, j) => (
                              <div
                                key={j}
                                className={`w-8 h-8 flex items-center justify-center text-[9px] ${getCellColor(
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
                          <div className="w-6 h-4 bg-gray-100 dark:bg-gray-800 rounded border" />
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
            ) : searchData ? (
              <div className="space-y-6">
                {/* Stats */}
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  <Card>
                    <CardContent className="pt-4">
                      <p className="text-2xl font-bold">{searchData.total_occurrences}</p>
                      <p className="text-xs text-muted-foreground">
                        Occurrences of "{searchedGloss}"
                      </p>
                    </CardContent>
                  </Card>
                  <Card>
                    <CardContent className="pt-4">
                      <p className="text-2xl font-bold">{searchData.total_pairs}</p>
                      <p className="text-xs text-muted-foreground">Unique Collocates</p>
                    </CardContent>
                  </Card>
                  <Card>
                    <CardContent className="pt-4">
                      <p className="text-2xl font-bold">
                        {Object.keys(searchData.left_collocates || {}).length}
                      </p>
                      <p className="text-xs text-muted-foreground">Left Collocates</p>
                    </CardContent>
                  </Card>
                  <Card>
                    <CardContent className="pt-4">
                      <p className="text-2xl font-bold">
                        {Object.keys(searchData.right_collocates || {}).length}
                      </p>
                      <p className="text-xs text-muted-foreground">Right Collocates</p>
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
                          className="pl-10 pr-4 py-2 border rounded-md text-sm w-64"
                        />
                      </div>
                    </div>
                  </CardHeader>
                  <CardContent>
                    <div className="border rounded-lg overflow-hidden">
                      {/* Header */}
                      <div className="grid grid-cols-12 gap-4 p-3 bg-muted font-medium text-sm">
                        <div className="col-span-1">#</div>
                        <div className="col-span-6">Collocate</div>
                        <div className="col-span-3 text-right">Count</div>
                        <div className="col-span-2 text-right">Position</div>
                      </div>

                      {/* Rows */}
                      <div className="max-h-[500px] overflow-auto">
                        {filteredSearchData.length > 0 ? (
                          filteredSearchData.map((entry, index) => {
                            const leftCount = searchData.left_collocates?.[entry.gloss2] || 0
                            const rightCount = searchData.right_collocates?.[entry.gloss2] || 0
                            return (
                              <div
                                key={index}
                                className="grid grid-cols-12 gap-4 p-3 border-t text-sm hover:bg-muted/50"
                              >
                                <div className="col-span-1 text-muted-foreground">
                                  {index + 1}
                                </div>
                                <div className="col-span-6">
                                  <span className="px-2 py-0.5 bg-primary/10 text-primary rounded">
                                    {entry.gloss2}
                                  </span>
                                </div>
                                <div className="col-span-3 text-right font-mono">
                                  {entry.count.toLocaleString()}
                                </div>
                                <div className="col-span-2 text-right text-xs">
                                  {leftCount > 0 && (
                                    <span className="text-blue-600 mr-2">← {leftCount}</span>
                                  )}
                                  {rightCount > 0 && (
                                    <span className="text-green-600">{rightCount} →</span>
                                  )}
                                </div>
                              </div>
                            )
                          })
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
        </Tabs>
      ) : (
        <Card className="h-64 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <Database className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>Select a dataset above to analyze collocations</p>
          </div>
        </Card>
      )}
    </div>
  )
}

export default CooccurrenceAnalysis
