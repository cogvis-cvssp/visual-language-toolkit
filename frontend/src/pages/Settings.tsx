import { useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  Cpu,
  HardDrive,
  Palette,
  Info,
  Globe,
  CheckCircle,
  XCircle,
  Loader2,
  RotateCcw,
  Moon,
  Sun,
  ExternalLink,
  Settings2,
  Zap,
  Database,
  ChevronRight,
  Monitor,
  Server,
  Terminal,
  Trash2,
  Brain,
  Eye,
  EyeOff,
  Save,
} from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { Tooltip } from '@/components/ui/Tooltip'
import { Switch } from '@/components/ui/Switch'
import { useAppStore } from '@/stores/appStore'
import { useWorkspaceStore } from '@/stores/workspaceStore'
import { cn } from '@/lib/utils'
import * as api from '@/api'

// Version info
const APP_VERSION = '0.1.0'
const GITHUB_URL = '#'
const DOCS_URL = '#'

// Settings sections
type SettingsSection = 'ai' | 'api' | 'compute' | 'appearance' | 'storage' | 'about'

interface SectionConfig {
  id: SettingsSection
  label: string
  icon: React.ComponentType<{ className?: string }>
  description: string
}

const SECTIONS: SectionConfig[] = [
  { id: 'ai', label: 'AI', icon: Brain, description: 'LLM provider and API keys' },
  { id: 'api', label: 'API', icon: Globe, description: 'Backend connection settings' },
  { id: 'compute', label: 'COMPUTE', icon: Cpu, description: 'GPU and processing options' },
  { id: 'appearance', label: 'UI', icon: Palette, description: 'Theme and display preferences' },
  { id: 'storage', label: 'STORAGE', icon: HardDrive, description: 'Cache and data management' },
  { id: 'about', label: 'ABOUT', icon: Info, description: 'Version and documentation' },
]

export function Settings() {
  const {
    theme,
    setTheme,
    addNotification,
    clearRecentItems,
    dataSource,
  } = useAppStore()

  const queryClient = useQueryClient()

  // Active section
  const [activeSection, setActiveSection] = useState<SettingsSection>('ai')

  // Local state for form inputs
  const [apiUrl, setApiUrl] = useState('/api')
  const [batchSize, setBatchSize] = useState(32)
  const [defaultDevice, setDefaultDevice] = useState('cuda:0')
  const [compressOutput, setCompressOutput] = useState(true)
  const [autoDetectFeatures, setAutoDetectFeatures] = useState(true)
  const [cacheDir, setCacheDir] = useState('~/.cache/vltk')
  const [maxCacheSize, setMaxCacheSize] = useState(10)

  // AI settings
  const [aiProvider, setAiProvider] = useState<'openai' | 'anthropic'>('openai')
  const [openaiKey, setOpenaiKey] = useState('')
  const [maskedOpenaiKey, setMaskedOpenaiKey] = useState('')
  const [openaiModel, setOpenaiModel] = useState('gpt-4o')
  const [anthropicKey, setAnthropicKey] = useState('')
  const [maskedAnthropicKey, setMaskedAnthropicKey] = useState('')
  const [anthropicModel, setAnthropicModel] = useState('claude-sonnet-4-5-20250929')
  const [showKey, setShowKey] = useState(false)
  const [aiSaving, setAiSaving] = useState(false)
  const [aiLoaded, setAiLoaded] = useState(false)

  // Load AI settings from backend on mount
  const { data: savedSettings } = useQuery({
    queryKey: ['user-settings'],
    queryFn: api.getUserSettings,
    staleTime: 60000,
  })

  // Populate AI fields when settings load (keys are already masked by backend)
  if (savedSettings && !aiLoaded) {
    if (savedSettings.ai_provider) setAiProvider(savedSettings.ai_provider as 'openai' | 'anthropic')
    if (savedSettings.openai_api_key) setMaskedOpenaiKey(savedSettings.openai_api_key)
    if (savedSettings.openai_model) setOpenaiModel(savedSettings.openai_model)
    if (savedSettings.anthropic_api_key) setMaskedAnthropicKey(savedSettings.anthropic_api_key)
    if (savedSettings.anthropic_model) setAnthropicModel(savedSettings.anthropic_model)
    setAiLoaded(true)
  }

  const handleSaveAi = async () => {
    setAiSaving(true)
    try {
      const current = savedSettings || {} as api.UserSettings
      // Only send the real key if the user typed a new one;
      // otherwise send the masked value so backend preserves existing key
      const openaiKeyToSend = openaiKey || maskedOpenaiKey || null
      const anthropicKeyToSend = anthropicKey || maskedAnthropicKey || null
      await api.saveUserSettings({
        ...current,
        ai_provider: aiProvider,
        openai_api_key: openaiKeyToSend,
        openai_model: openaiModel,
        anthropic_api_key: anthropicKeyToSend,
        anthropic_model: anthropicModel,
      } as api.UserSettings)
      addNotification('success', 'AI settings saved')
      // Clear typed keys and refresh masked versions from backend
      setOpenaiKey('')
      setAnthropicKey('')
      setAiLoaded(false)
      queryClient.invalidateQueries({ queryKey: ['user-settings'] })
    } catch {
      addNotification('error', 'Failed to save AI settings')
    } finally {
      setAiSaving(false)
    }
  }

  // Accessibility settings
  const [highContrastSegments, setHighContrastSegments] = useState(
    () => localStorage.getItem('vltk-high-contrast-segments') === 'true'
  )
  const [reducedMotion, setReducedMotion] = useState(
    () => localStorage.getItem('vltk-reduced-motion') === 'true'
  )

  // API health check
  const {
    data: apiHealth,
    isLoading: healthLoading,
    isError: hasHealthError,
    refetch: testConnection,
  } = useQuery({
    queryKey: ['api-health-settings'],
    queryFn: api.healthCheck,
    retry: false,
    enabled: false, // Only run manually
  })

  // API info
  const { data: apiInfo } = useQuery({
    queryKey: ['api-info'],
    queryFn: api.getApiInfo,
    retry: 1,
  })

  // Clear workspace handler — calls backend to delete all workspaces + corpus DBs
  const handleClearWorkspace = async () => {
    await useWorkspaceStore.getState().clearWorkspace()
    clearRecentItems()
    queryClient.removeQueries()
    addNotification('success', 'Workspace cleared')
  }

  const [testingConnection, setTestingConnection] = useState(false)

  const handleTestConnection = async () => {
    setTestingConnection(true)
    try {
      await testConnection()
      addNotification('success', 'API connection successful!')
    } catch {
      addNotification('error', 'Failed to connect to API')
    } finally {
      setTestingConnection(false)
    }
  }

  // Toggle replaced with shared Switch component (see components/ui/Switch.tsx)

  // Connection status indicator
  const connectionStatus = hasHealthError ? 'error' : apiHealth ? 'connected' : 'unknown'
  const backendVersion = (apiInfo as { version?: string } | undefined)?.version || 'unknown'

  // Render section content
  const renderSection = () => {
    switch (activeSection) {
      case 'ai':
        return (
          <div className="space-y-4">
            {/* Provider selector */}
            <div>
              <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                PROVIDER
              </label>
              <div className="flex gap-1">
                <button
                  onClick={() => setAiProvider('openai')}
                  className={cn(
                    'flex-1 py-2 font-mono text-xs transition-colors',
                    aiProvider === 'openai'
                      ? 'bg-primary text-primary-foreground'
                      : 'bg-muted hover:bg-muted/80'
                  )}
                >
                  OpenAI
                </button>
                <button
                  onClick={() => setAiProvider('anthropic')}
                  className={cn(
                    'flex-1 py-2 font-mono text-xs transition-colors',
                    aiProvider === 'anthropic'
                      ? 'bg-primary text-primary-foreground'
                      : 'bg-muted hover:bg-muted/80'
                  )}
                >
                  Anthropic
                </button>
              </div>
            </div>

            {aiProvider === 'openai' ? (
              <>
                {/* OpenAI Key */}
                <div>
                  <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                    OPENAI_API_KEY
                  </label>
                  <div className="flex gap-2">
                    <div className="relative flex-1">
                      <Input
                        type={showKey ? 'text' : 'password'}
                        value={openaiKey}
                        onChange={(e) => setOpenaiKey(e.target.value)}
                        placeholder={maskedOpenaiKey || 'sk-...'}
                        className="font-mono text-xs pr-10"
                      />
                      <button
                        type="button"
                        onClick={() => setShowKey(!showKey)}
                        className="absolute right-2 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
                      >
                        {showKey ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                      </button>
                    </div>
                  </div>
                  {maskedOpenaiKey && !openaiKey && (
                    <p className="text-[10px] text-muted-foreground mt-1 font-mono">
                      Saved: {maskedOpenaiKey}
                    </p>
                  )}
                  {openaiKey && (
                    <p className="text-[10px] text-primary mt-1 font-mono">
                      New key will be saved
                    </p>
                  )}
                </div>

                {/* OpenAI Model */}
                <div>
                  <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                    MODEL
                  </label>
                  <select
                    className="w-full h-8 bg-muted border-0 px-2 font-mono text-xs focus:outline-none focus:ring-1 focus:ring-primary"
                    value={openaiModel}
                    onChange={(e) => setOpenaiModel(e.target.value)}
                  >
                    <option value="gpt-4o">gpt-4o</option>
                    <option value="gpt-4o-mini">gpt-4o-mini</option>
                    <option value="gpt-4-turbo">gpt-4-turbo</option>
                    <option value="gpt-4.1">gpt-4.1</option>
                    <option value="gpt-4.1-mini">gpt-4.1-mini</option>
                    <option value="gpt-4.1-nano">gpt-4.1-nano</option>
                  </select>
                </div>
              </>
            ) : (
              <>
                {/* Anthropic Key */}
                <div>
                  <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                    ANTHROPIC_API_KEY
                  </label>
                  <div className="flex gap-2">
                    <div className="relative flex-1">
                      <Input
                        type={showKey ? 'text' : 'password'}
                        value={anthropicKey}
                        onChange={(e) => setAnthropicKey(e.target.value)}
                        placeholder={maskedAnthropicKey || 'sk-ant-...'}
                        className="font-mono text-xs pr-10"
                      />
                      <button
                        type="button"
                        onClick={() => setShowKey(!showKey)}
                        className="absolute right-2 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
                      >
                        {showKey ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                      </button>
                    </div>
                  </div>
                  {maskedAnthropicKey && !anthropicKey && (
                    <p className="text-[10px] text-muted-foreground mt-1 font-mono">
                      Saved: {maskedAnthropicKey}
                    </p>
                  )}
                  {anthropicKey && (
                    <p className="text-[10px] text-primary mt-1 font-mono">
                      New key will be saved
                    </p>
                  )}
                </div>

                {/* Anthropic Model */}
                <div>
                  <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                    MODEL
                  </label>
                  <select
                    className="w-full h-8 bg-muted border-0 px-2 font-mono text-xs focus:outline-none focus:ring-1 focus:ring-primary"
                    value={anthropicModel}
                    onChange={(e) => setAnthropicModel(e.target.value)}
                  >
                    <option value="claude-sonnet-4-5-20250929">Claude Sonnet 4.5</option>
                    <option value="claude-haiku-4-5-20251001">Claude Haiku 4.5</option>
                    <option value="claude-opus-4-6">Claude Opus 4.6</option>
                  </select>
                </div>
              </>
            )}

            {/* Save */}
            <Button
              variant="default"
              size="sm"
              onClick={handleSaveAi}
              disabled={aiSaving}
              className="font-mono text-xs"
            >
              {aiSaving ? (
                <Loader2 className="w-3 h-3 animate-spin mr-1" />
              ) : (
                <Save className="w-3 h-3 mr-1" />
              )}
              Save
            </Button>

            {/* Info */}
            <div className="technical-panel p-3">
              <p className="text-[10px] text-muted-foreground leading-relaxed">
                Your API key is stored locally at <code className="font-mono">~/.vltk/settings.json</code>.
                It is sent only to {aiProvider === 'anthropic' ? "Anthropic's" : "OpenAI's"} API and never to any other server.
                {aiProvider === 'openai' ? (
                  <> Get a key at <a href="https://platform.openai.com/api-keys" target="_blank" rel="noopener noreferrer" className="text-primary hover:underline">platform.openai.com</a>.</>
                ) : (
                  <> Get a key at <a href="https://console.anthropic.com/settings/keys" target="_blank" rel="noopener noreferrer" className="text-primary hover:underline">console.anthropic.com</a>.</>
                )}
              </p>
            </div>
          </div>
        )

      case 'api':
        return (
          <div className="space-y-4">
            {/* API URL */}
            <div>
              <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                API_URL
              </label>
              <div className="flex gap-2">
                <Input
                  value={apiUrl}
                  onChange={(e) => setApiUrl(e.target.value)}
                  placeholder="http://localhost:8000/api"
                  className="flex-1 font-mono text-xs"
                />
                <Tooltip content="Test API connection">
                  <Button
                    variant="tool"
                    size="sm"
                    onClick={handleTestConnection}
                    disabled={testingConnection || healthLoading}
                  >
                    {testingConnection || healthLoading ? (
                      <Loader2 className="w-3 h-3 animate-spin" />
                    ) : (
                      <>
                        <Zap className="w-3 h-3 mr-1" />
                        TEST
                      </>
                    )}
                  </Button>
                </Tooltip>
              </div>
            </div>

            {/* Connection Status */}
            <div className="technical-panel p-3">
              <div className="flex items-center gap-3">
                {connectionStatus === 'error' && (
                  <div className="w-8 h-8 bg-red-500/10 flex items-center justify-center">
                    <XCircle className="w-4 h-4 text-red-500" />
                  </div>
                )}
                {connectionStatus === 'connected' && (
                  <div className="w-8 h-8 bg-green-500/10 flex items-center justify-center">
                    <CheckCircle className="w-4 h-4 text-green-500" />
                  </div>
                )}
                {connectionStatus === 'unknown' && (
                  <div className="w-8 h-8 bg-muted flex items-center justify-center">
                    <Server className="w-4 h-4 text-muted-foreground" />
                  </div>
                )}
                <div>
                  {connectionStatus === 'error' && (
                    <>
                      <p className="text-xs text-red-500">Connection failed</p>
                      <p className="text-[10px] text-muted-foreground">
                        Backend unreachable at {apiUrl}
                      </p>
                    </>
                  )}
                  {connectionStatus === 'connected' && apiHealth && (
                    <>
                      <p className="text-xs text-green-500">Connected</p>
                      <p className="text-[10px] text-muted-foreground">
                        Last: {new Date(apiHealth.timestamp).toLocaleTimeString()}
                      </p>
                    </>
                  )}
                  {connectionStatus === 'unknown' && (
                    <>
                      <p className="text-xs">Not tested</p>
                      <p className="text-[10px] text-muted-foreground">
                        Click TEST to verify connection
                      </p>
                    </>
                  )}
                </div>
              </div>
            </div>

            {/* API Info */}
            {backendVersion !== 'unknown' && (
              <div className="space-y-1">
                <div className="flex justify-between items-center py-2 border-b border-border/50">
                  <span className="text-[10px] text-muted-foreground">Backend version</span>
                  <span className="font-mono text-xs">{backendVersion}</span>
                </div>
              </div>
            )}
          </div>
        )

      case 'compute':
        return (
          <div className="space-y-4">
            <div>
              <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                DEFAULT_DEVICE
              </label>
              <select
                className="w-full h-8 bg-muted border-0 px-2 font-mono text-xs focus:outline-none focus:ring-1 focus:ring-primary"
                value={defaultDevice}
                onChange={(e) => setDefaultDevice(e.target.value)}
              >
                <option value="cuda:0">cuda:0</option>
                <option value="cuda:1">cuda:1</option>
                <option value="cpu">cpu</option>
                <option value="auto">auto</option>
              </select>
            </div>

            <div>
              <label className="text-[10px] font-mono text-muted-foreground block mb-1">
                BATCH_SIZE
              </label>
              <Input
                type="number"
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                min={1}
                max={256}
                className="font-mono text-xs"
              />
              <p className="text-[10px] text-muted-foreground mt-1">
                Larger values = faster processing, more VRAM
              </p>
            </div>

            <Switch
              checked={compressOutput}
              onCheckedChange={setCompressOutput}
              label="COMPRESS_OUTPUT"
              description="Use LZ4 compression for H5 files"
            />

            <Switch
              checked={autoDetectFeatures}
              onCheckedChange={setAutoDetectFeatures}
              label="AUTO_DETECT"
              description="Scan for existing features on load"
            />
          </div>
        )

      case 'appearance':
        return (
          <div className="space-y-4">
            <div>
              <label className="text-[10px] font-mono text-muted-foreground block mb-2">
                THEME
              </label>
              <div className="flex gap-1">
                <button
                  onClick={() => setTheme('light')}
                  className={cn(
                    'flex-1 py-2 font-mono text-xs transition-colors flex items-center justify-center gap-2',
                    theme === 'light'
                      ? 'bg-primary text-primary-foreground'
                      : 'bg-muted hover:bg-muted/80'
                  )}
                >
                  <Sun className="w-3 h-3" />
                  LIGHT
                </button>
                <button
                  onClick={() => setTheme('dark')}
                  className={cn(
                    'flex-1 py-2 font-mono text-xs transition-colors flex items-center justify-center gap-2',
                    theme === 'dark'
                      ? 'bg-primary text-primary-foreground'
                      : 'bg-muted hover:bg-muted/80'
                  )}
                >
                  <Moon className="w-3 h-3" />
                  DARK
                </button>
              </div>
            </div>

            {/* Accessibility */}
            <div className="border-t border-border/50 pt-4">
              <label className="text-[10px] font-mono text-muted-foreground block mb-2">
                ACCESSIBILITY
              </label>
              <div className="space-y-3">
                <Switch
                  checked={highContrastSegments}
                  onCheckedChange={(checked) => {
                    setHighContrastSegments(checked)
                    localStorage.setItem('vltk-high-contrast-segments', String(checked))
                    document.documentElement.classList.toggle('high-contrast-segments', checked)
                  }}
                  label="HIGH_CONTRAST_SEGMENTS"
                  description="Add hatching patterns to AI segments for color-independent distinction"
                />
                <Switch
                  checked={reducedMotion}
                  onCheckedChange={(checked) => {
                    setReducedMotion(checked)
                    localStorage.setItem('vltk-reduced-motion', String(checked))
                    document.documentElement.classList.toggle('reduce-motion', checked)
                  }}
                  label="REDUCE_MOTION"
                  description="Minimize animations and transitions throughout the UI"
                />
              </div>
            </div>

            <div className="technical-panel p-3">
              <div className="flex items-center gap-2 mb-2">
                <Monitor className="w-3 h-3" />
                <span className="text-xs">Display info</span>
              </div>
              <div className="space-y-1 text-[10px] font-mono text-muted-foreground">
                <p>Resolution: {window.innerWidth}x{window.innerHeight}</p>
                <p>Pixel Ratio: {window.devicePixelRatio}x</p>
                <p>Color Scheme: {theme}</p>
              </div>
            </div>
          </div>
        )

      case 'storage':
        return (
          <div className="space-y-4">
            <div>
              <label className="text-[10px] text-muted-foreground block mb-1">
                Cache directory
              </label>
              <Input
                value={cacheDir}
                onChange={(e) => setCacheDir(e.target.value)}
                placeholder="~/.cache/vltk"
                className="font-mono text-xs"
              />
            </div>

            <div>
              <label className="text-[10px] text-muted-foreground block mb-1">
                Max cache size (GB)
              </label>
              <Input
                type="number"
                value={maxCacheSize}
                onChange={(e) => setMaxCacheSize(Number(e.target.value))}
                className="font-mono text-xs"
              />
              <p className="text-[10px] text-muted-foreground mt-1">0 = unlimited</p>
            </div>

            <div className="technical-panel p-3">
              <div className="flex items-center gap-2 mb-2">
                <Database className="w-3 h-3" />
                <span className="text-xs">Storage status</span>
              </div>
              <div className="space-y-1 text-[10px] font-mono text-muted-foreground">
                <p>LocalStorage: {(localStorage.length * 2 / 1024).toFixed(1)}KB used</p>
                <p>IndexedDB: checking...</p>
              </div>
            </div>

            <div className="space-y-2 pt-2 border-t border-border/50">
              <p className="text-[10px] text-muted-foreground mb-2">Clear options</p>

              {/* Clear Browser Cache */}
              <Button
                variant="outline"
                size="sm"
                className="font-mono text-xs w-full justify-start"
                onClick={() => {
                  localStorage.clear()
                  sessionStorage.clear()
                  window.location.reload()
                }}
              >
                <RotateCcw className="w-3 h-3 mr-2" />
                Clear browser cache
              </Button>

              {/* Clear Workspace */}
              <Button
                variant="outline"
                size="sm"
                className="font-mono text-xs w-full justify-start"
                onClick={handleClearWorkspace}
                disabled={dataSource.type === 'none'}
              >
                <Trash2 className="w-3 h-3 mr-2" />
                Clear workspace
                {dataSource.type !== 'none' && (
                  <span className="ml-auto text-muted-foreground">
                    ({dataSource.videos.length} videos)
                  </span>
                )}
              </Button>

              {/* Full Reset */}
              <Button
                variant="outline"
                size="sm"
                className="font-mono text-xs w-full justify-start text-red-600 hover:text-red-700 hover:border-red-500"
                onClick={async () => {
                  if (window.confirm('Clear ALL data? This will remove workspace and browser cache.')) {
                    await useWorkspaceStore.getState().clearWorkspace()
                    clearRecentItems()
                    localStorage.clear()
                    sessionStorage.clear()
                    queryClient.removeQueries()
                    setTimeout(() => window.location.reload(), 500)
                  }
                }}
              >
                <Trash2 className="w-3 h-3 mr-2" />
                Full reset
              </Button>
            </div>
          </div>
        )

      case 'about':
        return (
          <div className="space-y-4">
            {/* Version info table */}
            <div className="data-table">
              <table className="w-full">
                <tbody>
                  <tr>
                    <td className="text-muted-foreground">Frontend</td>
                    <td className="text-right">{APP_VERSION}</td>
                  </tr>
                  <tr>
                    <td className="text-muted-foreground">Backend</td>
                    <td className="text-right">
                      {backendVersion}
                    </td>
                  </tr>
                  <tr>
                    <td className="text-muted-foreground">Status</td>
                    <td className="text-right">
                      {hasHealthError ? (
                        <span className="text-red-500">Offline</span>
                      ) : apiHealth ? (
                        <span className="text-green-500">Online</span>
                      ) : (
                        <span>Unknown</span>
                      )}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            {/* Description */}
            <div className="technical-panel p-3">
              <p className="text-[10px] text-muted-foreground leading-relaxed">
                Visual Language Toolkit (VLTK) - Tools for sign language video processing
                and analysis. Built for researchers and linguists working with sign language
                corpora.
              </p>
            </div>

            {/* Links */}
            <div className="space-y-2">
              <a
                href={GITHUB_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center justify-between p-2 bg-muted hover:bg-muted/80 transition-colors"
              >
                <div className="flex items-center gap-2">
                  <Terminal className="w-4 h-4" />
                  <span className="text-xs">GitHub</span>
                </div>
                <ExternalLink className="w-3 h-3 text-muted-foreground" />
              </a>
              <a
                href={DOCS_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center justify-between p-2 bg-muted hover:bg-muted/80 transition-colors"
              >
                <div className="flex items-center gap-2">
                  <Info className="w-4 h-4" />
                  <span className="text-xs">Documentation</span>
                </div>
                <ExternalLink className="w-3 h-3 text-muted-foreground" />
              </a>
            </div>

            {/* License */}
            <div className="text-[10px] font-mono text-muted-foreground p-2 bg-muted">
              MIT License - Free for academic and commercial use
            </div>
          </div>
        )

      default:
        return null
    }
  }

  return (
    <div className="h-full flex bg-background">
      {/* Left sidebar - Section navigation */}
      <div className="w-56 border-r bg-card/50 flex flex-col">
        <div className="p-4 border-b">
          <div className="flex items-center gap-2">
            <Settings2 className="w-4 h-4 text-primary" />
            <span className="text-sm font-medium">Settings</span>
          </div>
        </div>

        <nav className="flex-1 p-2 space-y-0.5">
          {SECTIONS.map((section) => {
            const Icon = section.icon
            const isActive = activeSection === section.id
            return (
              <button
                key={section.id}
                onClick={() => setActiveSection(section.id)}
                className={cn(
                  'w-full flex items-center gap-2 px-3 py-2 text-left transition-colors',
                  isActive ? 'bg-muted text-foreground' : 'text-muted-foreground hover:bg-muted/50'
                )}
              >
                <Icon className="w-4 h-4" />
                <div className="flex-1 min-w-0">
                  <p className="font-mono text-xs">{section.label}</p>
                  <p className="text-[10px] text-muted-foreground truncate">
                    {section.description}
                  </p>
                </div>
                {isActive && <ChevronRight className="w-3 h-3" />}
              </button>
            )
          })}
        </nav>

        {/* Bottom status */}
        <div className="p-3 border-t text-[10px] font-mono text-muted-foreground">
          <p>v{APP_VERSION}</p>
          <p className={cn(hasHealthError ? 'text-red-500' : apiHealth ? 'text-green-500' : '')}>
            API: {hasHealthError ? 'OFFLINE' : apiHealth ? 'ONLINE' : 'UNKNOWN'}
          </p>
        </div>
      </div>

      {/* Main content area */}
      <div className="flex-1 flex flex-col">
        {/* Section header */}
        <div className="p-4 border-b bg-card/30">
          <div className="flex items-center gap-2">
            {(() => {
              const section = SECTIONS.find((s) => s.id === activeSection)
              if (!section) return null
              const Icon = section.icon
              return (
                <>
                  <Icon className="w-4 h-4 text-primary" />
                  <h2 className="font-mono text-sm font-medium">{section.label}</h2>
                  <span className="text-xs text-muted-foreground">— {section.description}</span>
                </>
              )
            })()}
          </div>
        </div>

        {/* Section content */}
        <div className="flex-1 overflow-auto p-6">
          <Card variant="technical" className="max-w-xl">
            <CardHeader className="py-3 px-4">
              <CardTitle className="text-xs">Configuration</CardTitle>
            </CardHeader>
            <CardContent className="p-4">{renderSection()}</CardContent>
          </Card>
        </div>
      </div>
    </div>
  )
}
