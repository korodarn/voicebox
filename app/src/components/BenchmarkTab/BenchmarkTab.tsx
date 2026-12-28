import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertTriangle, Download, Loader2, Play, Plus, Trash2 } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { isProfileCompatibleWithEngine } from '@/components/Generation/EngineModelSelector';
import { InstructHelpButton } from '@/components/Generation/InstructHelpModal';
import { INSTRUCT_ENGINES } from '@/lib/constants/engines';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { Textarea } from '@/components/ui/textarea';
import { apiClient } from '@/lib/api/client';
import type { BenchmarkModelTarget, BenchmarkRunResponse } from '@/lib/api/types';
import type { LanguageCode } from '@/lib/constants/languages';
import { useProfiles } from '@/lib/hooks/useProfiles';
import { cn } from '@/lib/utils/cn';

interface MatrixOption {
  id: string;
  label: string;
  target: BenchmarkModelTarget;
}

const MATRIX_OPTIONS: MatrixOption[] = [
  { id: 'qwen:1.7B', label: 'Qwen3-TTS 1.7B', target: { engine: 'qwen', model_size: '1.7B' } },
  { id: 'qwen:0.6B', label: 'Qwen3-TTS 0.6B', target: { engine: 'qwen', model_size: '0.6B' } },
  { id: 'luxtts', label: 'LuxTTS', target: { engine: 'luxtts' } },
  { id: 'velvet:small', label: 'VelvetVoice Small', target: { engine: 'velvet', model_size: 'small' } },
  { id: 'velvet:mini', label: 'VelvetVoice Mini', target: { engine: 'velvet', model_size: 'mini' } },
  { id: 'zonos3:mini', label: 'ZONOS3-Mini (GPU)', target: { engine: 'zonos3', model_size: 'mini' } },
  { id: 'zonos3:mini-cpu', label: 'ZONOS3-Mini (CPU)', target: { engine: 'zonos3', model_size: 'mini-cpu' } },
  { id: 'pocket_tts', label: 'Pocket TTS (CPU)', target: { engine: 'pocket_tts' } },
  { id: 'gpt_sovits', label: 'GPT-SoVITS (api_v2)', target: { engine: 'gpt_sovits' } },
  { id: 'breeze:eager', label: 'Breeze TTS 2 (Eager)', target: { engine: 'breeze', model_size: 'eager' } },
  { id: 'breeze:fast', label: 'Breeze TTS 2 (Fast)', target: { engine: 'breeze', model_size: 'fast' } },
  { id: 'chatterbox', label: 'Chatterbox', target: { engine: 'chatterbox' } },
  { id: 'chatterbox_turbo', label: 'Chatterbox Turbo', target: { engine: 'chatterbox_turbo' } },
  { id: 'tada:1B', label: 'TADA 1B', target: { engine: 'tada', model_size: '1B' } },
  { id: 'tada:3B', label: 'TADA 3B', target: { engine: 'tada', model_size: '3B' } },
  { id: 'omnivoice', label: 'OmniVoice', target: { engine: 'omnivoice' } },
  { id: 'kokoro:default', label: 'Kokoro 82M (GPU)', target: { engine: 'kokoro', model_size: 'default' } },
  { id: 'kokoro:cpu', label: 'Kokoro 82M (CPU)', target: { engine: 'kokoro', model_size: 'cpu' } },
  { id: 'kokoro:francis-ft', label: 'Kokoro 82M (Francis FT, GPU)', target: { engine: 'kokoro', model_size: 'francis-ft' } },
  { id: 'kokoro:francis-ft-cpu', label: 'Kokoro 82M (Francis FT, CPU)', target: { engine: 'kokoro', model_size: 'francis-ft-cpu' } },
  { id: 'qwen_custom_voice:1.7B', label: 'Qwen CustomVoice 1.7B', target: { engine: 'qwen_custom_voice', model_size: '1.7B' } },
  { id: 'qwen_custom_voice:0.6B', label: 'Qwen CustomVoice 0.6B', target: { engine: 'qwen_custom_voice', model_size: '0.6B' } },
  { id: 'qwen_custom_voice:0.6B-francis', label: 'Qwen3-TTS 0.6B (Francis FT)', target: { engine: 'qwen_custom_voice', model_size: '0.6B-francis' } },
  { id: 'qwen_voice_design', label: 'Qwen VoiceDesign 1.7B', target: { engine: 'qwen_voice_design' } },
];

type WhisperModelSize = 'base' | 'small' | 'medium' | 'large' | 'turbo';
type BenchmarkMode = 'models' | 'instruct';

const CLONE_AND_INSTRUCT_ENGINES = new Set(['zonos3', 'breeze', 'omnivoice', 'gpt_sovits']);

const DEFAULT_INSTRUCT_ROWS: string[] = [
  '',
  'emotions.happy=3.0, expressive.expressive=4.0',
  'emotions.angry=3.5, mood.arousal=1.5',
  'delivery.whisper=1.5',
];

export function BenchmarkTab() {
  const queryClient = useQueryClient();
  const { data: profiles = [] } = useProfiles();

  const [mode, setMode] = useState<BenchmarkMode>('models');
  const [name, setName] = useState('');
  const [defaultClonedProfileId, setDefaultClonedProfileId] = useState('');
  const [perModelProfiles, setPerModelProfiles] = useState<Record<string, string>>({});
  const [text, setText] = useState(
    'The quick brown fox jumps over the lazy dog while testing voice synthesis latency.',
  );
  const [language, setLanguage] = useState<LanguageCode>('en');
  const [seed, setSeed] = useState('42');
  const [instruct, setInstruct] = useState('');
  const [instructRows, setInstructRows] = useState<string[]>(DEFAULT_INSTRUCT_ROWS);
  const [instructSelectedIds, setInstructSelectedIds] = useState<string[]>(['zonos3:mini']);
  const [warmup, setWarmup] = useState(true);
  const [unloadBetween, setUnloadBetween] = useState(true);
  const [normalize, setNormalize] = useState(true);
  const [verifyWithWhisper, setVerifyWithWhisper] = useState(false);
  const [whisperModel, setWhisperModel] = useState<WhisperModelSize>('turbo');
  const [selectedIds, setSelectedIds] = useState<string[]>([
    'qwen:0.6B',
    'luxtts',
    'velvet:small',
    'breeze:eager',
  ]);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const clonedProfiles = useMemo(
    () => profiles.filter((p) => (p.voice_type || 'cloned') === 'cloned'),
    [profiles],
  );

  useEffect(() => {
    if (!defaultClonedProfileId && clonedProfiles.length > 0) {
      setDefaultClonedProfileId(clonedProfiles[0].id);
    }
  }, [clonedProfiles, defaultClonedProfileId]);

  const activeMatrixOptions = useMemo(
    () =>
      mode === 'instruct'
        ? MATRIX_OPTIONS.filter(
            (opt) =>
              INSTRUCT_ENGINES.has(opt.target.engine) &&
              CLONE_AND_INSTRUCT_ENGINES.has(opt.target.engine),
          )
        : MATRIX_OPTIONS,
    [mode],
  );
  const activeSelectedIds = mode === 'instruct' ? instructSelectedIds : selectedIds;
  const setActiveSelectedIds = mode === 'instruct' ? setInstructSelectedIds : setSelectedIds;
  const activeHelpEngine = useMemo(() => {
    const firstId = activeSelectedIds[0];
    return MATRIX_OPTIONS.find((opt) => opt.id === firstId)?.target.engine ?? 'zonos3';
  }, [activeSelectedIds]);

  const resolvedModelProfiles = useMemo(() => {
    const defaultProfile = profiles.find((p) => p.id === defaultClonedProfileId) ?? null;
    const map: Record<string, string | null> = {};
    for (const opt of MATRIX_OPTIONS) {
      if (!activeSelectedIds.includes(opt.id)) continue;
      const compatible = profiles.filter((p) =>
        isProfileCompatibleWithEngine(p, opt.target.engine),
      );
      const overrideId = perModelProfiles[opt.id];
      if (overrideId && compatible.some((p) => p.id === overrideId)) {
        map[opt.id] = overrideId;
      } else if (defaultProfile && isProfileCompatibleWithEngine(defaultProfile, opt.target.engine)) {
        map[opt.id] = defaultProfile.id;
      } else {
        map[opt.id] = compatible[0]?.id ?? null;
      }
    }
    return map;
  }, [profiles, defaultClonedProfileId, perModelProfiles, activeSelectedIds]);

  const hasMissingProfile = activeSelectedIds.some((id) => !resolvedModelProfiles[id]);

  const { data: runs = [] } = useQuery({
    queryKey: ['benchmarks'],
    queryFn: () => apiClient.listBenchmarks(20, 0),
    refetchInterval: (query) => {
      const list = query.state.data as BenchmarkRunResponse[] | undefined;
      const hasActive = list?.some((r) => r.status === 'queued' || r.status === 'running');
      return hasActive ? 1500 : false;
    },
  });

  useEffect(() => {
    if (!activeRunId && runs.length > 0) {
      setActiveRunId(runs[0].id);
    }
  }, [runs, activeRunId]);

  const { data: activeRun } = useQuery({
    queryKey: ['benchmark', activeRunId],
    queryFn: () => apiClient.getBenchmark(activeRunId!),
    enabled: !!activeRunId,
    refetchInterval: (query) => {
      const run = query.state.data as BenchmarkRunResponse | undefined;
      return run && (run.status === 'queued' || run.status === 'running') ? 1000 : false;
    },
  });

  const createMutation = useMutation({
    mutationFn: () => {
      const selectedOptions = activeMatrixOptions.filter((opt) => activeSelectedIds.includes(opt.id));
      const models =
        mode === 'instruct'
          ? selectedOptions.flatMap((opt) =>
              instructRows.map((rowInstruct) => ({
                ...opt.target,
                profile_id: resolvedModelProfiles[opt.id] ?? undefined,
                instruct: rowInstruct.trim(),
              })),
            )
          : selectedOptions.map((opt) => ({
              ...opt.target,
              profile_id: resolvedModelProfiles[opt.id] ?? undefined,
            }));
      const parsedSeed = seed.trim() ? Number.parseInt(seed.trim(), 10) : undefined;
      return apiClient.createBenchmark({
        name: name.trim() || undefined,
        profile_id: defaultClonedProfileId || undefined,
        text: text.trim(),
        language,
        seed: Number.isFinite(parsedSeed) ? parsedSeed : undefined,
        instruct: mode === 'models' ? instruct.trim() || undefined : undefined,
        normalize,
        warmup,
        unload_between_models: unloadBetween,
        verify_with_whisper: verifyWithWhisper,
        whisper_model: whisperModel,
        models,
      });
    },
    onSuccess: (created) => {
      setErrorMsg(null);
      setActiveRunId(created.id);
      void queryClient.invalidateQueries({ queryKey: ['benchmarks'] });
    },
    onError: (err: Error) => {
      setErrorMsg(err.message);
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (id: string) => apiClient.deleteBenchmark(id),
    onSuccess: (_data, deletedId) => {
      if (activeRunId === deletedId) setActiveRunId(null);
      void queryClient.invalidateQueries({ queryKey: ['benchmarks'] });
    },
  });

  const toggleModel = (id: string) => {
    setActiveSelectedIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const measuredGenerations = activeRun?.generations.filter((g) => !g.is_warmup) ?? [];
  const showInstructColumn = measuredGenerations.some((g) => Boolean(g.instruct));

  return (
    <div className="flex flex-col h-full gap-6 pb-8">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">
            {mode === 'instruct' ? 'Instruction Benchmark & Compare' : 'Model Benchmark & Compare'}
          </h1>
          <p className="text-sm text-muted-foreground">
            {mode === 'instruct'
              ? 'Run the same cloned voice and prompt across different instructions on engines that support both cloning and steering.'
              : 'Run the same prompt sequentially across engines to compare RTF, load time, VRAM, and audio quality, then export as a dataset.'}
          </p>
        </div>
        <div className="inline-flex rounded-lg border border-border bg-card p-1 text-xs">
          <button
            type="button"
            onClick={() => setMode('models')}
            className={cn(
              'px-3 py-1.5 rounded-md transition-colors font-medium',
              mode === 'models'
                ? 'bg-accent text-accent-foreground'
                : 'text-muted-foreground hover:text-foreground',
            )}
          >
            Model Compare
          </button>
          <button
            type="button"
            onClick={() => setMode('instruct')}
            className={cn(
              'px-3 py-1.5 rounded-md transition-colors font-medium',
              mode === 'instruct'
                ? 'bg-accent text-accent-foreground'
                : 'text-muted-foreground hover:text-foreground',
            )}
          >
            Instruct Compare
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Configuration Panel */}
        <div className="lg:col-span-5 rounded-xl border border-border bg-card p-5 space-y-4">
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <Label htmlFor="bench-name">Run Label (optional)</Label>
              <Input
                id="bench-name"
                placeholder="e.g. en-cloning-v1"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </div>
            <div className="space-y-1.5">
              <Label>Default Cloned Profile</Label>
              <Select value={defaultClonedProfileId} onValueChange={setDefaultClonedProfileId}>
                <SelectTrigger>
                  <SelectValue placeholder={clonedProfiles.length ? 'Select cloned profile' : 'No cloned profiles'} />
                </SelectTrigger>
                <SelectContent>
                  {clonedProfiles.map((p) => (
                    <SelectItem key={p.id} value={p.id}>
                      {p.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="bench-text">Prompt Text</Label>
            <Textarea
              id="bench-text"
              rows={3}
              value={text}
              onChange={(e) => setText(e.target.value)}
            />
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div className="space-y-1.5">
              <Label>Language</Label>
              <Select value={language} onValueChange={(v) => setLanguage(v as LanguageCode)}>
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="en">English (en)</SelectItem>
                  <SelectItem value="zh">Chinese (zh)</SelectItem>
                  <SelectItem value="ja">Japanese (ja)</SelectItem>
                  <SelectItem value="es">Spanish (es)</SelectItem>
                  <SelectItem value="fr">French (fr)</SelectItem>
                  <SelectItem value="de">German (de)</SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="bench-seed">Seed</Label>
              <Input
                id="bench-seed"
                value={seed}
                onChange={(e) => setSeed(e.target.value)}
                placeholder="42"
              />
            </div>
            {mode === 'models' && (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <Label htmlFor="bench-instruct">Instruct (opt.)</Label>
                  <InstructHelpButton
                    engine={activeHelpEngine}
                    onInsert={(val) => setInstruct(val)}
                    className="h-5 w-5"
                  />
                </div>
                <Input
                  id="bench-instruct"
                  value={instruct}
                  onChange={(e) => setInstruct(e.target.value)}
                  placeholder="calm tone"
                />
              </div>
            )}
          </div>

          <div className="flex flex-wrap gap-4 text-xs pt-1">
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={warmup}
                onChange={(e) => setWarmup(e.target.checked)}
              />
              Warmup pass
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={unloadBetween}
                onChange={(e) => setUnloadBetween(e.target.checked)}
              />
              Unload between models
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={normalize}
                onChange={(e) => setNormalize(e.target.checked)}
              />
              Normalize audio
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={verifyWithWhisper}
                onChange={(e) => setVerifyWithWhisper(e.target.checked)}
              />
              Verify with Whisper
            </label>
            {verifyWithWhisper && (
              <Select
                value={whisperModel}
                onValueChange={(v) => setWhisperModel(v as WhisperModelSize)}
              >
                <SelectTrigger className="h-7 w-28 text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="base">base</SelectItem>
                  <SelectItem value="small">small</SelectItem>
                  <SelectItem value="medium">medium</SelectItem>
                  <SelectItem value="large">large</SelectItem>
                  <SelectItem value="turbo">turbo</SelectItem>
                </SelectContent>
              </Select>
            )}
          </div>

          {mode === 'instruct' && (
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-1.5">
                  <Label>Instructions to Compare ({instructRows.length})</Label>
                  <InstructHelpButton
                    engine={activeHelpEngine}
                    onInsert={(val) => setInstructRows((prev) => [...prev, val])}
                    className="h-5 w-5"
                  />
                </div>
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  className="h-7 text-xs gap-1"
                  onClick={() => setInstructRows((prev) => [...prev, ''])}
                >
                  <Plus className="h-3 w-3" />
                  Add
                </Button>
              </div>
              <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
                {instructRows.map((rowVal, idx) => (
                  <div key={idx} className="flex items-center gap-1.5">
                    <Input
                      value={rowVal}
                      onChange={(e) => {
                        const next = e.target.value;
                        setInstructRows((prev) => prev.map((v, i) => (i === idx ? next : v)));
                      }}
                      placeholder={
                        idx === 0 ? '(baseline / no instruct)' : 'e.g. emotions.angry=3.0'
                      }
                      className="h-8 text-xs font-mono"
                    />
                    <InstructHelpButton
                      engine={activeHelpEngine}
                      onInsert={(val) =>
                        setInstructRows((prev) => prev.map((v, i) => (i === idx ? val : v)))
                      }
                      className="h-7 w-7 shrink-0"
                    />
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      className="h-7 w-7 shrink-0 text-muted-foreground hover:text-destructive"
                      disabled={instructRows.length <= 1}
                      onClick={() =>
                        setInstructRows((prev) => prev.filter((_, i) => i !== idx))
                      }
                      title="Remove instruction row"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </Button>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <Label>
                {mode === 'instruct'
                  ? `Cloning + Instruct Models (${activeSelectedIds.length} selected)`
                  : `Model Matrix (${activeSelectedIds.length} selected)`}
              </Label>
              <div className="flex gap-2">
                <button
                  type="button"
                  className="text-xs text-muted-foreground hover:text-foreground"
                  onClick={() => setActiveSelectedIds(activeMatrixOptions.map((m) => m.id))}
                >
                  Select all
                </button>
                <button
                  type="button"
                  className="text-xs text-muted-foreground hover:text-foreground"
                  onClick={() => setActiveSelectedIds([])}
                >
                  Clear
                </button>
              </div>
            </div>
            <div className="grid grid-cols-2 gap-1.5 max-h-56 overflow-y-auto pr-1">
              {activeMatrixOptions.map((opt) => {
                const checked = activeSelectedIds.includes(opt.id);
                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => toggleModel(opt.id)}
                    className={cn(
                      'text-left text-xs px-2.5 py-2 rounded-md border transition-colors',
                      checked
                        ? 'border-accent bg-accent/15 text-foreground font-medium'
                        : 'border-border bg-background/50 text-muted-foreground hover:bg-muted/40',
                    )}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>

          {activeSelectedIds.length > 0 && (
            <div className="space-y-1.5">
              <Label className="text-xs">Profile per Selected Model</Label>
              <div className="space-y-1.5 max-h-40 overflow-y-auto pr-1">
                {activeMatrixOptions.filter((opt) => activeSelectedIds.includes(opt.id)).map((opt) => {
                  const compatible = profiles.filter((p) =>
                    isProfileCompatibleWithEngine(p, opt.target.engine),
                  );
                  const currentId = resolvedModelProfiles[opt.id] ?? '';
                  return (
                    <div
                      key={opt.id}
                      className="flex items-center justify-between gap-2 text-xs rounded-md border border-border/60 bg-background/40 px-2.5 py-1.5"
                    >
                      <span className="truncate font-medium">{opt.label}</span>
                      {compatible.length === 0 ? (
                        <span className="inline-flex items-center gap-1 text-[11px] text-amber-400 shrink-0">
                          <AlertTriangle className="h-3 w-3" />
                          Needs {opt.target.engine} profile
                        </span>
                      ) : (
                        <Select
                          value={currentId}
                          onValueChange={(v) =>
                            setPerModelProfiles((prev) => ({ ...prev, [opt.id]: v }))
                          }
                        >
                          <SelectTrigger className="h-7 w-44 text-xs">
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent>
                            {compatible.map((p) => (
                              <SelectItem key={p.id} value={p.id}>
                                {p.name} ({p.voice_type})
                              </SelectItem>
                            ))}
                          </SelectContent>
                        </Select>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {errorMsg && (
            <div className="text-xs text-destructive bg-destructive/10 border border-destructive/20 rounded-md px-3 py-2">
              {errorMsg}
            </div>
          )}

          <Button
            className="w-full"
            disabled={
              !text.trim() ||
              activeSelectedIds.length === 0 ||
              (mode === 'instruct' && instructRows.length === 0) ||
              hasMissingProfile ||
              createMutation.isPending
            }
            onClick={() => createMutation.mutate()}
          >
            {createMutation.isPending ? (
              <Loader2 className="h-4 w-4 mr-2 animate-spin" />
            ) : (
              <Play className="h-4 w-4 mr-2" />
            )}
            Run Benchmark ({selectedIds.length} {selectedIds.length === 1 ? 'model' : 'models'})
          </Button>
        </div>

        {/* Results & Comparison Panel */}
        <div className="lg:col-span-7 flex flex-col gap-4">
          {/* Recent Runs Strip */}
          <div className="rounded-xl border border-border bg-card p-4">
            <div className="text-xs font-medium text-muted-foreground mb-2">Recent Runs</div>
            {runs.length === 0 ? (
              <div className="text-sm text-muted-foreground">No benchmark runs yet.</div>
            ) : (
              <div className="flex flex-wrap gap-2">
                {runs.map((run) => (
                  <div
                    key={run.id}
                    className={cn(
                      'flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs cursor-pointer',
                      activeRunId === run.id
                        ? 'border-accent bg-accent/15 text-foreground'
                        : 'border-border text-muted-foreground hover:bg-muted/40',
                    )}
                    onClick={() => setActiveRunId(run.id)}
                  >
                    <span className="font-medium">{run.name || run.id.slice(0, 8)}</span>
                    <span className="opacity-70">({run.status})</span>
                    <button
                      type="button"
                      className="ml-1 opacity-60 hover:opacity-100 hover:text-destructive"
                      onClick={(e) => {
                        e.stopPropagation();
                        deleteMutation.mutate(run.id);
                      }}
                      aria-label="Delete benchmark run"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Active Run Table */}
          {activeRun && (
            <div className="rounded-xl border border-border bg-card p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base font-semibold">
                    {activeRun.name || `Run ${activeRun.id.slice(0, 8)}`}
                  </h2>
                  <p className="text-xs text-muted-foreground line-clamp-1">{activeRun.text}</p>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  <a
                    href={apiClient.getBenchmarkExportUrl(activeRun.id, 'zip')}
                    download
                    className="inline-flex items-center gap-1 text-xs px-2.5 py-1.5 rounded-md border border-border hover:bg-muted/50"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Dataset (.zip)
                  </a>
                  <a
                    href={apiClient.getBenchmarkExportUrl(activeRun.id, 'jsonl')}
                    download
                    className="inline-flex items-center gap-1 text-xs px-2.5 py-1.5 rounded-md border border-border hover:bg-muted/50"
                  >
                    JSONL
                  </a>
                  <a
                    href={apiClient.getBenchmarkExportUrl(activeRun.id, 'csv')}
                    download
                    className="inline-flex items-center gap-1 text-xs px-2.5 py-1.5 rounded-md border border-border hover:bg-muted/50"
                  >
                    CSV
                  </a>
                  <a
                    href={apiClient.getBenchmarkExportUrl(activeRun.id, 'markdown')}
                    download
                    className="inline-flex items-center gap-1 text-xs px-2.5 py-1.5 rounded-md border border-border hover:bg-muted/50"
                  >
                    MD
                  </a>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-border text-muted-foreground text-left">
                      <th className="py-2 pr-3">Model</th>
                      {showInstructColumn && <th className="py-2 pr-3">Instruct</th>}
                      <th className="py-2 pr-3">Status</th>
                      <th className="py-2 pr-3">Audio</th>
                      <th className="py-2 pr-3">Dur (s)</th>
                      <th className="py-2 pr-3">Load (s)</th>
                      <th className="py-2 pr-3">Synth (s)</th>
                      <th className="py-2 pr-3">TTFA (s)</th>
                      <th className="py-2 pr-3">RTF</th>
                      <th className="py-2 pr-3">WER / Match</th>
                      <th className="py-2 pr-3">VRAM (MB)</th>
                      <th className="py-2">SR / Dev</th>
                    </tr>
                  </thead>
                  <tbody>
                    {measuredGenerations.map((gen) => (
                      <tr key={gen.id} className="border-b border-border/50 align-middle">
                        <td className="py-2.5 pr-3 font-medium whitespace-nowrap">
                          {gen.engine}
                          {gen.model_size ? ` (${gen.model_size})` : ''}
                        </td>
                        {showInstructColumn && (
                          <td className="py-2.5 pr-3 max-w-44">
                            {gen.instruct ? (
                              <span
                                className="inline-block font-mono text-[10px] text-accent/90 bg-accent/10 rounded px-1.5 py-0.5 truncate max-w-full"
                                title={gen.instruct}
                              >
                                {gen.instruct}
                              </span>
                            ) : (
                              <span className="text-muted-foreground">(baseline)</span>
                            )}
                          </td>
                        )}
                        <td className="py-2.5 pr-3">
                          <span
                            className={cn(
                              'px-1.5 py-0.5 rounded text-[11px]',
                              gen.status === 'completed' && 'bg-emerald-500/15 text-emerald-400',
                              gen.status === 'failed' && 'bg-destructive/15 text-destructive',
                              (gen.status === 'queued' ||
                                gen.status === 'loading_model' ||
                                gen.status === 'generating') &&
                                'bg-amber-500/15 text-amber-400',
                            )}
                          >
                            {gen.status}
                          </span>
                          {gen.error && (
                            <div className="text-[10px] text-destructive mt-0.5 max-w-44 truncate" title={gen.error}>
                              {gen.error}
                            </div>
                          )}
                        </td>
                        <td className="py-2.5 pr-3">
                          {gen.status === 'completed' ? (
                            <audio
                              controls
                              preload="none"
                              src={apiClient.getAudioUrl(gen.id)}
                              className="h-8 w-44"
                            />
                          ) : (
                            <span className="text-muted-foreground">-</span>
                          )}
                        </td>
                        <td className="py-2.5 pr-3 tabular-nums">
                          {gen.duration != null ? gen.duration.toFixed(2) : '-'}
                        </td>
                        <td className="py-2.5 pr-3 tabular-nums">
                          {gen.model_load_seconds != null ? gen.model_load_seconds.toFixed(2) : '-'}
                        </td>
                        <td className="py-2.5 pr-3 tabular-nums">
                          {gen.synthesis_seconds != null ? gen.synthesis_seconds.toFixed(2) : '-'}
                        </td>
                        <td className="py-2.5 pr-3 tabular-nums">
                          {gen.ttfa_seconds != null ? gen.ttfa_seconds.toFixed(2) : '-'}
                        </td>
                        <td className="py-2.5 pr-3 tabular-nums font-semibold">
                          {gen.rtf != null ? gen.rtf.toFixed(3) : '-'}
                        </td>
                        <td
                          className="py-2.5 pr-3 tabular-nums"
                          title={gen.roundtrip_transcript || undefined}
                        >
                          {gen.wer != null ? (
                            <div>
                              <span className="font-medium">
                                {Math.max(0, (1 - gen.wer) * 100).toFixed(0)}%
                              </span>{' '}
                              <span className="text-muted-foreground">
                                (WER {(gen.wer * 100).toFixed(1)}%)
                              </span>
                              {gen.roundtrip_transcript && (
                                <div className="text-[10px] text-muted-foreground max-w-44 truncate">
                                  “{gen.roundtrip_transcript}”
                                </div>
                              )}
                            </div>
                          ) : (
                            '-'
                          )}
                        </td>
                        <td className="py-2.5 pr-3 tabular-nums">
                          {gen.peak_vram_mb != null ? Math.round(gen.peak_vram_mb) : '-'}
                        </td>
                        <td className="py-2.5 whitespace-nowrap text-muted-foreground">
                          {gen.sample_rate ? `${gen.sample_rate}Hz` : '-'}
                          {gen.device ? ` · ${gen.device}` : ''}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
