import { useQuery } from '@tanstack/react-query';
import { useEffect, useMemo } from 'react';
import type { UseFormReturn } from 'react-hook-form';
import { ModelLicenceBadge } from '@/components/ModelLicenceBadge';
import { FormControl } from '@/components/ui/form';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { apiClient } from '@/lib/api/client';
import type { ModelStatus, VoiceProfileResponse } from '@/lib/api/types';
import { getLanguageOptionsForEngine } from '@/lib/constants/languages';
import type { GenerationFormValues } from '@/lib/hooks/useGenerationForm';
import { useUnavailableEngines } from '@/lib/hooks/useUnavailableEngines';

/**
 * Engine/model options and their display metadata.
 * Adding a new engine means adding one entry here.
 */
const ENGINE_OPTIONS = [
  { value: 'qwen:1.7B', label: 'Qwen3-TTS 1.7B', engine: 'qwen', modelName: 'qwen-tts-1.7B' },
  { value: 'qwen:0.6B', label: 'Qwen3-TTS 0.6B', engine: 'qwen', modelName: 'qwen-tts-0.6B' },
  {
    value: 'qwen_custom_voice:1.7B',
    label: 'Qwen CustomVoice 1.7B',
    engine: 'qwen_custom_voice',
    modelName: 'qwen-custom-voice-1.7B',
  },
  {
    value: 'qwen_custom_voice:0.6B',
    label: 'Qwen CustomVoice 0.6B',
    engine: 'qwen_custom_voice',
    modelName: 'qwen-custom-voice-0.6B',
  },
  {
    value: 'qwen_custom_voice:0.6B-francis',
    label: 'Qwen3-TTS 0.6B (Francis FT)',
    engine: 'qwen_custom_voice',
    modelName: 'qwen-custom-voice-0.6B-francis',
  },
  {
    value: 'qwen_voice_design',
    label: 'Qwen VoiceDesign 1.7B',
    engine: 'qwen_voice_design',
    modelName: 'qwen-voice-design-1.7B',
  },
  { value: 'luxtts', label: 'LuxTTS', engine: 'luxtts', modelName: 'luxtts' },
  { value: 'chatterbox', label: 'Chatterbox', engine: 'chatterbox', modelName: 'chatterbox-tts' },
  {
    value: 'chatterbox_turbo',
    label: 'Chatterbox Turbo',
    engine: 'chatterbox_turbo',
    modelName: 'chatterbox-turbo',
  },
  { value: 'tada:1B', label: 'TADA 1B', engine: 'tada', modelName: 'tada-1b' },
  { value: 'tada:3B', label: 'TADA 3B Multilingual', engine: 'tada', modelName: 'tada-3b-ml' },
  { value: 'kokoro:default', label: 'Kokoro 82M', engine: 'kokoro', modelName: 'kokoro' },
  { value: 'kokoro:cpu', label: 'Kokoro 82M CPU', engine: 'kokoro', modelName: 'kokoro-cpu' },
  { value: 'kokoro:francis-ft', label: 'Kokoro 82M (Francis FT)', engine: 'kokoro', modelName: 'kokoro-francis-ft' },
  { value: 'kokoro:francis-ft-cpu', label: 'Kokoro 82M CPU (Francis FT)', engine: 'kokoro', modelName: 'kokoro-francis-ft-cpu' },
  {
    value: 'omnivoice',
    label: 'OmniVoice (non-commercial)',
    engine: 'omnivoice',
    modelName: 'omnivoice',
  },
  {
    value: 'breeze:eager',
    label: 'Breeze TTS 2 Eager (non-commercial)',
    engine: 'breeze',
    modelName: 'breeze-tts-2-eager',
  },
  {
    value: 'breeze:fast',
    label: 'Breeze TTS 2 Fast (CUDA Graphs, non-commercial)',
    engine: 'breeze',
    modelName: 'breeze-tts-2-fast',
  },
  {
    value: 'velvet:small',
    label: 'VelvetVoice Small',
    engine: 'velvet',
    modelName: 'velvet-small',
  },
  {
    value: 'velvet:mini',
    label: 'VelvetVoice Mini',
    engine: 'velvet',
    modelName: 'velvet-mini',
  },
  {
    value: 'zonos3:mini',
    label: 'ZONOS3-Mini',
    engine: 'zonos3',
    modelName: 'zonos3-mini',
  },
  {
    value: 'zonos3:mini-cpu',
    label: 'ZONOS3-Mini CPU',
    engine: 'zonos3',
    modelName: 'zonos3-mini-cpu',
  },
  {
    value: 'pocket_tts',
    label: 'Pocket TTS (CPU)',
    engine: 'pocket_tts',
    modelName: 'pocket-tts',
  },
  {
    value: 'gpt_sovits',
    label: 'GPT-SoVITS (api_v2)',
    engine: 'gpt_sovits',
    modelName: 'gpt-sovits',
  },
] as const;

const ENGINE_DESCRIPTIONS: Record<string, string> = {
  qwen: 'Multi-language, two sizes',
  qwen_custom_voice: '9 preset voices, instruct control',
  qwen_voice_design: 'Voices described in plain language',
  luxtts: 'Fast, English-focused',
  chatterbox: '23 languages, incl. Hebrew',
  chatterbox_turbo: 'English, [laugh] [cough] tags',
  tada: 'HumeAI, 700s+ coherent audio',
  kokoro: '82M params, CPU realtime, 8 langs',
  omnivoice: '23 languages, voice design. CC-BY-NC weights: non-commercial use only',
  breeze: 'EN/ZH cloning, voice direction & vocal tags. Non-commercial weights only',
  velvet: 'Lightweight 1-step flow-matching, fast CPU/GPU cloning',
  zonos3: '100M active MoE, 44.1kHz, 65 emotion/style steering vectors',
  pocket_tts: 'Kyutai ~100M, CPU realtime, zero-shot cloning (requires HF token for cloning)',
  gpt_sovits: 'External api_v2.py server (v2/v2Pro/v3/v4), cloning & emotion ref swap',
};

/** Engines that only support English and should force language to 'en' on select. */
const ENGLISH_ONLY_ENGINES = new Set(['luxtts', 'chatterbox_turbo', 'velvet', 'pocket_tts']);

/** Engines that support cloned (reference audio) profiles. */
const CLONING_ENGINES = new Set([
  'qwen',
  'luxtts',
  'chatterbox',
  'chatterbox_turbo',
  'tada',
  'omnivoice',
  'breeze',
  'velvet',
  'zonos3',
  'pocket_tts',
  'gpt_sovits',
]);

/** Engines that synthesise a voice from a written description. */
export const DESIGN_ENGINES = new Set(['qwen_voice_design', 'breeze']);

function getAvailableOptions(selectedProfile?: VoiceProfileResponse | null) {
  if (!selectedProfile) return ENGINE_OPTIONS;
  return ENGINE_OPTIONS.filter((opt) => isProfileCompatibleWithEngine(selectedProfile, opt.engine));
}

function getSelectValue(engine: string, modelSize?: string): string {
  if (engine === 'qwen') return `qwen:${modelSize || '1.7B'}`;
  if (engine === 'qwen_custom_voice') return `qwen_custom_voice:${modelSize || '1.7B'}`;
  if (engine === 'tada') return `tada:${modelSize || '1B'}`;
  if (engine === 'breeze') return `breeze:${modelSize || 'eager'}`;
  if (engine === 'velvet') return `velvet:${modelSize || 'small'}`;
  if (engine === 'zonos3') return `zonos3:${modelSize === 'mini-cpu' ? 'mini-cpu' : 'mini'}`;
  if (engine === 'kokoro') {
    return `kokoro:${modelSize === 'francis-ft-cpu' ? 'francis-ft-cpu' : modelSize === 'francis-ft' ? 'francis-ft' : modelSize === 'cpu' ? 'cpu' : 'default'}`;
  }
  return engine;
}

export function applyEngineSelection(form: UseFormReturn<GenerationFormValues>, value: string) {
  if (value.startsWith('qwen_custom_voice:')) {
    const [, modelSize] = value.split(':');
    form.setValue('engine', 'qwen_custom_voice');
    form.setValue('modelSize', modelSize as '1.7B' | '0.6B' | '0.6B-francis');
    const currentLang = form.getValues('language');
    const available = getLanguageOptionsForEngine('qwen_custom_voice');
    if (!available.some((l) => l.value === currentLang)) {
      form.setValue('language', available[0]?.value ?? 'en');
    }
  } else if (value.startsWith('qwen:')) {
    const [, modelSize] = value.split(':');
    form.setValue('engine', 'qwen');
    form.setValue('modelSize', modelSize as '1.7B' | '0.6B');
    // Validate language is supported by Qwen
    const currentLang = form.getValues('language');
    const available = getLanguageOptionsForEngine('qwen');
    if (!available.some((l) => l.value === currentLang)) {
      form.setValue('language', available[0]?.value ?? 'en');
    }
  } else if (value.startsWith('tada:')) {
    const [, modelSize] = value.split(':');
    form.setValue('engine', 'tada');
    form.setValue('modelSize', modelSize as '1B' | '3B');
    // TADA 1B is English-only; 3B is multilingual
    if (modelSize === '1B') {
      form.setValue('language', 'en');
    } else {
      const currentLang = form.getValues('language');
      const available = getLanguageOptionsForEngine('tada');
      if (!available.some((l) => l.value === currentLang)) {
        form.setValue('language', available[0]?.value ?? 'en');
      }
    }
  } else if (value.startsWith('breeze:')) {
    const [, modelSize] = value.split(':');
    form.setValue('engine', 'breeze');
    form.setValue('modelSize', modelSize as 'eager' | 'fast');
    const currentLang = form.getValues('language');
    const available = getLanguageOptionsForEngine('breeze');
    if (!available.some((l) => l.value === currentLang)) {
      form.setValue('language', available[0]?.value ?? 'en');
    }
  } else if (value.startsWith('velvet:')) {
    const [, modelSize] = value.split(':');
    form.setValue('engine', 'velvet');
    form.setValue('modelSize', modelSize as 'small' | 'mini');
    form.setValue('language', 'en');
  } else if (value.startsWith('zonos3:')) {
    const [, modelSize] = value.split(':');
    form.setValue('engine', 'zonos3');
    form.setValue('modelSize', modelSize as 'mini' | 'mini-cpu');
    const currentLang = form.getValues('language');
    const available = getLanguageOptionsForEngine('zonos3');
    if (!available.some((l) => l.value === currentLang)) {
      form.setValue('language', available[0]?.value ?? 'en');
    }
  } else if (value.startsWith('kokoro:')) {
    const [, modelSize] = value.split(':');
    form.setValue('engine', 'kokoro');
    form.setValue('modelSize', modelSize as 'default' | 'cpu' | 'francis-ft' | 'francis-ft-cpu');
    const currentLang = form.getValues('language');
    const available = getLanguageOptionsForEngine('kokoro');
    if (!available.some((l) => l.value === currentLang)) {
      form.setValue('language', available[0]?.value ?? 'en');
    }
  } else {
    form.setValue('engine', value as GenerationFormValues['engine']);
    form.setValue('modelSize', undefined as unknown as '1.7B' | '0.6B');
    if (ENGLISH_ONLY_ENGINES.has(value)) {
      form.setValue('language', 'en');
    } else {
      // If current language isn't supported by the new engine, reset to first available
      const currentLang = form.getValues('language');
      const available = getLanguageOptionsForEngine(value);
      if (!available.some((l) => l.value === currentLang)) {
        form.setValue('language', available[0]?.value ?? 'en');
      }
    }
  }
}

interface EngineModelSelectorProps {
  form: UseFormReturn<GenerationFormValues>;
  compact?: boolean;
  selectedProfile?: VoiceProfileResponse | null;
}

export function EngineModelSelector({ form, compact, selectedProfile }: EngineModelSelectorProps) {
  const engine = form.watch('engine') || 'qwen';
  const modelSize = form.watch('modelSize');
  const selectValue = getSelectValue(engine, modelSize);
  const availableOptions = getAvailableOptions(selectedProfile);
  const unavailableEngines = useUnavailableEngines();
  const { data: modelStatus } = useQuery({
    queryKey: ['modelStatus'],
    queryFn: () => apiClient.getModelStatus(),
  });
  const modelsByName = useMemo(
    () => new Map<string, ModelStatus>((modelStatus?.models ?? []).map((m) => [m.model_name, m])),
    [modelStatus],
  );
  const selectableOptions = availableOptions.filter((opt) => !unavailableEngines.has(opt.engine));

  const currentEngineAvailable = selectableOptions.some((opt) => opt.value === selectValue);

  useEffect(() => {
    if (!currentEngineAvailable && selectableOptions.length > 0) {
      applyEngineSelection(form, selectableOptions[0].value);
    }
  }, [selectableOptions, currentEngineAvailable, form]);

  const itemClass = compact ? 'text-xs text-muted-foreground' : undefined;
  const triggerClass = compact
    ? 'h-8 text-xs bg-card border-border rounded-full hover:bg-background/50 transition-all whitespace-nowrap overflow-hidden'
    : undefined;

  return (
    <Select value={selectValue} onValueChange={(v) => applyEngineSelection(form, v)}>
      <FormControl>
        <SelectTrigger className={triggerClass}>
          <SelectValue />
        </SelectTrigger>
      </FormControl>
      <SelectContent side={compact ? 'top' : undefined}>
        {availableOptions.map((opt) => {
          const unavailableReason = unavailableEngines.get(opt.engine);
          return (
            <SelectItem
              key={opt.value}
              value={opt.value}
              className={itemClass}
              disabled={unavailableReason !== undefined}
            >
              <span className="inline-flex items-center gap-1.5">
                {opt.label}
                <ModelLicenceBadge
                  licence={modelsByName.get(opt.modelName)?.licence}
                  commercialUse={modelsByName.get(opt.modelName)?.commercial_use}
                />
              </span>
              {unavailableReason && (
                <span className="block text-xs text-muted-foreground">{unavailableReason}</span>
              )}
            </SelectItem>
          );
        })}
      </SelectContent>
    </Select>
  );
}

/** Returns a human-readable description for the currently selected engine. */
export function getEngineDescription(engine: string): string {
  return ENGINE_DESCRIPTIONS[engine] ?? '';
}

/**
 * Check if a profile is compatible with the currently selected engine.
 * Useful for UI hints.
 */
export function isProfileCompatibleWithEngine(
  profile: VoiceProfileResponse,
  engine: string,
): boolean {
  const voiceType = profile.voice_type || 'cloned';
  if (voiceType === 'preset') return profile.preset_engine === engine;
  if (voiceType === 'cloned') return CLONING_ENGINES.has(engine);
  if (voiceType === 'designed') return DESIGN_ENGINES.has(engine);
  return true;
}
