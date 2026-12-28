import { Check, Copy, HelpCircle } from 'lucide-react';
import { useState } from 'react';
import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { cn } from '@/lib/utils/cn';

interface InstructExample {
  label: string;
  value: string;
}

interface InstructAxis {
  id: string;
  safe: string;
  max: string;
  note?: string;
}

interface InstructGuide {
  title: string;
  summary: string;
  syntax?: string;
  notes?: string[];
  axes?: InstructAxis[];
  examples: InstructExample[];
}

const INSTRUCT_GUIDES: Record<string, InstructGuide> = {
  zonos3: {
    title: 'ZONOS3-Mini Steering Controls',
    summary:
      'ZONOS3-Mini uses activation-steering vectors rather than free-form prose. You can pass plain keywords (default dose 1.2) or explicit set.name=value pairs separated by commas.',
    syntax: 'emotions.angry=3.0, mood.arousal=1.5, delivery.tempo=0.8',
    notes: [
      'Use dots (.) and equals (=), not underscores or + (e.g. emotions.angry=3.5, not emotions_angry or angry+3.5).',
      'Each axis has its own raw dose scale — it is NOT normalized to -1.0..1.0.',
      'Explicit set.name=value pairs always override plain keywords.',
      'When any steering control is active, Voicebox automatically uses embedding mode for cleaner steering.',
      'All 23 emotion vectors work under emotions.* (e.g. angry, sad, happy, serene, scared, fearful, disgusted, surprised, adoring, confused, content, cute, desirous, disappointed, distressed, embarrassed, ecstatic, guilty, interested, pained, proud, realizing, relieved).',
    ],
    axes: [
      { id: 'emotions.angry', safe: '0 to 4', max: '0 to 6', note: '1.2 is subtle; 2.5–4 is strong' },
      { id: 'emotions.happy', safe: '0 to 4', max: '0 to 6' },
      { id: 'emotions.sad', safe: '0 to 6', max: '0 to 8' },
      { id: 'emotions.serene', safe: '0 to 6', max: '0 to 8', note: 'Calm / serene' },
      { id: 'emotions.scared', safe: '0 to 12', max: '0 to 14', note: 'Higher scale than other emotions' },
      { id: 'emotions.confused', safe: '0 to 3', max: '0 to 4' },
      { id: 'mood.valence', safe: '-4 to 4', max: '-6 to 6', note: 'Negative ↔ positive' },
      { id: 'mood.arousal', safe: '-4 to 4', max: '-6 to 6', note: 'Subdued ↔ energized' },
      { id: 'delivery.whisper', safe: '0 to 1.5', max: '0 to 3' },
      { id: 'delivery.loud', safe: '0 to 2', max: '0 to 4' },
      { id: 'delivery.tempo', safe: '-2 to 2', max: '-3 to 3', note: 'Slower ↔ faster' },
      { id: 'delivery.conversational', safe: '-4 to 4', max: '-5 to 5' },
      { id: 'expressive.expressive', safe: '-8 to 8', max: '-16 to 16', note: 'Flat ↔ lively' },
      { id: 'disfluency.disfluent', safe: '-8 to 8', max: '-8 to 20', note: 'Polished ↔ hesitant' },
      { id: 'texture.deep / shrill / husky / raspy / soft / authoritative', safe: '0 to 4', max: '0 to 6' },
      { id: 'room.clean', safe: '-2 to 4', max: '-4 to 6', note: 'Negative adds room tone' },
      { id: 'identity.gender / age', safe: '-2 to 2', max: '-3 to 3', note: 'Higher values drift speaker identity' },
      { id: 'pitch.pitch / pitch_range', safe: '-2 to 2', max: '-3 to 3' },
      { id: 'accents_en.british / american / scottish / irish / australian / indian / welsh', safe: '0 to 2', max: '0 to 3' },
    ],
    examples: [
      { label: 'Subtle anger', value: 'emotions.angry=2.5, mood.arousal=1.5' },
      { label: 'Strong frustrated', value: 'emotions.angry=4.0, delivery.loud=1.5, delivery.tempo=0.8' },
      { label: 'Tense whisper', value: 'delivery.whisper=1.5, emotions.scared=5.0' },
      { label: 'Warm & upbeat', value: 'emotions.happy=3.0, expressive.expressive=5.0' },
      { label: 'Calm narrator', value: 'emotions.serene=3.5, delivery.tempo=-0.8, texture.soft=2.0' },
      { label: 'Keywords only', value: 'angry, whisper' },
    ],
  },
  breeze: {
    title: 'Breeze TTS 2 Instructions (Voice Direction)',
    summary:
      'Breeze TTS 2 accepts natural-language delivery directions. On cloned profiles it steers tone, emotion, and pace while keeping the voice identity.',
    syntax: 'Speak slowly with a warm, reassuring tone',
    notes: [
      'Voicebox automatically adds a dry-acoustics hint unless you ask for a room/space (e.g. reverb, hall, telephone, radio).',
      'Inline vocal events go inside the main text (not Instruct): (laugh), (sigh), (cough), (clears throat) in English; [笑], [叹气] in Chinese.',
    ],
    examples: [
      { label: 'Warm & slow', value: 'Warm, calm, and slightly slower pace' },
      { label: 'Excited', value: 'Excited, energetic, smiling while speaking' },
      { label: 'Angry', value: 'Sharp, frustrated, and assertive tone' },
      { label: 'Whisper', value: 'Soft, tense whisper close to the microphone' },
    ],
  },
  omnivoice: {
    title: 'OmniVoice Instructions (Closed Vocabulary)',
    summary:
      'OmniVoice expects a comma-separated list of attributes from its closed vocabulary and raises an error on free-form prose outside it.',
    syntax: 'female, low pitch, british accent',
    notes: [
      'Use only short supported attribute tags (gender, age, pitch, accent, whisper).',
      'Leave blank to let the reference clip drive delivery.',
    ],
    examples: [
      { label: 'British female', value: 'female, low pitch, british accent' },
      { label: 'Young male', value: 'male, young adult, american accent' },
      { label: 'Whisper', value: 'whisper' },
    ],
  },
  qwen_custom_voice: {
    title: 'Qwen CustomVoice Instructions',
    summary:
      'Accepts free-form natural-language instructions describing emotion, pace, and delivery style for preset voices.',
    syntax: 'Speak in a cheerful, enthusiastic tone',
    examples: [
      { label: 'Angry', value: 'Speak in an angry, sharp tone' },
      { label: 'Calm', value: 'Speak calmly and slowly with gentle pacing' },
      { label: 'Whisper', value: 'Speak in a quiet, secretive whisper' },
      { label: 'Happy', value: 'Speak cheerfully with warm energy' },
    ],
  },
  qwen_voice_design: {
    title: 'Qwen VoiceDesign Instructions',
    summary:
      'Free-form direction layered on top of the profile’s stored voice design prompt to adjust mood, pace, or energy.',
    syntax: 'Deliver with urgent, excited energy',
    examples: [
      { label: 'Urgent', value: 'Deliver with urgent, excited energy' },
      { label: 'Gentle', value: 'Speak gently and warmly, slightly slower' },
      { label: 'Serious', value: 'Serious, measured news-anchor delivery' },
    ],
  },
  gpt_sovits: {
    title: 'GPT-SoVITS Emotion Reference Swap',
    summary:
      'GPT-SoVITS transfers emotion from the reference audio clip. Enter a WAV path or a mood keyword matching samples/Francis_emotions/francis_<mood>.wav to swap the reference clip for this line.',
    syntax: 'happy_warm   (or /path/to/emotion_ref.wav)',
    notes: [
      'Requires GPT-SoVITS api_v2.py running at http://127.0.0.1:9880 (override with GPT_SOVITS_URL).',
      'Leave blank to use the selected voice profile’s default reference clip and transcript.',
    ],
    examples: [
      { label: 'Neutral', value: 'neutral' },
      { label: 'Happy / Warm', value: 'happy_warm' },
      { label: 'Excited', value: 'excited' },
      { label: 'Calm / Soft', value: 'calm_soft' },
      { label: 'Angry / Sharp', value: 'angry_sharp' },
      { label: 'Whisper', value: 'whisper' },
    ],
  },
};

export function getInstructGuide(engine: string | undefined): InstructGuide | null {
  if (!engine) return null;
  return INSTRUCT_GUIDES[engine] ?? null;
}

interface InstructHelpButtonProps {
  engine: string | undefined;
  /** Optional callback to insert a clicked example into the active instruct field. */
  onInsert?: (example: string) => void;
  className?: string;
}

export function InstructHelpButton({ engine, onInsert, className }: InstructHelpButtonProps) {
  const [open, setOpen] = useState(false);
  const [copiedValue, setCopiedValue] = useState<string | null>(null);

  const guide = getInstructGuide(engine);
  if (!guide) return null;

  const handleCopy = async (value: string) => {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedValue(value);
      setTimeout(() => setCopiedValue((prev) => (prev === value ? null : prev)), 1500);
    } catch {
      // Clipboard may be unavailable in restricted contexts
    }
  };

  return (
    <>
      <Button
        type="button"
        variant="ghost"
        size="icon"
        onClick={() => setOpen(true)}
        className={cn(
          'h-6 w-6 rounded-full text-muted-foreground hover:text-foreground hover:bg-muted/60',
          className,
        )}
        title={`${guide.title} — help`}
        aria-label={`${guide.title} — help`}
      >
        <HelpCircle className="h-3.5 w-3.5" />
      </Button>

      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="max-w-2xl max-h-[82vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>{guide.title}</DialogTitle>
            <DialogDescription>{guide.summary}</DialogDescription>
          </DialogHeader>

          <div className="space-y-4 text-xs">
            {guide.syntax && (
              <div className="space-y-1">
                <div className="font-medium text-foreground">Format</div>
                <code className="block rounded-md border border-border bg-muted/40 px-3 py-2 font-mono text-[11px]">
                  {guide.syntax}
                </code>
              </div>
            )}

            {guide.notes && guide.notes.length > 0 && (
              <ul className="list-disc pl-4 space-y-1 text-muted-foreground">
                {guide.notes.map((note) => (
                  <li key={note}>{note}</li>
                ))}
              </ul>
            )}

            {guide.examples.length > 0 && (
              <div className="space-y-1.5">
                <div className="font-medium text-foreground">
                  Examples {onInsert ? '(click to use)' : ''}
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                  {guide.examples.map((ex) => (
                    <div
                      key={ex.label}
                      className="flex items-center justify-between gap-2 rounded-md border border-border bg-muted/20 px-2.5 py-1.5"
                    >
                      <button
                        type="button"
                        className={cn(
                          'text-left flex-1 min-w-0',
                          onInsert && 'hover:text-accent cursor-pointer',
                        )}
                        onClick={() => {
                          if (onInsert) {
                            onInsert(ex.value);
                            setOpen(false);
                          }
                        }}
                      >
                        <div className="font-medium text-foreground">{ex.label}</div>
                        <div className="font-mono text-[10px] text-muted-foreground truncate" title={ex.value}>
                          {ex.value}
                        </div>
                      </button>
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon"
                        className="h-6 w-6 shrink-0"
                        onClick={() => handleCopy(ex.value)}
                        title="Copy example"
                      >
                        {copiedValue === ex.value ? (
                          <Check className="h-3 w-3 text-emerald-400" />
                        ) : (
                          <Copy className="h-3 w-3" />
                        )}
                      </Button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {guide.axes && guide.axes.length > 0 && (
              <div className="space-y-1.5">
                <div className="font-medium text-foreground">Control Reference &amp; Dose Ranges</div>
                <div className="overflow-x-auto rounded-md border border-border">
                  <table className="w-full text-[11px]">
                    <thead>
                      <tr className="border-b border-border bg-muted/40 text-left text-muted-foreground">
                        <th className="py-1.5 px-2.5">Control ID</th>
                        <th className="py-1.5 px-2.5 whitespace-nowrap">Safe</th>
                        <th className="py-1.5 px-2.5 whitespace-nowrap">Max</th>
                        <th className="py-1.5 px-2.5">Notes</th>
                      </tr>
                    </thead>
                    <tbody>
                      {guide.axes.map((axis) => (
                        <tr key={axis.id} className="border-b border-border/50 last:border-0">
                          <td className="py-1 px-2.5 font-mono text-foreground">{axis.id}</td>
                          <td className="py-1 px-2.5 whitespace-nowrap tabular-nums text-muted-foreground">
                            {axis.safe}
                          </td>
                          <td className="py-1 px-2.5 whitespace-nowrap tabular-nums text-muted-foreground">
                            {axis.max}
                          </td>
                          <td className="py-1 px-2.5 text-muted-foreground">{axis.note ?? '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
