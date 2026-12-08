import React from 'react';
import {
  AbsoluteFill,
  Audio,
  Easing,
  interpolate,
  Sequence,
  useCurrentFrame,
} from 'remotion';
import timings from './timings.json';

type Tone = 'good' | 'bad' | 'neutral';

type SceneSpec = {
  kicker: string;
  title: string;
  bullets: string[];
  metric: {value: string; label: string; tone: Tone};
  visual:
    | 'constraint'
    | 'cuda'
    | 'check'
    | 'budget'
    | 'curve'
    | 'qsa'
    | 'patch'
    | 'quality'
    | 'rejected'
    | 'gsq'
    | 'exl3'
    | 'kernels'
    | 'repo';
};

const SCENES: SceneSpec[] = [
  {
    kicker: 'THE CONSTRAINT',
    title: '35B MoE · 200K context · one free T4',
    bullets: [
      'Abliterated AtomicChat Qwen4-35B-A3B GGUF',
      '16 GB VRAM, 2 vCPU, 13 GB host RAM',
      'Target: long context with no quality loss',
    ],
    metric: {value: '16 GB', label: 'T4 VRAM', tone: 'neutral'},
    visual: 'constraint',
  },
  {
    kicker: 'THE TRAP',
    title: 'A healthy endpoint running on the CPU',
    bullets: [
      'Colab image ships CUDA 13; binary wants 12.8',
      'CUDA backend is dlopened — it fails silently',
      'HTTP 200 and 204800 context, but 1.2 tok/s',
    ],
    metric: {value: '1.2 tok/s', label: 'silent CPU fallback', tone: 'bad'},
    visual: 'cuda',
  },
  {
    kicker: 'THE FIX',
    title: 'Trust the hardware, not the health check',
    bullets: [
      'Install the matching CUDA 12.8 runtime',
      'nvidia-smi must show ~14 000 MiB after start',
      'Lock the SM clock with nvidia-smi -lgc',
    ],
    metric: {value: '43.1 tok/s', label: 'short context, pinned clock', tone: 'good'},
    visual: 'check',
  },
  {
    kicker: 'THE BUDGET',
    title: 'Quantize the weights, keep the cache clean',
    bullets: [
      'BF16 weights: ~70 GB, impossible on 16 GB',
      'IQ2_XXS: ~2.25 GB of weights read per token',
      'q8_0 KV fits 200K; f16 KV stops near 150K',
    ],
    metric: {value: '2.25 GB', label: 'weights per decoded token', tone: 'neutral'},
    visual: 'budget',
  },
  {
    kicker: 'THE MYSTERY',
    title: 'Depth made decode three times slower',
    bullets: [
      '35 ms/token at 44 tokens, 99.8 ms at 201K',
      'Halving KV precision changed nothing at all',
      'So the KV bytes were never the cost',
    ],
    metric: {value: '99.8 ms', label: 'per token at 201K', tone: 'bad'},
    visual: 'curve',
  },
  {
    kicker: 'THE CAUSE',
    title: 'A dense mask over a sparse attention model',
    bullets: [
      'QSA attends at most 2 048 pooled cells',
      'Selection was compact; the mask was not',
      'Flash attention still scanned every key',
    ],
    metric: {value: '2 048', label: 'cells actually attended', tone: 'neutral'},
    visual: 'qsa',
  },
  {
    kicker: 'THE PATCH',
    title: 'Hand flash attention the selected rows',
    bullets: [
      'QSA_COMPACT_ROWS_V2: compact [n_sel, 1] mask',
      'Prefill untouched; short prompts keep dense path',
      'Gate: rows engage only above 16 384 pool cells',
    ],
    metric: {value: '2.9×', label: '99.8 → 33.9 ms at 201K', tone: 'good'},
    visual: 'patch',
  },
  {
    kicker: 'THE GATE',
    title: 'Measured quality, not assumed quality',
    bullets: [
      '8 / 8 exact short-answer checks',
      'Needle TANGO-7741-ORCHID found at 194 239 tokens',
      'Patched build never slower than stock at any depth',
    ],
    metric: {value: '8 / 8', label: 'exact answers + needle', tone: 'good'},
    visual: 'quality',
  },
  {
    kicker: 'THE REJECTIONS',
    title: 'Every shortcut was measured and declined',
    bullets: [
      'MTP: 0.94× and changed one answer in six',
      'DFlash2: 0.63× and not bit-exact',
      'top-k 2048→128: null; batching costs the window',
    ],
    metric: {value: '0 rejected', label: 'unverified levers shipped', tone: 'good'},
    visual: 'rejected',
  },
  {
    kicker: 'SECOND BUILD',
    title: 'GSQ-RCO IQ2_S through its own cookbook',
    bullets: [
      'Split GGUF plus BF16 n-gram table as file 2',
      '176K at q8_0, 14 419 MiB, 34.71 ms/token',
      'Needle correct at 170 641 tokens',
    ],
    metric: {value: '176K', label: 'working context on T4', tone: 'good'},
    visual: 'gsq',
  },
  {
    kicker: 'EXL3',
    title: 'Correct kernels, incorrect output',
    bullets: [
      'Upstream ExLlamaV3 emulates Turing mma.m16n8k16',
      'HC mixer, experts, norm verified bit-correct',
      'Model loads at 34.6 tok/s but emits garbage',
    ],
    metric: {value: 'corr 1.000', label: 'kernel-level, not end-to-end', tone: 'bad'},
    visual: 'exl3',
  },
  {
    kicker: 'ROOT CAUSE',
    title: 'Two complementary ShortConv kernel faults',
    bullets: [
      'Triton token-major wrong beyond one token',
      'CUDA channel-major wrong at exactly one token',
      'Routing fix staged; end-to-end confirm pending',
    ],
    metric: {value: '2 bugs', label: 'found by unit tests', tone: 'neutral'},
    visual: 'kernels',
  },
  {
    kicker: 'PUBLISHED',
    title: 'The evidence is in the repository',
    bullets: [
      'Patch, stage scripts, kernel tests, JIT cache',
      'Every number tagged measured or read',
      'No API key and no endpoint in the public write-up',
    ],
    metric: {value: 'GitHub', label: 'colab-qwen4-serve', tone: 'good'},
    visual: 'repo',
  },
];

const COLORS = {
  bg: '#080c14',
  panel: 'rgba(18, 27, 42, 0.86)',
  line: 'rgba(120, 160, 210, 0.18)',
  text: '#e8eef7',
  dim: '#93a4bd',
  cyan: '#4fd1c5',
  amber: '#ffb454',
  red: '#ff6b6b',
  green: '#7ee787',
};

const toneColor = (tone: Tone) =>
  tone === 'good' ? COLORS.green : tone === 'bad' ? COLORS.red : COLORS.cyan;

const ease = Easing.out(Easing.cubic);

const appear = (frame: number, delay: number, duration: number) =>
  interpolate(frame, [delay, delay + duration], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: ease,
  });

const Bg: React.FC<{frame: number; total: number}> = ({frame, total}) => {
  const drift = (frame / total) * 100;
  return (
    <AbsoluteFill style={{backgroundColor: COLORS.bg}}>
      <AbsoluteFill
        style={{
          background: `radial-gradient(circle at ${75 - drift * 0.25}% 28%, rgba(40,110,150,0.22), transparent 55%),
                       radial-gradient(circle at 18% 88%, rgba(90,60,150,0.16), transparent 55%)`,
        }}
      />
      <AbsoluteFill
        style={{
          backgroundImage: `linear-gradient(${COLORS.line} 1px, transparent 1px),
                            linear-gradient(90deg, ${COLORS.line} 1px, transparent 1px)`,
          backgroundSize: '80px 80px',
          opacity: 0.35,
        }}
      />
    </AbsoluteFill>
  );
};

const Bar: React.FC<{pct: number; color: string; delay: number; frame: number}> = ({
  pct,
  color,
  delay,
  frame,
}) => (
  <div style={{height: 12, width: '100%', background: 'rgba(255,255,255,0.06)', borderRadius: 6}}>
    <div
      style={{
        height: '100%',
        width: `${pct * appear(frame, delay, 18)}%`,
        background: color,
        borderRadius: 6,
      }}
    />
  </div>
);

const Visual: React.FC<{kind: SceneSpec['visual']; frame: number; tone: Tone}> = ({
  kind,
  frame,
  tone,
}) => {
  const c = toneColor(tone);
  const p = appear(frame, 12, 20);
  if (kind === 'constraint') {
    return (
      <div style={{display: 'flex', gap: 18, marginTop: 26}}>
        {[
          ['35B', 'parameters', '3B active'],
          ['200K', 'context', 'QSA sparse'],
          ['16 GB', 'T4 VRAM', 'free tier'],
        ].map(([a, b, d], i) => (
          <div key={a} className="card" style={{opacity: appear(frame, 10 + i * 6, 14), borderLeft: `3px solid ${c}`}}>
            <div style={{fontSize: 42, fontWeight: 700, color: c}}>{a}</div>
            <div style={{fontSize: 20, color: COLORS.text}}>{b}</div>
            <div style={{fontSize: 15, color: COLORS.dim}}>{d}</div>
          </div>
        ))}
      </div>
    );
  }
  if (kind === 'cuda') {
    return (
      <div style={{display: 'flex', alignItems: 'center', gap: 24, marginTop: 30}}>
        <div className="card" style={{opacity: p, borderColor: COLORS.red}}>
          <div style={{fontSize: 26, color: COLORS.red}}>CUDA 13</div>
          <div style={{color: COLORS.dim}}>shipped by the image</div>
        </div>
        <div style={{fontSize: 40, color: COLORS.dim, opacity: p}}>≠</div>
        <div className="card" style={{opacity: p, borderColor: COLORS.green}}>
          <div style={{fontSize: 26, color: COLORS.green}}>CUDA 12.8</div>
          <div style={{color: COLORS.dim}}>linked by the binary</div>
        </div>
      </div>
    );
  }
  if (kind === 'check') {
    return (
      <div style={{marginTop: 28, opacity: p}}>
        <div className="mono" style={{color: COLORS.green, fontSize: 24}}>✓ GPU0 14 073 MiB / 15 360 MiB</div>
        <div className="mono" style={{color: COLORS.green, fontSize: 24, marginTop: 10}}>✓ eval time = 23.2 ms / token</div>
        <div className="mono" style={{color: COLORS.red, fontSize: 24, marginTop: 10}}>✗ 0 MiB and 750 ms/token = CPU</div>
      </div>
    );
  }
  if (kind === 'budget') {
    return (
      <div style={{marginTop: 26, width: 700, opacity: p}}>
        <div style={{color: COLORS.dim, marginBottom: 8}}>weights</div>
        <Bar pct={1} color={COLORS.red} delay={14} frame={frame} />
        <div style={{color: COLORS.dim, margin: '14px 0 8px'}}>IQ2_XXS per token</div>
        <Bar pct={0.32} color={COLORS.cyan} delay={20} frame={frame} />
        <div style={{color: COLORS.dim, margin: '14px 0 8px'}}>q8_0 KV @ 200K</div>
        <Bar pct={0.37} color={COLORS.green} delay={26} frame={frame} />
      </div>
    );
  }
  if (kind === 'curve') {
    return (
      <div style={{marginTop: 22, opacity: p}}>
        <svg width={720} height={180} viewBox="0 0 720 180">
          <path d="M10 150 C 260 140, 430 95, 700 30" stroke={COLORS.red} strokeWidth={5} fill="none" />
          <circle cx={700} cy={30} r={9} fill={COLORS.red} />
        </svg>
        <div className="mono" style={{color: COLORS.dim}}>44 tok → 201K tok</div>
      </div>
    );
  }
  if (kind === 'qsa') {
    const cells = Array.from({length: 56}, (_, i) => i);
    return (
      <div style={{marginTop: 24, opacity: p}}>
        <div style={{display: 'grid', gridTemplateColumns: 'repeat(14, 14px)', gap: 6, width: 300}}>
          {cells.map((i) => (
            <div
              key={i}
              style={{
                width: 14,
                height: 14,
                borderRadius: 3,
                background: i % 7 === 0 ? COLORS.cyan : 'rgba(255,255,255,0.07)',
              }}
            />
          ))}
        </div>
        <div style={{color: COLORS.dim, marginTop: 14}}>2 048 live cells out of 200K keys</div>
      </div>
    );
  }
  if (kind === 'patch') {
    return (
      <div style={{marginTop: 26, display: 'flex', gap: 30, alignItems: 'center'}}>
        <div className="card" style={{opacity: p, borderColor: COLORS.red}}>
          <div style={{fontSize: 38, color: COLORS.red}}>99.8 ms</div>
          <div style={{color: COLORS.dim}}>dense mask</div>
        </div>
        <div style={{fontSize: 44, color: COLORS.cyan, opacity: p}}>→</div>
        <div className="card" style={{opacity: appear(frame, 20, 14), borderColor: COLORS.green}}>
          <div style={{fontSize: 38, color: COLORS.green}}>33.9 ms</div>
          <div style={{color: COLORS.dim}}>compact rows</div>
        </div>
      </div>
    );
  }
  if (kind === 'quality') {
    return (
      <div style={{marginTop: 26, opacity: p}}>
        {['8/8 exact answers', 'needle @ 194 239', 'never slower vs stock'].map((s, i) => (
          <div key={s} className="mono" style={{color: COLORS.green, fontSize: 25, marginBottom: 12, opacity: appear(frame, 10 + i * 6, 12)}}>
            ✓ {s}
          </div>
        ))}
      </div>
    );
  }
  if (kind === 'rejected') {
    return (
      <div style={{marginTop: 22, opacity: p}}>
        {[['MTP', '0.94×', 'inexact'], ['DFlash2', '0.63×', 'inexact'], ['top-k cut', '1.00×', 'null']].map((row, i) => (
          <div key={row[0]} style={{display: 'flex', gap: 18, marginBottom: 14, opacity: appear(frame, 10 + i * 6, 12)}}>
            <div style={{width: 170, fontSize: 24}}>{row[0]}</div>
            <div className="mono" style={{width: 130, color: COLORS.red, fontSize: 24}}>{row[1]}</div>
            <div style={{color: COLORS.dim, fontSize: 22}}>{row[2]}</div>
          </div>
        ))}
      </div>
    );
  }
  if (kind === 'gsq') {
    return (
      <div style={{marginTop: 24, opacity: p}}>
        <div className="mono" style={{fontSize: 23, color: COLORS.green}}>GGUF 00001 + ngram 00002 (BF16)</div>
        <div className="mono" style={{fontSize: 23, color: COLORS.text, marginTop: 12}}>176K · q8_0 · ub 256 · 14 419 MiB</div>
        <div className="mono" style={{fontSize: 23, color: COLORS.cyan, marginTop: 12}}>34.71 ms/tok at 170 641 tokens</div>
      </div>
    );
  }
  if (kind === 'exl3') {
    return (
      <div style={{marginTop: 24, opacity: p}}>
        <div style={{color: COLORS.green, fontSize: 24, marginBottom: 12}}>✓ HC mixer · ✓ experts · ✓ norm · ✓ GDN</div>
        <div style={{color: COLORS.dim, fontSize: 20, marginBottom: 12}}>all bit-correct against reference decoders</div>
        <div style={{color: COLORS.red, fontSize: 30}}>but output: “A &quot; &quot; &quot; &quot; %”</div>
      </div>
    );
  }
  if (kind === 'kernels') {
    return (
      <div style={{marginTop: 24, opacity: p}}>
        <div className="mono" style={{color: COLORS.red, fontSize: 22, marginBottom: 12}}>token-major, seq &gt; 1 → corr 0.02</div>
        <div className="mono" style={{color: COLORS.red, fontSize: 22, marginBottom: 12}}>channel-major, seq = 1 → corr 0.025</div>
        <div className="mono" style={{color: COLORS.green, fontSize: 22}}>route by seqlen → each path correct</div>
      </div>
    );
  }
  if (kind === 'repo') {
    return (
      <div style={{marginTop: 26, opacity: p}}>
        <div className="mono" style={{color: COLORS.green, fontSize: 25}}>ZachDreamZ / colab-qwen4-serve</div>
        <div style={{color: COLORS.dim, fontSize: 21, marginTop: 14}}>patch · stage scripts · unit tests · JIT release</div>
        <div style={{color: COLORS.amber, fontSize: 21, marginTop: 10}}>key withheld · endpoint withheld</div>
      </div>
    );
  }
  return null;
};

const Scene: React.FC<{spec: SceneSpec; frame: number; duration: number; index: number}> = ({
  spec,
  frame,
  duration,
  index,
}) => {
  const fadeIn = appear(frame, 0, 10);
  const fadeOut = interpolate(frame, [duration - 10, duration], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const opacity = fadeIn * fadeOut;
  const shift = interpolate(frame, [0, 16], [26, 0], {
    extrapolateRight: 'clamp',
    easing: ease,
  }) as number;

  return (
    <AbsoluteFill style={{opacity}}>
      <Bg frame={frame} total={duration} />
      <div style={{position: 'absolute', left: 110, top: 78, right: 110, bottom: 90}}>
        <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'center'}}>
          <div className="mono" style={{color: COLORS.cyan, fontSize: 22, letterSpacing: 3}}>
            {spec.kicker}
          </div>
          <div className="mono" style={{color: COLORS.dim, fontSize: 20}}>
            {String(index + 1).padStart(2, '0')} / {SCENES.length}
          </div>
        </div>

        <div style={{display: 'flex', gap: 90, marginTop: 74}}>
          <div style={{flex: 1.35, transform: `translateY(${shift}px)`}}>
            <div style={{fontSize: 62, fontWeight: 750, lineHeight: 1.08, color: COLORS.text, maxWidth: 940}}>
              {spec.title}
            </div>
            <div style={{marginTop: 42}}>
              {spec.bullets.map((b, i) => (
                <div
                  key={b}
                  style={{
                    display: 'flex',
                    gap: 16,
                    fontSize: 29,
                    color: COLORS.dim,
                    marginBottom: 20,
                    opacity: appear(frame, 8 + i * 8, 14),
                  }}
                >
                  <span style={{color: toneColor(spec.metric.tone)}}>—</span>
                  <span>{b}</span>
                </div>
              ))}
            </div>
            <Visual kind={spec.visual} frame={frame} tone={spec.metric.tone} />
          </div>

          <div
            className="card"
            style={{
              width: 460,
              alignSelf: 'flex-start',
              borderTop: `4px solid ${toneColor(spec.metric.tone)}`,
              opacity: appear(frame, 6, 16),
              transform: `translateY(${shift}px)`,
            }}
          >
            <div style={{fontSize: 64, fontWeight: 800, color: toneColor(spec.metric.tone), lineHeight: 1}}>
              {spec.metric.value}
            </div>
            <div style={{fontSize: 24, color: COLORS.dim, marginTop: 18}}>{spec.metric.label}</div>
          </div>
        </div>
      </div>

      <div
        style={{
          position: 'absolute',
          left: 0,
          bottom: 0,
          height: 6,
          width: `${(frame / duration) * 100}%`,
          background: COLORS.cyan,
        }}
      />
    </AbsoluteFill>
  );
};

export const QwenVideo: React.FC<{audioSrc?: string}> = ({audioSrc}) => {
  const frame = useCurrentFrame();
  const fps = timings.fps;

  return (
    <AbsoluteFill style={{backgroundColor: COLORS.bg, color: COLORS.text}}>
      <Audio src={audioSrc ?? 'narration.m4a'} />
      {SCENES.map((spec, i) => {
        const scene = timings.scenes[i];
        const from = Math.round(scene.start * fps);
        const dur = Math.round((scene.end - scene.start) * fps);
        return (
          <Sequence key={i} from={from} durationInFrames={dur}>
            <Scene spec={spec} frame={frame - from} duration={dur} index={i} />
          </Sequence>
        );
      })}
    </AbsoluteFill>
  );
};
