import { useId, useMemo, useState } from "react";
import { buildHistogramCaption, type ChannelHistogram } from "../analysis/channelForensics";
import "./HistogramChart.css";

export type HistogramChannelId = "luma" | "r" | "g" | "b";

export type HistogramChartProps = {
  histogram: ChannelHistogram;
  /** Optional initial active channels (defaults to all 4: Luminance, Red, Green, Blue). */
  defaultChannels?: readonly HistogramChannelId[];
  /** Compact density when embedded in smaller containers. */
  compact?: boolean;
};

const ALL_CHANNELS: readonly HistogramChannelId[] = ["luma", "r", "g", "b"];

const CHANNEL_META: readonly {
  id: HistogramChannelId;
  label: string;
  shortLabel: string;
}[] = [
  { id: "luma", label: "Luminance", shortLabel: "Y" },
  { id: "r", label: "Red", shortLabel: "R" },
  { id: "g", label: "Green", shortLabel: "G" },
  { id: "b", label: "Blue", shortLabel: "B" },
];

const SVG_HEIGHT = 100;
const PLOT_HEIGHT = 94;

function buildChannelPaths(bins: Uint32Array, yMax: number): { area: string; stroke: string } {
  const safeMax = yMax > 0 ? yMax : 1;
  const strokeParts: string[] = new Array<string>(256);

  for (let i = 0; i < 256; i += 1) {
    const count = bins[i] ?? 0;
    const ratio = Math.min(1, count / safeMax);
    const y = (SVG_HEIGHT - ratio * PLOT_HEIGHT).toFixed(2);
    strokeParts[i] = i === 0 ? `M0 ${y}` : `L${i} ${y}`;
  }

  const stroke = strokeParts.join(" ");
  const area = `M0 ${SVG_HEIGHT} ${stroke.replace(/^M/, "L")} L255 ${SVG_HEIGHT} Z`;
  return { area, stroke };
}

function computeDisplayScale(
  histogram: ChannelHistogram,
  active: ReadonlySet<HistogramChannelId>,
): number {
  let absMax = 0;
  let interiorMax = 0;

  for (const ch of ALL_CHANNELS) {
    if (!active.has(ch)) continue;
    const bins = histogram.bins[ch];
    for (let i = 0; i < 256; i += 1) {
      const count = bins[i] ?? 0;
      if (count > absMax) absMax = count;
      if (i > 0 && i < 255 && count > interiorMax) interiorMax = count;
    }
  }

  if (interiorMax > 0 && absMax > interiorMax * 3) {
    return interiorMax * 1.15;
  }
  return Math.max(1, absMax);
}

export function HistogramChart({
  histogram,
  defaultChannels = ALL_CHANNELS,
  compact = false,
}: HistogramChartProps) {
  const titleId = useId();
  const descId = useId();

  const [activeChannels, setActiveChannels] = useState<ReadonlySet<HistogramChannelId>>(() => {
    const initial = new Set<HistogramChannelId>(
      defaultChannels.length > 0 ? defaultChannels : ALL_CHANNELS,
    );
    return initial;
  });

  const toggleChannel = (id: HistogramChannelId) => {
    setActiveChannels((prev) => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
        // Never leave the chart completely empty; toggling off the sole channel restores all 4.
        if (next.size === 0) {
          return new Set(ALL_CHANNELS);
        }
      } else {
        next.add(id);
      }
      return next;
    });
  };

  const scaleMax = useMemo(
    () => computeDisplayScale(histogram, activeChannels),
    [histogram, activeChannels],
  );

  const channelPaths = useMemo(() => {
    const map: Partial<Record<HistogramChannelId, { area: string; stroke: string }>> = {};
    for (const ch of ALL_CHANNELS) {
      if (activeChannels.has(ch)) {
        map[ch] = buildChannelPaths(histogram.bins[ch], scaleMax);
      }
    }
    return map;
  }, [histogram, activeChannels, scaleMax]);

  const caption = useMemo(() => buildHistogramCaption(histogram), [histogram]);

  const shadowPct = (histogram.clipping.shadowFraction * 100).toFixed(1);
  const highlightPct = (histogram.clipping.highlightFraction * 100).toFixed(1);
  const hasShadowClip = histogram.clipping.shadowFraction >= 0.05;
  const hasHighlightClip = histogram.clipping.highlightFraction >= 0.05;
  const hasCombGaps =
    histogram.clipping.activeLumaSpan >= 32 && histogram.clipping.interiorCombGaps >= 12;

  const activeNames = CHANNEL_META.filter((c) => activeChannels.has(c.id))
    .map((c) => c.label)
    .join(", ");

  return (
    <section
      className={`histogram-card${compact ? " histogram-card-compact" : ""}`}
      aria-labelledby={titleId}
    >
      <div className="histogram-head">
        <div className="histogram-title-wrap">
          <h5 id={titleId} className="histogram-title">
            Tone &amp; Colour Histogram
          </h5>
          <span className="histogram-meta">256 levels · RGB &amp; Luminance</span>
        </div>

        <div className="histogram-pills" role="group" aria-label="Histogram channels">
          {CHANNEL_META.map((ch) => {
            const pressed = activeChannels.has(ch.id);
            return (
              <button
                key={ch.id}
                type="button"
                className="histogram-pill"
                data-channel={ch.id}
                aria-pressed={pressed}
                onClick={() => toggleChannel(ch.id)}
              >
                <span className="histogram-pill-dot" data-channel={ch.id} aria-hidden="true" />
                <span>{ch.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="histogram-plot-wrap">
        <svg
          className="histogram-svg"
          viewBox="0 0 256 100"
          preserveAspectRatio="none"
          role="img"
          aria-labelledby={titleId}
          aria-describedby={descId}
        >
          <title id={`${titleId}-svg`}>RGB and Luminance histogram</title>
          <desc id={descId}>
            {`Showing ${activeNames}. Mean brightness ${Math.round(histogram.mean.luma)} out of 255. Shadow clipping ${shadowPct} percent, highlight clipping ${highlightPct} percent, ${histogram.clipping.interiorCombGaps} empty tone levels.`}
          </desc>

          <line x1="64" y1="0" x2="64" y2="100" className="histogram-grid-line" />
          <line x1="128" y1="0" x2="128" y2="100" className="histogram-grid-line" />
          <line x1="192" y1="0" x2="192" y2="100" className="histogram-grid-line" />

          {ALL_CHANNELS.map((ch) => {
            const path = channelPaths[ch];
            if (!path) return null;
            return (
              <g key={ch} className={`histogram-series histogram-series-${ch}`}>
                <path d={path.area} className={`histogram-area histogram-area-${ch}`} />
                <path
                  d={path.stroke}
                  className={`histogram-line histogram-line-${ch}`}
                  vectorEffect="non-scaling-stroke"
                />
              </g>
            );
          })}
        </svg>

        <div className="histogram-axis" aria-hidden="true">
          <span>0 · Shadows</span>
          <span>128 · Midtones</span>
          <span>255 · Highlights</span>
        </div>
      </div>

      <dl className="histogram-stats">
        <div className="histogram-stat" data-alert={hasShadowClip ? "true" : undefined}>
          <dt>Shadow clip (0)</dt>
          <dd>{shadowPct}%</dd>
        </div>
        <div className="histogram-stat" data-alert={hasHighlightClip ? "true" : undefined}>
          <dt>Highlight clip (255)</dt>
          <dd>{highlightPct}%</dd>
        </div>
        <div className="histogram-stat">
          <dt>Mean brightness</dt>
          <dd>{Math.round(histogram.mean.luma)} / 255</dd>
        </div>
        <div className="histogram-stat" data-alert={hasCombGaps ? "true" : undefined}>
          <dt>Tone gaps</dt>
          <dd>
            {histogram.clipping.interiorCombGaps === 0
              ? "None"
              : `${histogram.clipping.interiorCombGaps} bins`}
          </dd>
        </div>
      </dl>

      <p className="histogram-caption">{caption}</p>
    </section>
  );
}
