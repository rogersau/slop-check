import type { SVGProps } from "react";

type IconProps = SVGProps<SVGSVGElement>;

function Icon({ children, ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.9}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      {...props}
    >
      {children}
    </svg>
  );
}

/** Sunny smiling sun mark */
export function BrandMark(props: IconProps) {
  return (
    <svg viewBox="0 0 32 32" aria-hidden="true" {...props}>
      <g stroke="currentColor" strokeWidth={2} strokeLinecap="round">
        <circle cx="16" cy="16" r="10" fill="#ffcf3e" stroke="#322419" />
        {[0, 36, 72, 108, 144, 180, 216, 252, 288, 324].map((deg) => (
          <path key={deg} transform={`rotate(${deg} 16 16)`} d="M16 1v2" />
        ))}
        <path d="M13 14v1m6-1v1m-6 3q3 4 6 0" stroke="#322419" fill="none" />
      </g>
    </svg>
  );
}

/** Hand-drawn coral swoosh under "involved?" */
export function CoralUnderline(props: IconProps) {
  return (
    <svg viewBox="0 0 246 17" aria-hidden="true" {...props}>
      <path
        d="M4 13Q87-3 241 8Q113 6 38 15"
        fill="none"
        stroke="currentColor"
        strokeWidth={4}
        strokeLinecap="round"
      />
    </svg>
  );
}

/** Sunny waving golden folder mascot */
export function SunnyMascot(props: IconProps) {
  return (
    <svg viewBox="0 0 278 230" aria-hidden="true" {...props}>
      <g
        fill="none"
        stroke="#322419"
        strokeWidth={4.6}
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        <path d="M96 161l-3 45m88-48 3 43" stroke="var(--ink)" strokeWidth={7} />
        <path
          d="M95 212H59q6-20 33-13Zm86-4 37-7q-7-17-36-5z"
          fill="var(--ink)"
          stroke="var(--ink)"
        />
        <g transform="rotate(-9 133 115)">
          <path d="M39 149V51q0-12 12-12h51l19 17h99q12 0 12 12v92H50z" fill="#ef932c" />
          <g transform="rotate(17 150 90)">
            <rect x="94" y="27" width="117" height="103" rx="6" fill="#fffdef" />
            <path d="M104 38h97v74h-97z" fill="#a1d7ed" stroke="none" />
            <circle cx="129" cy="56" r="12" stroke="none" fill="#ff734a" />
            <path d="M104 93l32-26 19 16 23-30 23 23v37h-97" fill="#5d9956" stroke="none" />
          </g>
          <path
            d="M43 161 29 86q-2-11 11-11h190q10 0 9 11l-6 79q-1 14-16 14H61q-15 0-18-18"
            fill="#ffd43b"
          />
          <path d="M39 90q-1-7 8-7h99" stroke="#fff299" strokeWidth={6} />
          <g fill="#322419" stroke="none">
            <ellipse cx="111" cy="119" rx="5" ry="10" />
            <ellipse cx="161" cy="119" rx="5" ry="10" />
          </g>
          <path d="M117 135q19 24 39 0" />
          <path d="M89 131h10m75 0h10" stroke="#ff8950" strokeWidth={9} />
        </g>
        <path d="M41 129q-25 16-21 36m212-59q20 2 26-29" stroke="var(--ink)" strokeWidth={6} />
        <path
          d="M13 180q-13-12 5-22 17-3 13 13-1 4-6 0-4 17-12 9zm239-99q-17-12-11-18 4-4 9 4-5-22 2-22 5 0 6 14 4-17 10-13 5 2-2 18 9-10 10-3 1 10-13 21z"
          fill="#fffdfa"
          strokeWidth={3.6}
        />
        <path d="M42 40 29 28m31 2L56 14m-25 43-17-4m209-31 5-11m8 20 10-7" stroke="var(--coral)" />
      </g>
    </svg>
  );
}

export function PictureIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <rect x="3" y="4" width="18" height="16" rx="3" />
      <circle cx="9" cy="9" r="1.6" />
      <path d="m4 18 5-5 3 3 4-5 5 6" />
    </Icon>
  );
}

export function UploadIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M12 15V4" />
      <path d="m7.5 8.5 4.5-4.5 4.5 4.5" />
      <path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" />
    </Icon>
  );
}

export function ArrowUpRightIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M6 18 18 6" />
      <path d="M8 6h10v10" />
    </Icon>
  );
}

export function LinkIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M10 13a5 5 0 0 0 7.07 0l2.12-2.12a5 5 0 0 0-7.07-7.07L10.7 5.2" />
      <path d="M14 11a5 5 0 0 0-7.07 0L4.8 13.12a5 5 0 0 0 7.07 7.07l1.4-1.4" />
    </Icon>
  );
}

export function LockIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <rect x="5" y="10.5" width="14" height="10" rx="2.5" />
      <path d="M8 10.5V7.5a4 4 0 0 1 8 0v3" />
    </Icon>
  );
}

export function DownloadIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M12 4v11" />
      <path d="m7.5 10.5 4.5 4.5 4.5-4.5" />
      <path d="M4 18v1a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-1" />
    </Icon>
  );
}

export function RefreshIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M20 12a8 8 0 1 1-2.34-5.66" />
      <path d="M20 4v5h-5" />
    </Icon>
  );
}

export function InfoIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 10.5v5.5" />
      <circle cx="12" cy="7.5" r="0.6" fill="currentColor" stroke="none" />
    </Icon>
  );
}

export function AlertIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M12 3.5 21 19a1.5 1.5 0 0 1-1.3 2.25H4.3A1.5 1.5 0 0 1 3 19l9-15.5Z" />
      <path d="M12 9.5v4.5" />
      <circle cx="12" cy="17" r="0.6" fill="currentColor" stroke="none" />
    </Icon>
  );
}

export function FileIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M14 3.5H7a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8.5L14 3.5Z" />
      <path d="M14 3.5V8.5h5" />
    </Icon>
  );
}

export function PinIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M12 21s-6-5.6-6-10.5a6 6 0 1 1 12 0C18 15.4 12 21 12 21Z" />
      <circle cx="12" cy="10.5" r="2.2" />
    </Icon>
  );
}

export function CompareIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <rect x="3" y="5" width="7" height="14" rx="1.5" />
      <rect x="14" y="5" width="7" height="14" rx="1.5" />
    </Icon>
  );
}

export function PlusIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M12 5v14M5 12h14" />
    </Icon>
  );
}

export function SunIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2.5v2M12 19.5v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2.5 12h2M19.5 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
    </Icon>
  );
}

export function MoonIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M20.2 14.5A8.2 8.2 0 1 1 9.5 3.8a6.8 6.8 0 0 0 10.7 10.7Z" />
    </Icon>
  );
}

export function AutoThemeIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M12 3.5a8.5 8.5 0 0 0 0 17V3.5Z" fill="currentColor" stroke="none" />
    </Icon>
  );
}

export function CheckIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <circle cx="12" cy="12" r="9" />
      <path d="m8.5 12.2 2.3 2.3 4.7-4.8" />
    </Icon>
  );
}

export function ShieldIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M12 3 5 6v6c0 4.5 3 7.7 7 9 4-1.3 7-4.5 7-9V6l-7-3Z" />
      <path d="m9.2 12.2 1.9 1.9 3.8-4" />
    </Icon>
  );
}

export function EyeIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M2.5 12s3.5-6 9.5-6 9.5 6 9.5 6-3.5 6-9.5 6-9.5-6-9.5-6Z" />
      <circle cx="12" cy="12" r="2.8" />
    </Icon>
  );
}

export function SlidersIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <path d="M4 7h10M18 7h2M4 12h4M12 12h8M4 17h8M16 17h4" />
      <circle cx="16" cy="7" r="2" />
      <circle cx="10" cy="12" r="2" />
      <circle cx="14" cy="17" r="2" />
    </Icon>
  );
}

export function CopyIcon(props: IconProps) {
  return (
    <Icon {...props}>
      <rect x="9" y="9" width="11" height="11" rx="2" />
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
    </Icon>
  );
}
