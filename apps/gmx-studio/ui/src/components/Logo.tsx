// SPDX-License-Identifier: LGPL-2.1-or-later
// The mark, as a component, so that the sidebar and the connect page draw the same thing
// the application's own icon is cut from (`public/logo.svg`, and the icons beside the
// desktop shell). Inline rather than an <img>, so it is sharp at any size, costs no
// request, and carries its own title for anyone reading with their ears.

export interface LogoProps {
  /** Its side in pixels. */
  size?: number;
  /** What it is called where it is read aloud; empty hides it from a screen reader. */
  title?: string;
}

export function Logo({ size = 32, title = "GROMACS-RS Studio" }: LogoProps) {
  return (
    <svg
      viewBox="0 0 512 512"
      width={size}
      height={size}
      role={title ? "img" : "presentation"}
      aria-label={title || undefined}
      aria-hidden={title ? undefined : true}
    >
      <defs>
        <linearGradient id="gmx-logo-tile" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#1d4ed8" />
          <stop offset="1" stopColor="#0b2a6f" />
        </linearGradient>
        <linearGradient id="gmx-logo-trail" x1="0" y1="1" x2="1" y2="0">
          <stop offset="0" stopColor="#7cc5ff" stopOpacity="0" />
          <stop offset="1" stopColor="#7cc5ff" stopOpacity="0.95" />
        </linearGradient>
      </defs>
      <rect width="512" height="512" rx="112" fill="url(#gmx-logo-tile)" />
      <path
        d="M70 396 C 150 372, 196 300, 250 238 C 306 174, 372 142, 440 126"
        fill="none"
        stroke="url(#gmx-logo-trail)"
        strokeWidth="16"
        strokeLinecap="round"
      />
      <g stroke="#dbe8ff" strokeWidth="22" strokeLinecap="round" opacity="0.92">
        <line x1="256" y1="186" x2="160" y2="344" />
        <line x1="256" y1="186" x2="352" y2="344" />
        <line x1="160" y1="344" x2="352" y2="344" />
      </g>
      <circle cx="256" cy="186" r="62" fill="#ffffff" />
      <circle cx="256" cy="186" r="30" fill="#2563eb" />
      <circle cx="160" cy="344" r="44" fill="#9bd1ff" />
      <circle cx="352" cy="344" r="44" fill="#9bd1ff" />
    </svg>
  );
}
