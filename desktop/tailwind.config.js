/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        industrial: {
          bg: "#0d1117",
          surface: "#141922",
          elevated: "#1b222d",
          border: "#283244",
          accent: "#ff6b00",
          "accent-hover": "#ff8533",
          accentHover: "#ff8533",
          ink: "#f1f5f9",
          "ink-muted": "#8b9bb4",
          inkMuted: "#8b9bb4",
          danger: "#ef4444",
          ok: "#10b981",
          warn: "#f59e0b",
        },
      },
      fontFamily: {
        mono: ['"JetBrains Mono"', '"SF Mono"', '"Menlo"', '"Monaco"', 'ui-monospace', 'monospace'],
        sans: ['"Inter"', '"SF Pro Text"', 'system-ui', 'sans-serif'],
      },
      fontSize: {
        'digit': ['0.875rem', { lineHeight: '1.25rem', fontVariantNumeric: 'tabular-nums' }],
      },
      borderRadius: {
        'none': '0',
        'xs': '2px',
      },
    },
  },
  plugins: [],
}
