/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        navy: {
          950: '#070F1E',
          900: '#0F172A',
          800: '#1E293B',
          700: '#334155',
        },
        clinical: {
          bg: '#F4F8FC',
          card: '#FFFFFF',
          border: '#E2E8F0',
          softblue: '#EFF6FF',
          cyan: '#0891B2',
          teal: '#0D9488',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      boxShadow: {
        card: '0 1px 3px rgba(15, 23, 42, 0.06), 0 8px 24px -4px rgba(15, 23, 42, 0.05)',
        elevated: '0 12px 32px -8px rgba(8, 145, 178, 0.14)',
      },
    },
  },
  plugins: [],
}
