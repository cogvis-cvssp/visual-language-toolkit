/** @type {import('tailwindcss').Config} */
export default {
  darkMode: ['class'],
  content: [
    './index.html',
    './src/**/*.{js,ts,jsx,tsx}',
  ],
  theme: {
    // Override default border-radius to be sharp
    borderRadius: {
      none: '0px',
      sm: '1px',
      DEFAULT: '2px',
      md: '2px',
      lg: '2px',
      xl: '2px',
      '2xl': '2px',
      '3xl': '2px',
      full: '9999px', // Keep full for circles/pills
    },
    extend: {
      // Font families
      fontFamily: {
        sans: ['DM Sans', 'system-ui', '-apple-system', 'BlinkMacSystemFont', 'Segoe UI', 'Roboto', 'sans-serif'],
        mono: ['IBM Plex Mono', 'JetBrains Mono', 'Fira Code', 'SF Mono', 'Menlo', 'Monaco', 'Consolas', 'monospace'],
      },

      // Tight spacing scale (2/4/6/8 focused)
      spacing: {
        '0.5': '2px',
        '1': '4px',
        '1.5': '6px',
        '2': '8px',
        '2.5': '10px',
        '3': '12px',
        '3.5': '14px',
        '4': '16px',
        '5': '20px',
        '6': '24px',
        '7': '28px',
        '8': '32px',
        '9': '36px',
        '10': '40px',
        '11': '44px',
        '12': '48px',
        '14': '56px',
        '16': '64px',
        '18': '72px',
        '20': '80px',
        '24': '96px',
      },

      // Colors from CSS variables
      colors: {
        border: 'hsl(var(--border))',
        'border-strong': 'hsl(var(--border-strong))',
        input: 'hsl(var(--input))',
        ring: 'hsl(var(--ring))',
        background: 'hsl(var(--background))',
        foreground: 'hsl(var(--foreground))',
        primary: {
          DEFAULT: 'hsl(var(--primary))',
          foreground: 'hsl(var(--primary-foreground))',
        },
        secondary: {
          DEFAULT: 'hsl(var(--secondary))',
          foreground: 'hsl(var(--secondary-foreground))',
        },
        destructive: {
          DEFAULT: 'hsl(var(--destructive))',
          foreground: 'hsl(var(--destructive-foreground))',
        },
        success: {
          DEFAULT: 'hsl(var(--success))',
          foreground: 'hsl(var(--success-foreground))',
        },
        warning: {
          DEFAULT: 'hsl(var(--warning))',
          foreground: 'hsl(var(--warning-foreground))',
        },
        info: {
          DEFAULT: 'hsl(var(--info))',
          foreground: 'hsl(var(--info-foreground))',
        },
        muted: {
          DEFAULT: 'hsl(var(--muted))',
          foreground: 'hsl(var(--muted-foreground))',
        },
        accent: {
          DEFAULT: 'hsl(var(--accent))',
          foreground: 'hsl(var(--accent-foreground))',
        },
        popover: {
          DEFAULT: 'hsl(var(--popover))',
          foreground: 'hsl(var(--popover-foreground))',
        },
        card: {
          DEFAULT: 'hsl(var(--card))',
          foreground: 'hsl(var(--card-foreground))',
        },
        // Tool category colors
        tool: {
          extraction: 'hsl(var(--tool-extraction))',
          analysis: 'hsl(var(--tool-analysis))',
          processing: 'hsl(var(--tool-processing))',
          io: 'hsl(var(--tool-io))',
          glossing: 'hsl(var(--tool-glossing))',
        },
        // Chart colors
        chart: {
          1: 'hsl(var(--chart-1))',
          2: 'hsl(var(--chart-2))',
          3: 'hsl(var(--chart-3))',
          4: 'hsl(var(--chart-4))',
          5: 'hsl(var(--chart-5))',
          6: 'hsl(var(--chart-6))',
        },
        // Segmentation colors
        segment: {
          gt: {
            DEFAULT: 'hsl(var(--segment-gt))',
            hover: 'hsl(var(--segment-gt-hover))',
            selected: 'hsl(var(--segment-gt-selected))',
            muted: 'hsl(var(--segment-gt-muted))',
            foreground: 'hsl(var(--segment-gt-foreground))',
          },
          pred: {
            DEFAULT: 'hsl(var(--segment-pred))',
            hover: 'hsl(var(--segment-pred-hover))',
            selected: 'hsl(var(--segment-pred-selected))',
            muted: 'hsl(var(--segment-pred-muted))',
            foreground: 'hsl(var(--segment-pred-foreground))',
          },
          user: {
            DEFAULT: 'hsl(var(--segment-user))',
            hover: 'hsl(var(--segment-user-hover))',
            selected: 'hsl(var(--segment-user-selected))',
            muted: 'hsl(var(--segment-user-muted))',
            foreground: 'hsl(var(--segment-user-foreground))',
          },
        },
      },

      // Deep shadows for dark mode + amber glow
      boxShadow: {
        'sm': '0 1px 3px 0 rgb(0 0 0 / 0.3)',
        'DEFAULT': '0 2px 4px 0 rgb(0 0 0 / 0.35), 0 1px 2px -1px rgb(0 0 0 / 0.2)',
        'md': '0 4px 8px -2px rgb(0 0 0 / 0.4), 0 2px 4px -2px rgb(0 0 0 / 0.2)',
        'lg': '0 8px 16px -4px rgb(0 0 0 / 0.45), 0 4px 6px -4px rgb(0 0 0 / 0.2)',
        'xl': '0 12px 24px -6px rgb(0 0 0 / 0.5), 0 6px 10px -4px rgb(0 0 0 / 0.2)',
        'glow': '0 0 20px -4px hsl(38 92% 58% / 0.4)',
        'sharp': '2px 2px 0 0 hsl(var(--border))',
        'sharp-sm': '1px 1px 0 0 hsl(var(--border))',
        'sharp-lg': '3px 3px 0 0 hsl(var(--border))',
        'inner': 'inset 0 1px 2px 0 rgb(0 0 0 / 0.15)',
        'none': '0 0 #0000',
      },

      // Comfortable font sizes for research use
      fontSize: {
        'xs': ['12px', { lineHeight: '1.4' }],
        'sm': ['14px', { lineHeight: '1.5' }],
        'base': ['15px', { lineHeight: '1.6' }],
        'lg': ['17px', { lineHeight: '1.5' }],
        'xl': ['20px', { lineHeight: '1.4' }],
        '2xl': ['24px', { lineHeight: '1.3' }],
        '3xl': ['30px', { lineHeight: '1.3' }],
        '4xl': ['36px', { lineHeight: '1.2' }],
        '5xl': ['48px', { lineHeight: '1.1' }],
      },

      // Custom animations
      animation: {
        'fade-in': 'fadeIn 200ms ease-out',
        'slide-up': 'slideUp 200ms ease-out',
        'slide-down': 'slideDown 200ms ease-out',
        'slide-left': 'slideLeft 200ms ease-out',
        'slide-right': 'slideRight 200ms ease-out',
        'scale-in': 'scaleIn 200ms ease-out',
        'glow-pulse': 'glowPulse 2s ease-in-out infinite',
        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'slide': 'slide 1s ease-in-out infinite',
      },

      keyframes: {
        fadeIn: {
          '0%': { opacity: '0' },
          '100%': { opacity: '1' },
        },
        slideUp: {
          '0%': { opacity: '0', transform: 'translateY(4px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
        slideDown: {
          '0%': { opacity: '0', transform: 'translateY(-4px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
        slideLeft: {
          '0%': { opacity: '0', transform: 'translateX(4px)' },
          '100%': { opacity: '1', transform: 'translateX(0)' },
        },
        slideRight: {
          '0%': { opacity: '0', transform: 'translateX(-4px)' },
          '100%': { opacity: '1', transform: 'translateX(0)' },
        },
        scaleIn: {
          '0%': { opacity: '0', transform: 'scale(0.95)' },
          '100%': { opacity: '1', transform: 'scale(1)' },
        },
        glowPulse: {
          '0%, 100%': { boxShadow: '0 0 20px -4px hsl(38 92% 58% / 0.2)' },
          '50%': { boxShadow: '0 0 20px -4px hsl(38 92% 58% / 0.6)' },
        },
        slide: {
          '0%': { transform: 'translateX(-100%)' },
          '100%': { transform: 'translateX(200%)' },
        },
      },

      // Transition timing
      transitionDuration: {
        '50': '50ms',
        '100': '100ms',
        '150': '150ms',
        '200': '200ms',
        '300': '300ms',
        '400': '400ms',
      },

      // Z-index scale
      zIndex: {
        '1': '1',
        '2': '2',
        '5': '5',
        'dropdown': '100',
        'sticky': '200',
        'overlay': '300',
        'modal': '400',
        'popover': '500',
        'tooltip': '600',
      },

      // Grid template for common layouts
      gridTemplateColumns: {
        'sidebar': '240px 1fr',
        'sidebar-sm': '200px 1fr',
        'content': '1fr 300px',
        'auto-fill-sm': 'repeat(auto-fill, minmax(150px, 1fr))',
        'auto-fill': 'repeat(auto-fill, minmax(200px, 1fr))',
        'auto-fill-lg': 'repeat(auto-fill, minmax(280px, 1fr))',
      },

      // Max-width utilities
      maxWidth: {
        'prose': '65ch',
        'readable': '75ch',
      },
    },
  },
  plugins: [],
}
