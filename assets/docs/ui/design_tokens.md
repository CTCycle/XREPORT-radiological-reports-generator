# UI Design Tokens

Last updated: 2026-10-28

Use `app/client/projects/shared/src/styles.css` as the source of truth for UI tokens.

## Typography

- Base font stack:
  - `'Space Grotesk', 'Segoe UI', 'Inter', sans-serif`
- Root line height: `1.5`
- Core size tokens:
  - `--text-xs: 0.75rem`
  - `--text-sm: 0.875rem`
  - `--text-base: 1rem`
  - `--text-card-title: 1rem`
  - `--text-section-title: 1.125rem`
  - `--text-page-title: clamp(1.625rem, 2.5vw, 2rem)`

Readability rules:

- Use `--text-base` for primary content.
- Use `--text-sm` for controls and secondary labels.
- Use `--text-xs` only for metadata and helper text.
- Do not override the global font family per page without a product-level design change.

## Layout And Spacing

- Use tokenized spacing from `--space-1` through `--space-8`.
- Keep spacing on the 4px scale; use the larger values to separate groups and sections.
- Routed screens use the shared `.page-container` wrapper, `--page-max-width: 1400px`, and `--page-gutter` from the global stylesheet. Route CSS may control its internal layout but should not redefine the page origin or gutters.
- `MainLayout` owns a 208px desktop navigation rail and a stable routed-content scroll area. Route components must not recreate shell spacing or navigation.
- Keep section and card compositions consistent through tokenized gaps and internal spacing.
- Use `--radius-card` and `--shadow-card` for common page surfaces.
- Interactive elements should align to established heights:
  - `--control-height-sm: 32px`
  - `--control-height-md: 36px`
  - `.btn`, `.primary-button`, `.secondary-button`, and `.danger-button` share the global control dimensions and focus treatment. Use their variant classes for intent rather than local control rules.
  - `.form-input` and `.form-select` share a 36px minimum height and common label rhythm.

## Breakpoints

- Existing breakpoint family includes `1200px`, `1024px`, `960px`, `768px`, `720px`, `640px`, and `480px`.
- New responsive behavior should align with this breakpoint family unless a broader refactor is planned.

## Color, Radius, And Shadow

Background and surface tokens:

- `--bg-primary`
- `--bg-secondary`
- `--bg-muted`
- `--surface-elevated`
- `--hover-bg`
- `--selected-bg`

Text tokens:

- `--text-primary`
- `--text-secondary`
- `--text-muted`

Border and input tokens:

- `--border-color`
- `--border-subtle`
- `--input-bg`
- `--input-border`

Accent and semantic tokens:

- `--accent-color`
- `--accent-color-strong`
- `--accent-fill`
- `--link-hover`
- `--success-color`
- `--warning-color`
- `--error-color`
- `--error-bg`
- `--disabled-bg`
- `--disabled-text`
- `--overlay-color`
- `--code-bg`
- `--media-bg`
- `--on-accent`
- `--on-media`
- `--chart-primary`
- `--chart-secondary`

Shape and elevation tokens:

- `--radius-sm`
- `--radius-md`
- `--radius-lg`
- `--shadow-sm`
- `--shadow-md`
- `--focus-ring`

Accessibility rule:

- Avoid one-off colors when an existing semantic or tokenized value already exists.

## Theme behavior

- The resolved theme is applied to the root HTML element as `data-theme="light"` or `data-theme="dark"`.
- Theme preferences are `light`, `dark`, or `system`; the default preference is `system`.
- The selected preference is saved by the backend settings API as `theme_preference`; the pre-paint script only follows the OS scheme until it loads. The resolved theme is never stored as the preference, so `system` continues following the OS.
- `color-scheme`, native controls, the browser theme color, overlays, status states, charts, and form surfaces must consume the active token palette.
- Component styles should use semantic variables instead of duplicating light or dark color literals.
- Intentional media-viewer stages may use `--media-bg`; all surrounding controls and overlays must remain tokenized.
