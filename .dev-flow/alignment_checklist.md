# Alignment Checklist (R010)

## UI Consistency
- [ ] Palette: Background matches `slate-50`.
- [ ] Cards: Background matches `white`, border matches `slate-200`, radius is `xl`.
- [ ] Typography: Headings and body use `Inter` or `Geist`.
- [ ] Icons: All hand-written SVGs replaced with `lucide-react`.

## Technical Alignment
- [ ] Dependencies: `lucide-react` and `framer-motion` are in `package.json`.
- [ ] Testing: Playwright snapshots exist for baseline and new UI.
- [ ] Accessibility: Lighthouse score verified.
