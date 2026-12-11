## Summary

<!-- What does this change and why? Link related issues (e.g. "Closes #123"). -->

## Changes

-

## Checklist

- [ ] `scripts/check.sh` passes locally (fmt, clippy `-D warnings`, tests, docs)
- [ ] Tests added or updated for changed behavior
- [ ] Public API changes have rustdoc; README/ARCHITECTURE updated if needed
- [ ] `CHANGELOG.md` entry added under `[Unreleased]` (if user-visible)
- [ ] No `unsafe` code, optional `wgpu` features only requested opt-in, masked by the adapter, with a tested fallback, no platform-specific APIs
- [ ] Commits follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)
