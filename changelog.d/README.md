# Changesets (`changelog.d/`)

Each pull request with user-visible changes adds **one** Markdown file in this directory instead of
editing a single shared `CHANGELOG.md`, avoiding merge conflicts across concurrent PRs.

## Naming

Use a short, unique, lowercase filename matching the PR topic (optionally prefixed with the date or
wave):

```text
changelog.d/<short-slug>.md
```

For example: `changelog.d/wave24-meshlets-froxel-taa.md` or `changelog.d/fix-raycast-backface.md`.

## Format

Keep each changeset concise — one heading and bullet list summarizing the user-visible changes,
affected crates, and key metrics if applicable.
