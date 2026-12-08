# Security Policy

## Supported versions

Relic is pre-1.0. Security fixes are released for the latest minor series only.

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |
| < 0.1   | :x:                |

## Reporting a vulnerability

**Please do not report security vulnerabilities through public GitHub issues,
discussions, or pull requests.**

Report them privately by email to **<security@protocol.works>**, or via
[GitHub private vulnerability reporting](https://github.com/protocol-works/relic/security/advisories/new).

Please include:

- a description of the issue and its impact,
- the affected crate(s) and version or commit,
- steps or a minimal program to reproduce it,
- your platform, GPU/driver, and `wgpu` backend if relevant.

## What to expect

- We acknowledge reports within **3 business days**.
- We aim to provide an initial assessment within **10 business days** and will
  keep you informed of progress.
- Once a fix is ready we publish a release and a GitHub Security Advisory, and
  credit you unless you prefer to remain anonymous.

Please give us a reasonable window to release a fix before any public
disclosure. Issues in upstream dependencies (e.g. `wgpu`, GPU drivers) should
also be reported to their maintainers; we are happy to help coordinate.
