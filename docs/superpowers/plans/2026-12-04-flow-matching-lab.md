# Flow Matching Lab Implementation Plan

> Execute inline, task by task.
**Goal:** Locally prepared, transferable Linux single-GPU learning experiment.
**Architecture:** Add learning_lab to upstream fork without modifying upstream runtime.
**Tech Stack:** Python 3.10+, PyTorch 2.x, numpy, Matplotlib, unittest, JSON.
**Spec:** docs/superpowers/specs/2026-12-04-flow-matching-lab-design.md

## Global Constraints
Formal directory G:/self-tools/flow-matching-lab. Preserve upstream license. Never commit credentials, runtime artifacts or local tools. Server needs no GitHub connection.
## Review Focus
Explicit CUDA cannot fall back silently; resume validates configuration; no overwrites; equal NFE; ZIP excludes secrets.

- [x] Write math, analytic ODE, NFE and CLI tests and observe failure.
- [x] Implement training, sampling, held-out evaluation and checkpoint/RNG resume.
- [x] Add preflight, Linux/Slurm launchers, offline packaging and Chinese study guide.
- [x] Verify CPU, local CUDA, resume and packaged execution; record evidence.
- [x] Complete GitHub fork/star and verify remotes/public changes.
