# Decision log

## ADR-0001: Keep project knowledge in this repository
Date: 2026-12-23
Status: proposed
Scope: LLM-duet
Context: Multiple agents must continue work without access to one vendor's chat history.
Decision: Store current status, architecture, decisions and handovers in versioned Markdown next to code; global reusable policies stay in `ApertureEngineer/ai-agent-hub`.
Consequences: Changes to code should update relevant project docs in the same PR; no raw chats, secrets or private customer data in the repo.
Evidence: Documentation pilot PR, pending review.
