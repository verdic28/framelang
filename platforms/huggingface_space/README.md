---
title: FrameLang Verified Output Playground
emoji: 🧭
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# FrameLang Playground

A small demo of FrameLang task contracts, bounded repair attempts and deterministic validation. This Space calls an externally configured OpenAI-compatible model endpoint; it does not host model weights.

Set `FRAMELANG_BASE_URL`, `FRAMELANG_MODEL` and `FRAMELANG_API_KEY` in Space Settings. Keep the API key in Secrets. Usage may incur provider charges.


## Operator warning

This is a demonstration, not a production multi-tenant inference service. A public Space can consume the configured provider account's quota. Before making it public, configure provider-side spend/usage caps and a suitable authentication or rate-limiting layer. Keep credentials in Space Secrets; never put them in the app code, `.fl` file, browser, logs or README. The app applies conservative per-request size and generation-budget limits, but it does not implement account-level quotas or abuse prevention.
