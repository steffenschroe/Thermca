# Comments
- Preserve comments if still valid.
- Look for other comments about the terminology.
- Add comments if the code is hard to read.
- Add comments above sections where the purpose is not immediately obvious.
- Do not add a period if it is not a sentence.
- Look for related comments to find the appropriate terminology.
- When changing numerical, geometric, or solver code, review each changed
  section as if you were reading it for the first time. If its purpose,
  assumptions, or constraints are unclear, add a short comment above it.
- Explain why the code works this way. Document non-obvious equations,
  units, index mappings, and invariants where they matter for correctness.
- Before finishing, review the diff specifically for missing explanations.
  A reader should be able to tell what must stay true when editing the code.