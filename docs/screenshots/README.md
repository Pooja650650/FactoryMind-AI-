# Screenshots

Place dashboard screenshots here and reference them from the main `README.md`.

## Suggested captures

| Filename | What to capture |
|---|---|
| `01-dashboard-overview.png` | Full dashboard on load — factory twin cards, sidebar controls |
| `02-critical-alert.png` | After running M-01 with an overheat fault: gauges in the red, `AWAITING_HUMAN_APPROVAL` |
| `03-agent-reports.png` | The four expanded agent reports showing the hand-off between agents |
| `04-retrieved-knowledge.png` | The 📚 panel with retrieved manuals / SOPs / incident reports |
| `05-contextual-memory.png` | Second run on the same machine — the 🧠 memory banner and raised risk score |
| `06-human-approval.png` | Approve / Reject controls, then the executed result with the reviewer name |
| `07-usd-export.png` | OpenUSD export panel with the generated `.usda` source preview |
| `08-event-history.png` | Event history table with several logged events |

## Tips

- Run `streamlit run dashboard/app.py` and capture at a wide browser width so the
  three-column layouts are not wrapped.
- For `05`, run the **same machine with the same fault twice** — the memory banner
  only appears on the second run.
- Windows: `Win + Shift + S` for a region capture.
