# Lessons

## 2026-05-02

- 用户更新了 `AGENTS.md` 后，后续开发必须先回读仓库规范，再继续执行。
- 这个仓库的 `tasks/todo.md` 需要用可勾选任务项持续更新，完成一项立刻勾掉，并在末尾补 review。
- 用户明确要求后，才允许创建或修改说明文档；本次 `tasks/todo.md`、`tasks/lessons.md` 和运行说明属于用户明确要求。
- macOS 上如果 `.venv311/site-packages` 里的二进制扩展来自下载或拷贝，可能带 `com.apple.quarantine`，会导致 `torch`、`numpy` 等扩展报 `library load disallowed by system policy`。优先执行 `scripts/fix_macos_site_packages_quarantine.sh`。
- 旧包装层曾在 Apple Silicon 上默认强制 `cpu`，会让 LR-ASD 明显变慢。后续排查性能时，要先确认 `ASD_LRASD_DEVICE` 和 `torch.backends.mps.is_available()` 的实际状态。
