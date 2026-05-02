# Lessons

按倒序记录，最新教训放最上面；每次新增一条记录，分配新的编号。

## 003 · 2026-05-02 · README 与版本发布

- 默认文档语言要明确写在 README 顶部，否则“中英文都支持”会退化成英语主文档加零散中文。
- release 要区分“代码版本号”“git tag”“GitHub release 文案”三层，三者不一致会让后续排查很混乱。
- 版本说明应该突出真正的收益点。
  这次 `v0.2.0` 的重点不是首跑更快，而是分阶段恢复、工件复用和结构化入口。

## 002 · 2026-05-02 · 方案 C 阶段恢复实现

- 分阶段 pipeline 的“阶段完成条件”只能覆盖该阶段的**直接产物**，不能把运行时后处理生成的文件混进去。
  这次 `render_overlay` 一开始错误依赖了 `validation_overlay.mp4`，但这个文件其实是我们运行时后续转码/复制生成的，不属于 vendored LR-ASD 阶段本身，导致第三方阶段成功后，恢复判定仍然失败。
- 复杂任务进入编码前，先把阶段边界、工件契约、恢复语义讲清楚，能显著减少返工。
  这次先确定了 `raw_tracks.pckl` 作为 `track_faces` 与 `crop_tracks` 之间的中间工件，后续实现和测试都更稳定。
- 真正的收益要区分“首跑收益”和“恢复收益”。
  方案 C 首跑几乎没有加速，但恢复收益很大；如果不分开统计，容易误判这类重构的价值。
- 用户更新了 `AGENTS.md` 后，后续开发必须先回读仓库规范，再继续执行。
- 任务记录文档要保持可持续维护。
  从这次开始，`tasks/todo.md` 和 `tasks/lessons.md` 改为倒序编号格式，确保打开先看到最新信息。

## 001 · 2026-05-02 · 环境与性能排查

- macOS 上如果 `.venv311/site-packages` 里的二进制扩展来自下载或拷贝，可能带 `com.apple.quarantine`，会导致 `torch`、`numpy` 等扩展报 `library load disallowed by system policy`。优先执行 `scripts/fix_macos_site_packages_quarantine.sh`。
- 旧包装层曾在 Apple Silicon 上默认强制 `cpu`，会让 LR-ASD 明显变慢。后续排查性能时，要先确认 `ASD_LRASD_DEVICE` 和 `torch.backends.mps.is_available()` 的实际状态。
- 用户明确要求后，才允许创建或修改说明文档；本次 `tasks/todo.md`、`tasks/lessons.md` 和运行说明属于用户明确要求。
