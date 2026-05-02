# LR-ASD 基础能力化方案

## Summary
把 `LR-ASD` 从“当前 CLI 主线实现”重构为“稳定的 Python 基础库能力”，默认供不同 Python 上层同步调用。  
v1 目标是提供一个单一、清晰、可测试的公共入口：输入本地视频路径和可选时间窗口，返回统一的结构化 ASD 结果；CLI 退化为这个公共入口的薄封装。  
旧 heuristic 路线保留为 legacy 实现，但不再作为默认公共路径，也不在 LR-ASD 失败时自动回退。

## Key Changes
### 1. 定义新的公共 API
新增一个稳定入口，建议形态为同步函数：
- `run_active_speaker_detection(video_path, *, output_dir, start_s=0.0, duration_s=0.0, face_det_scale=None, face_det_stride=None, detector_backend=None, annotations_path=None) -> ActiveSpeakerResult`

公共接口要求：
- 只面向 `local file + optional window`
- 默认走 LR-ASD
- 返回统一结构化结果，不要求调用方理解 `third_party/LR-ASD` 目录结构
- 运行失败时抛 typed error，不做 silent fallback

新增或重命名统一结果类型，至少覆盖：
- `tracks`
- `frame_scores`
- `predictions`
- `metrics`
- `artifacts` 路径集合
- `runtime` 元数据
- `backend="lrasd"`

### 2. 分离“公共层”和“第三方适配层”
把当前 [lrasd_runtime.py](/Users/tim/Documents/vibe-coding/huayang/asd-pipeline/src/asd_pipeline/lrasd_runtime.py) 里的职责拆成两层：

公共层：
- 参数校验
- 调用编排
- 统一结果对象组装
- typed error 映射
- 对外稳定返回值

适配层：
- stage 输入视频
- 调用 vendored `Columbia_test.py`
- 转换 `tracks.pckl` / `scores.pckl`
- 转 MP4 overlay
- 解析第三方输出为仓库内部模型

这样以后即使换掉 LR-ASD 底层，实现方也只改适配层，不改上层契约。

### 3. 统一导出和入口组织
调整包导出，使 LR-ASD 成为正式 public path：
- [__init__.py](/Users/tim/Documents/vibe-coding/huayang/asd-pipeline/src/asd_pipeline/__init__.py) 导出新的公共运行函数和结果/异常类型
- CLI 改为只解析参数并调用公共函数
- `__main__` 保持不变，只走 CLI
- 旧 `run_video_prototype` 继续保留，但标明 legacy，不再作为 README 主推荐入口

文档上同步调整：
- README 的主用法改为公共 Python API + CLI 两种用法
- architecture/research 文档中明确“heuristic 为 legacy，LR-ASD 为 public mainline”

### 4. 建立显式错误契约
新增 typed exceptions，例如：
- `ASDError` 基类
- `ASDInputError`
- `ASDDependencyError`
- `ASDBackendExecutionError`
- `ASDArtifactParseError`

要求：
- 第三方脚本失败时，不直接把 `stderr` 原样上抛为裸 `RuntimeError`
- 异常对象里保留可诊断字段：backend、command、returncode、stderr/stdout 摘要、output_dir
- 上层可以据此决定重试、降级、展示错误或记录日志

### 5. 明确结果契约以 Structured JSON 为主
把“结构化结果”定义成主契约，overlay 和原始工件作为附属物：
- 结构化结果对象始终可序列化为当前 JSON artifact 格式
- `validation_overlay.mp4`、`pyavi/video_out.mp4`、`pywork/*.pckl` 视为 artifacts
- 上层默认依赖 `tracks/frame_scores/predictions/metrics`，不依赖第三方 pickle 或目录命名

这一步的重点不是改 artifact 内容，而是把“哪些字段是稳定契约、哪些只是原始工件”界定清楚。

## Test Plan
新增和调整测试，重点覆盖公共 API 而不是第三方细节：

- 公共 API 成功路径
  - mock 第三方执行与输出转换，验证返回 `ActiveSpeakerResult`
  - 验证 `backend`、`runtime`、`artifacts`、`predictions` 等字段齐全
- 公共 API 参数路径
  - 本地文件不存在
  - `start_s` / `duration_s` 非法
  - `annotations_path` 不存在
- typed error 路径
  - 第三方执行失败时映射为 `ASDBackendExecutionError`
  - 输出文件缺失或损坏时映射为 `ASDArtifactParseError`
- CLI 薄封装路径
  - CLI 参数仍能映射到公共 API
  - CLI summary 输出基于公共结果对象生成
- 兼容路径
  - legacy heuristic 的现有测试继续保留
  - 不要求 v1 删除旧测试，但 README 和导出路径不再把它当主线

## Assumptions
- v1 只做 Python API，不做 HTTP service。
- v1 只支持本地视频文件和可选时间窗口，不做远程 URL、流式输入或异步作业。
- 公共接口默认同步阻塞执行；如果未来要做队列/异步，由上层封装。
- 旧 heuristic 保留在仓库中用于对照和手动 fallback，但新公共 API 默认不暴露“双后端自动选择”策略。
- 当前 JSON artifact 结构可继续沿用，只需要把它提升为正式结果契约，而不是要求调用方直接读第三方原始输出。
