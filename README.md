# asd-pipeline

默认文档语言：中文。English summary is provided below.

`asd-pipeline` 是一个面向本地验证的 Active Speaker Detection 仓库，当前主线基于 vendored 并本地适配的 `LR-ASD`。它的目标不是直接提供生产级服务，而是把“谁在说话”这条能力线整理成一个可复用、可恢复、可测试的基础能力。

架构取舍见 [docs/architecture.md](docs/architecture.md)，研究结论见 [docs/asd-research-report.md](docs/asd-research-report.md)。

## v0.2.0 改进点

这一版的重点不是更换算法，而是把 `LR-ASD` 从“一次性 CLI 运行”升级为“基础能力入口”。

- 新增公共 Python API：`run_active_speaker_detection(...)`
- 新增阶段式 API：`run_active_speaker_detection_pipeline(...)`
- CLI 支持按阶段运行、断点恢复、工件复用
- 引入显式阶段：
  - `extract_video`
  - `extract_audio`
  - `extract_frames`
  - `detect_scenes`
  - `detect_faces`
  - `track_faces`
  - `crop_tracks`
  - `score_asd`
  - `render_overlay`
- 新增中间工件 `raw_tracks.pckl`，把 `track_faces` 和 `crop_tracks` 解耦
- LR-ASD 输出统一转换为结构化 JSON 工件
- Apple Silicon 包装层默认不再强制 `cpu`，允许底层自动选择 `mps`
- 新增阶段跳过、强制重跑、阶段恢复测试

## 仓库里现在有什么

- `src/asd_pipeline`：主 Python 包
- `third_party/LR-ASD`：vendored LR-ASD 实现
- `run-asd`：本地运行入口
- `tests/`：`unittest` 测试集
- `tasks/todo.md`：事项与收益记录
- `tasks/lessons.md`：教训与经验记录

## 环境要求

- Python `3.9+`
- `ffmpeg` 在 `PATH` 中可用
- 建议在 Apple Silicon 上运行
- 如果要跑视频主线，需要安装视频依赖和 PyTorch 相关环境

基础安装：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

视频运行依赖：

```bash
pip install -e '.[video]'
```

API 服务依赖：

```bash
pip install -e '.[api]'
```

如果只想直接从源码运行 CLI，也可以不安装包：

```bash
PYTHONPATH=src python3 -m asd_pipeline.cli input.mp4 -o outputs/run-001
```

macOS 如果缺少 `ffmpeg`：

```bash
brew install ffmpeg
```

如果 macOS 阻止 `.venv311` 里的 `torch`、`numpy` 或其他二进制扩展加载，优先清理 quarantine：

```bash
./scripts/fix_macos_site_packages_quarantine.sh
```

## Python 用法

整跑主线：

```python
from asd_pipeline import run_active_speaker_detection

result = run_active_speaker_detection(
    "input.mp4",
    output_dir="outputs/run-001",
)
```

按阶段运行：

```python
from asd_pipeline import run_active_speaker_detection_pipeline

pipeline_result = run_active_speaker_detection_pipeline(
    "input.mp4",
    output_dir="outputs/run-001",
    to_stage="detect_faces",
)
```

从中间阶段恢复：

```python
from asd_pipeline import run_active_speaker_detection_pipeline

pipeline_result = run_active_speaker_detection_pipeline(
    "input.mp4",
    output_dir="outputs/run-001",
    from_stage="track_faces",
    to_stage="render_overlay",
    reuse_existing_artifacts=True,
)
```

## CLI 用法

普通整跑：

```bash
python3 -m asd_pipeline.cli input.mp4 -o outputs/run-001
```

推荐的 Apple Silicon 本地运行方式：

```bash
ASD_LRASD_DEVICE=mps ./run-asd input.mp4 -o outputs/run-001
```

窗口测试示例：

```bash
ASD_LRASD_DEVICE=mps ./run-asd 01.mp4 \
  -o outputs/01_10m_to_11m \
  --start 600 \
  --duration 60
```

先跑到 `detect_faces`：

```bash
ASD_LRASD_DEVICE=mps ./run-asd 01.mp4 \
  -o outputs/staged_01_10m_to_11m \
  --start 600 \
  --duration 60 \
  --to-stage detect_faces
```

再从 `track_faces` 恢复到最终输出：

```bash
ASD_LRASD_DEVICE=mps ./run-asd 01.mp4 \
  -o outputs/staged_01_10m_to_11m \
  --start 600 \
  --duration 60 \
  --from-stage track_faces \
  --to-stage render_overlay \
  --reuse-existing-artifacts
```

强制重跑某个阶段：

```bash
ASD_LRASD_DEVICE=mps ./run-asd input.mp4 \
  -o outputs/run-001 \
  --from-stage score_asd \
  --to-stage render_overlay \
  --reuse-existing-artifacts \
  --force-rerun-stage score_asd
```

带标注打分：

```bash
python3 -m asd_pipeline.cli input.mp4 \
  -o outputs/run-001 \
  --annotations docs/annotation-example.json
```

## API 服务用法

当前 API 服务定位为**本机开发 / 验证服务**，只包装现有公共 Python API，不提供上传接口。

启动服务：

```bash
./start.sh
```

默认监听：

```text
http://127.0.0.1:8000
```

也可以通过环境变量覆盖监听地址：

```bash
ASD_API_HOST=0.0.0.0 ASD_API_PORT=8010 ./start.sh
```

停止服务：

```bash
./stop.sh
```

健康检查：

```bash
curl http://127.0.0.1:8000/health
```

整跑接口：

```bash
curl -X POST http://127.0.0.1:8000/run \
  -H 'Content-Type: application/json' \
  -d '{
    "video_path": "input.mp4",
    "output_dir": "outputs/run-001",
    "start_s": 0,
    "duration_s": 0
  }'
```

阶段式接口：

```bash
curl -X POST http://127.0.0.1:8000/run-pipeline \
  -H 'Content-Type: application/json' \
  -d '{
    "video_path": "input.mp4",
    "output_dir": "outputs/run-001",
    "from_stage": "detect_faces",
    "to_stage": "render_overlay",
    "reuse_existing_artifacts": true
  }'
```

接口说明：

- `GET /health`：服务健康检查
- `POST /run`：对应 `run_active_speaker_detection(...)`
- `POST /run-pipeline`：对应 `run_active_speaker_detection_pipeline(...)`

错误语义：

- 输入参数错误返回 `400`
- 运行时执行异常返回 `500`

返回结果说明：

- `/run` 返回完整结构化结果，与 Python API `result.to_dict()` 对齐
- `/run-pipeline` 返回 `completed_stages`、`skipped_stages`、`result`、`artifacts`
- `result` 为 `null` 时，表示本次阶段执行尚未产出最终结构化结果

## 输出工件

每次运行会输出结构化结果，主契约是 JSON，overlay 和 pickle 属于附属工件。

- `config.json`：运行参数
- `tracks.json`：轨迹及逐观测分数
- `frame_scores.json`：逐帧候选分数
- `predictions.json`：逐帧说话人预测
- `metrics.json`：只有提供标注时才会生成
- `validation_overlay.mp4`：可播放 overlay 视频
- `pywork/raw_tracks.pckl`：`track_faces` 阶段中间工件
- `pywork/tracks.pckl`：裁切后轨迹工件
- `pywork/scores.pckl`：ASD 打分工件

## 标注格式

标注按运行时生成的 `track_id` 组织：

```json
{
  "track_intervals": {
    "track_0001": [
      { "start_s": 0.50, "end_s": 1.40 },
      { "start_s": 2.10, "end_s": 3.00 }
    ],
    "track_0002": [
      { "start_s": 1.40, "end_s": 2.10 }
    ]
  }
}
```

当前打分路径默认每帧至多一个 active speaker，不对重叠区间做特殊处理。

## 测试

运行测试：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

CLI smoke test：

```bash
PYTHONPATH=src python3 -m asd_pipeline.cli --help
```

## 性能说明

- `LR-ASD` 仍然是重型离线流程，60 秒视频不会“秒出结果”
- 主要耗时阶段是：
  - 抽帧
  - 场景切分
  - S3FD 人脸检测
  - 人脸跟踪
  - 逐 track crop 生成
  - ASD 打分
- 当前阶段式 pipeline 的价值主要在恢复和重试，不在首次整跑加速

已验证的收益：

- 首跑整跑收益接近 `0%`
- 从 `detect_faces` 检查点恢复到 `render_overlay`，相对整跑节省约 `69%`
- 在已有完整工件上重复运行恢复命令，相对整跑节省约 `98.2%`

## 当前限制

当前主线更适合：

- 单场景或轻剪辑对话视频
- 可见人脸数量不太多的片段
- 中等头部运动
- 中等背景噪声

常见失败模式仍包括：

- 侧脸或严重遮挡
- 高频切镜
- 小人脸
- 说话人不在画面中
- 重叠说话

## English Summary

`asd-pipeline` is a local validation repository for Active Speaker Detection. The current mainline uses a vendored and locally adapted `LR-ASD` baseline. As of `v0.2.0`, the main improvement is not a new model but a first-class staged runtime:

- public Python API for full runs
- staged pipeline API for resume/reuse
- CLI support for `from_stage`, `to_stage`, artifact reuse, and forced reruns
- normalized JSON artifacts
- `raw_tracks.pckl` added as an explicit intermediate artifact

Recommended Apple Silicon run:

```bash
ASD_LRASD_DEVICE=mps ./run-asd input.mp4 -o outputs/run-001
```

Run tests:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
