# TODO

按倒序记录，最新事项放最上面；每次新增一条记录，分配新的编号。

## 013 · 2026-05-10 · 新增竖屏说话人跟随 CLI（调用 ASD API）

### 状态
- [x] 新增独立 `speaker_crop` 逻辑模块（焦点读取、中心平滑、裁剪窗口计算）
- [x] 新增 `asd-speaker-crop` CLI（调用 `/run-tracked` 后生成竖屏视频）
- [x] 保持现有 `asd-pipeline` CLI 和 Web API 合同不变
- [x] 补充 `speaker_crop` 单测并完成全量回归

### 说明
- 目标：输入横屏视频，输出以说话人为中心的竖屏视频。
- 实现策略：先通过 HTTP API `/run-tracked` 获取 `focus_predictions.json`，再按每帧焦点中心进行 9:16 裁剪。
- 音轨策略：优先使用 `ffmpeg` 把原视频音轨回灌；失败时回退静音版本，避免主流程失败。
- 新增 `--dry-run`：只调用 API + 生成裁剪轨迹 JSON，不渲染视频，便于先调跟随策略。

### 验证
- `PYTHONPATH=src python3 -m unittest tests.test_speaker_crop -v`
  结果：6 个测试通过。
- `PYTHONPATH=src python3 -m unittest discover -s tests -v`
  结果：59 个测试通过。
- `PYTHONPYCACHEPREFIX=.pycache_tmp PYTHONPATH=src python3 -m py_compile src/asd_pipeline/speaker_crop.py src/asd_pipeline/speaker_crop_cli.py`
  结果：编译通过。

## 012 · 2026-05-03 · 修正 `/run-tracked` 的停顿保持语义

### 状态
- [x] 复盘当前 focus 逻辑为何与“短暂停顿继续聚焦同一说话人”目标不一致
- [x] 输出修正规则 Spec
- [x] 重写 focus 状态机：默认保持上一位，连续 3 帧强证据才切换
- [x] 补充新规则测试并回归现有 API 测试
- [x] 复跑 `01.mp4 start=120 duration=60` 验证输出视频

### 说明
- 当前实现只有在 `prediction.active_track_id is None` 时才进入 hold。
- 但 LR-ASD 结构化结果里，只要当前帧最高分 `>= 0.0`，就会直接把第一名 track 记成 active，导致短暂停顿帧经常被切给其他候选人，而不是保持上一位说话人。
- 修正后，tracked 规则不再把“当前帧第一名换人”直接等价成“说话人切换”。
- 新规则要求 challenger 连续 `3` 帧领先，且当前帧分数满足最小有效门槛，才允许切换。

### 验证
- `PYTHONPATH=src python3 -m unittest tests.test_focus tests.test_api tests.test_visualize tests.test_web_api -v`
  结果：26 个测试通过。
- `PYTHONPYCACHEPREFIX=.pycache_tmp PYTHONPATH=src python3 -m py_compile src/asd_pipeline/focus.py tests/test_focus.py src/asd_pipeline/web_api.py tests/test_web_api.py`
  结果：编译通过。
- `01.mp4 start=120 duration=60` 复跑输出到 `outputs/run-tracked-20260503-2nd-pass`
  结果：`focus_overlay.mp4` 时长 `60.000000s`，`total_frames = 1501`，`active_frames = 1420`，`hold_frames = 81`，`focused_frames = 1501`。

## 011 · 2026-05-03 · 新增带停顿保持的 `/run-tracked` API

### 状态
- [x] 新增 focus 后处理逻辑，支持短暂停顿保持上一位说话人焦点
- [x] 新增 `focus_predictions.json` 输出
- [x] 新增基于窗口视频 `pyavi/video.avi` 的 `focus_overlay.mp4`
- [x] 新增 `/run-tracked`，保持 `/run` 和 `/run-pipeline` 行为不变
- [x] 补充 focus 单元测试和 Web API 映射测试
- [x] 完成本地验证并记录结果

### 说明
- 本次只做纯 API 能力，不恢复前端、上传、文件代理或异步队列。
- `focus_hold_s` 默认 `0.8s`，只表示画面焦点保持，不把停顿帧伪造成正在说话。

### 验证
- `PYTHONPATH=src python3 -m unittest tests.test_focus tests.test_api tests.test_visualize tests.test_web_api -v`
  结果：24 个测试通过。
- `PYTHONPYCACHEPREFIX=.pycache_tmp PYTHONPATH=src python3 -m py_compile src/asd_pipeline/focus.py src/asd_pipeline/web_api.py tests/test_focus.py tests/test_web_api.py`
  结果：编译通过。
- 基于既有 `outputs/cli-01-120-to-180-result` 生成 focus 结果
  结果：`active_frames = 1438`、`focused_frames = 1501`，输出 `focus_predictions.json` 和 `focus_overlay.mp4`。
- `ffprobe outputs/cli-01-120-to-180-result/focus_overlay.mp4`
  结果：时长 `60.000000s`，确认 overlay 使用窗口视频而不是 39 分钟原片。

## 010 · 2026-05-03 · 回退浏览器前端，恢复纯 API 服务

### 状态
- [x] 删除浏览器测试页入口和内嵌 HTML
- [x] 删除上传接口、上传处理接口和文件播放路由
- [x] 删除 `python-multipart` API 依赖
- [x] 收缩 Web API 测试到 `/health`、`/run`、`/run-pipeline`
- [x] 移除 README 中浏览器测试页说明

### 说明
- 当前服务重新限定为纯 API 服务。
- 保留 `GET /health`、`POST /run`、`POST /run-pipeline`。
- 前端、上传、文件播放和额外结构化 overlay 重绘全部退出服务主链。

## 009 · 2026-05-03 · API 窗口视频与零面积 bbox 修复

### 状态
- [x] 确认 `start_s=120`、`duration_s=180` 语义是从 120 秒开始处理 180 秒窗口
- [x] 定位结构化 overlay 重绘误用了上传原片，导致输出成 39 分钟全片视频
- [x] 修复重绘输入，强制使用 `output_dir/pyavi/video.avi` 这个已裁剪窗口视频
- [x] 修复 vendored LR-ASD 人脸检测阶段，把零面积 bbox 从 `faces.pckl` 写入路径中过滤掉
- [x] 将 API 运行日志、pid 文件和 egg-info 加入 `.gitignore`

### 验证
- `PYTHONPATH=src ./.venv311/bin/python -m asd_pipeline.cli 01.mp4 -o outputs/cli-window-120-180-duration --start 120 --duration 180 --to-stage extract_video`
  结果：输出窗口视频时长 `180.04s`
- `PYTHONPATH=src ./.venv311/bin/python -m asd_pipeline.cli 01.mp4 -o outputs/cli-window-120-60-duration --start 120 --duration 60 --to-stage extract_video`
  结果：输出窗口视频时长 `60.04s`
- `PYTHONPATH=src ./.venv311/bin/python -m asd_pipeline.cli 01.mp4 -o outputs/cli-detect-120-10-after-bbox-fix --start 120 --duration 10 --to-stage detect_faces`
  结果：窗口视频时长 `10.04s`，`faces.pckl` 中 `total_faces = 631`、`invalid_faces = 0`

## 008 · 2026-05-03 · API 返回契约与零面积人脸框排查

### 状态
- [x] 定位浏览器页实际播放的是 `pyavi/video_out.mp4` 而不是期望的 `validation_overlay.mp4`
- [x] 定位 `process-upload` 中对 frozen `ArtifactPaths` 赋值导致的 `500`
- [x] 修正 `process-upload` 返回 payload，直接覆盖 `artifacts.validation_overlay`
- [x] 读取本次失败工件，确认是零面积 bbox 导致 `raw_tracks = 0`

### 结论
- 这轮问题不只是前端显示问题，更是 API 返回契约和服务端修补逻辑一起出了错。
- 最近一次失败运行并不是“完全没检测到人脸”，而是 `faces.pckl` 每帧都有检测结果，但 bbox 退化成零面积框，后续跟踪阶段全部丢弃。
- 因为 `raw_tracks = 0`、`tracks = 0`、`scores = 0`，所以最终不会出现“当前谁在说话”的框。

### 验证
- `api_server.log`
  结果：确认浏览器播放过 `pyavi/video_out.mp4`，并捕获 `FrozenInstanceError: cannot assign to field 'validation_overlay'`
- `./.venv311/bin/python` 读取 `outputs/20260503-093101-01-web-20260503-093102/pywork/*.pckl`
  结果：`faces.pckl` 中每帧 1 个检测，但样例 bbox 为 `[-19.06, -10.72, -19.06, -10.72]`，`raw_tracks = 0`
- `PYTHONPATH=src python3 -m unittest tests.test_api tests.test_visualize tests.test_web_api -v`
  结果：基础 API / visualize 测试通过；Web API 测试在缺少上传依赖时按预期跳过

## 007 · 2026-05-03 · 浏览器结果视频说话人框修复

### 状态
- [x] 定位浏览器结果视频未显示说话人框的原因
- [x] 改为优先使用结构化结果重绘的 `validation_overlay.mp4`
- [x] 补充服务层测试，确保浏览器页优先播放带框结果视频

### 说明
- 修复前，浏览器页优先播放 vendored LR-ASD 的 `playable_overlay`，这条链路在当前结果里不稳定，可能看不到说话人框。
- 修复后，浏览器页优先播放我们基于结构化 JSON 结果重绘的 `validation_overlay.mp4`，可明确显示当前说话人框和顶部文字。

## 006 · 2026-05-03 · 浏览器上传测试页

### 状态
- [x] 完成上传测试页的现状分析、功能边界和风险决策 Spec
- [x] 扩展 FastAPI：上传接口、处理接口、文件访问与页面入口
- [x] 实现简单前端页面，支持预览原视频和播放处理后视频
- [x] 更新 README 浏览器测试说明
- [x] 补充测试并完成本地验证

### 说明
- 本次目标是提供一个可直接见效果的浏览器测试页。
- 交互闭环限定为：上传视频、预览原视频、点击开始、处理完成后播放后处理视频。

### 验证
- `PYTHONPATH=src python3 -m unittest tests.test_web_api -v`
  结果：在系统 Python 缺少上传依赖时，Web API 测试按预期整体跳过。
- `./.venv311/bin/python -m pip show fastapi uvicorn python-multipart`
  结果：`.venv311` 中已有 `fastapi`、`uvicorn`，但缺少 `python-multipart`，当前上传接口尚不能在该环境中实际运行。
- `PYTHONPATH=src python3 -m asd_pipeline.cli --help`
  结果：CLI 入口仍正常，说明新增上传页没有破坏原有 CLI。

## 005 · 2026-05-03 · API 服务入口与启停脚本

### 状态
- [x] 完成现状分析、功能边界和风险决策 Spec
- [x] 新增最小 HTTP API 服务入口
- [x] 创建 `start.sh` 和 `stop.sh`
- [x] 更新 README 中的 API 服务调用说明
- [x] 补充 API 服务层测试并完成验证

### 验证
- `PYTHONPATH=src python3 -m unittest tests.test_api tests.test_web_api -v`
  结果：公共 API 测试通过；Web API 测试在未安装 `.[api]` 依赖时按预期跳过。
- `PYTHONPATH=src python3 -m asd_pipeline.cli --help`
  结果：CLI 帮助正常输出，说明新增 API 服务模块没有破坏原有 CLI 入口。
- `./start.sh`
  结果：定位到 `.venv311` 缺少 `uvicorn`，随后修复脚本为“启动前显式检查依赖、失败时清理脏 pid 文件”。

### 说明
- 本次范围限定为本机开发服务，不做上传接口、异步任务队列、鉴权和数据库。
- API 服务只包装现有公共 Python API，保持参数语义与 CLI / Python API 一致。

## 004 · 2026-05-03 · 仓库体积排查与 Git 瘦身

### 状态
- [x] 拆解仓库目录体积构成，确认主要占用来源
- [x] 清理工作区缓存、输出产物和冗余虚拟环境
- [x] 分析 `.git` 内部对象构成，区分可达历史与不可达垃圾对象
- [x] 执行 Git 垃圾回收，清除 unreachable objects

### 结果
- 仓库体积问题确认不是源码膨胀，而是运行环境、缓存、输出产物和媒体样本叠加。
- `.git` 的异常膨胀主要来自未回收的 unreachable blob，不是正常提交数量过多。
- 执行 `git gc --prune=now` 后，Git 对象从松散对象回收到单一 pack，历史垃圾已清理。

### 验证
- 清理前：`.git` 约 `435MB`
- 清理后：`git count-objects -vH` 显示 `count: 0`、`packs: 1`、`size-pack: 85.86 MiB`
- 结论：当前 `.git` 主要剩余内容是仍被版本历史跟踪的模型权重文件

## 003 · 2026-05-02 · README 双语更新与 v0.2.0 release

### 状态
- [x] README 改成中文优先，补英文摘要
- [x] 在 README 里说明 `v0.2.0` 的改进点
- [x] README 增加阶段式 API / CLI 示例
- [x] 版本号从 `0.1.0` 升级到 `0.2.0`
- [x] 创建 `v0.2.0` GitHub release

### 说明
- 文档默认语言改为中文，英文保留为简明补充。
- 本次 release 重点说明的是“阶段式 LR-ASD 基础能力化”，不是算法切换。

## 002 · 2026-05-02 · 方案 C 落地与收益复盘

### 状态
- [x] 实现方案 C：新增阶段式 LR-ASD pipeline 运行时
- [x] 为 vendored `Columbia_test.py` 增加可复用阶段入口与 `raw_tracks.pckl`
- [x] 扩展公共 API 与 CLI，支持按阶段执行和工件复用
- [x] 补阶段跳过、强制重跑、阶段恢复测试
- [x] 做一次手工阶段恢复验证并回填结果

### 收益
- 冷启动整跑收益接近 `0%`
  说明：这轮重构没有修改核心算法和重型前处理，第一次完整执行的总时长基本不变。
- 从 `detect_faces` 检查点恢复到 `render_overlay`，耗时约 `41s`
  对比整跑 `mps` 基线 `134.36s`，节省约 `93s`，恢复场景收益约 `69%`。
- 在已有完整工件上重复执行恢复命令，耗时约 `2.45s`
  对比整跑 `mps` 基线 `134.36s`，节省约 `131.9s`，重复运行收益约 `98.2%`。

### 基线
- `cpu` 整跑基准：`real 137.03s / user 363.90s / sys 8.48s`
- `mps` 整跑基准：`real 134.36s / user 298.82s / sys 8.07s`
- 两轮核心结果一致：`11` 个 tracks、`1501` 帧、`1371` 个 active frames

### 结论
- 方案 C 的主要价值不是“第一次更快”，而是“失败后不用整条链路重跑”。
- 后续如果要追求首跑加速，重点仍然在抽帧、场景切分、人脸检测、crop 生成这些 CPU/IO 阶段。
