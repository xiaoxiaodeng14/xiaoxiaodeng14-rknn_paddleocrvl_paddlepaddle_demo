# PaddleOCR-VL RKNN3Lite 部署与 API 参考

基于 `rknn3_toolkit_lite` 的纯 Python 推理服务，参考官方的手册和cpp推理流程完成。部署在 Rockchip RK1820/RK1828 NPU 板端。提供统一 HTTP 接口，支持图像和 PDF 的 OCR 识别，PDF 在服务端逐页渲染为 PNG 后走相同推理管线。

本目录（`paddleocr_vl/rknn3lite/`）下的 CS 服务以 `inference.py` 为基础重构，分离为 `ocr_engine.py`（推理引擎封装）+ `server.py`（Flask 服务）+ `client.py`（HTTP 客户端）三个模块，OCR 结果与原 `inference.py` 一致。

---

1. 模型转换参考：https://github.com/airockchip/rknn3-model-zoo.git
2. 板端安装依赖参考：https://github.com/airockchip/rknn3-toolkit.git
3. 请将rknn3lite放到cpp同级目录下

#TODO

1. 接入PP-DocLayout版面检测
2. 优化vision部分、llm部分，目前在某些图像的效果较差

---

## 文件说明

```
paddleocr_vl/rknn3lite/
├── ocr_engine.py     # OCREngine 封装：3 模型加载、回调、metrics 计算
├── server.py         # Flask 服务端：/ocr 接收图像或 PDF，/health 健康检查
├── client.py         # HTTP 客户端：发送文件、打印 OCR 结果和性能数据
├── inference.py      # 原始命令行推理脚本（未修改，作为回归基准）
└── tests/            # 单元测试（pytest，无 NPU 也可运行）
paddleocr_vl/cpp/ # 官方的cpp推理实现
```

模型文件默认位于 `/userdata/rknn_paddleocr_vl_demo/`：

```
userdata/rknn_paddleocr_vl_demo/
├── model/
│   ├── PaddleOCR-vision.rknn / .weight
│   ├── PaddleOCR-vision-mlp_AR.rknn / .weight
│   ├── PaddleOCR-llm.rknn / .weight
│   ├── position_embedding_model.bin
│   └── PaddleOCR-llm.embed.bin
└── tokenizer/
    └── PaddleOCR-llm.tokenizer.gguf
```

## 环境依赖

- Python 3.11（板端 `/userdata/venv`）
- `rknn3_toolkit_lite`（板端 NPU 运行时）
- `flask`、`pymupdf`（服务端）
- `requests`（客户端）
- `numpy`、`transformers==4.55.0`、`Pillow`（推理依赖）

板端激活 venv：

```bash
source /userdata/venv/bin/activate
```

如需补装依赖（清华源）：

```bash
pip install -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple flask pymupdf requests
```

## 一、启动服务端

```bash
ssh root@192.168.46.102
source /userdata/venv/bin/activate
cd /root/demo_paddleocr_vl/rknn3-model-zoo/examples/paddleocr_vl/rknn3lite

# 前台启动（可看日志）
python3 server.py --port 8080

# 后台启动
nohup python3 server.py --port 8080 > /tmp/rknn3lite_server.log 2>&1 &
```

启动日志出现 `[server] Starting on 0.0.0.0:8080` 即可接受请求。

### 服务端参数

| 参数              | 默认值                                                              | 说明                          |
|-------------------|--------------------------------------------------------------------|-------------------------------|
| `--host`          | `0.0.0.0`                                                          | 监听地址                       |
| `--port`          | `8080`                                                             | 监听端口                       |
| `--vision_rknn`   | `/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-vision.rknn`     | Vision 模型路径                |
| `--mlpar_rknn`    | `/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-vision-mlp_AR.rknn` | MLP-AR 模型路径               |
| `--llm_rknn`      | `/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-llm.rknn`        | LLM 模型路径                   |
| `--tokenizer_path`| `/userdata/rknn_paddleocr_vl_demo/tokenizer`                       | tokenizer 目录                 |
| `--embed_path`    | `/userdata/rknn_paddleocr_vl_demo/model/PaddleOCR-llm.embed.bin`   | LLM embed 文件                 |
| `--position_embed`| `/userdata/rknn_paddleocr_vl_demo/model/position_embedding_model.bin` | 位置嵌入文件（缺失时自动在线生成）|
| `--target`        | `rk1820`                                                           | NPU 目标（`rk1820` / `rk1828`）|
| `--core_mask`     | `0xff`                                                             | NPU 核心掩码                   |
| `--max_pdf_pages` | `10`                                                               | 单次 PDF 请求的页数上限         |
| `--default_dpi`   | `200`                                                              | PDF 渲染默认 DPI               |

## 二、API 接口

### 1. `POST /ocr` — 上传图像或 PDF

**请求（multipart/form-data）：**

| 字段           | 类型   | 必填 | 默认值 | 说明                                            |
|----------------|--------|------|--------|------------------------------------------------|
| `file`         | file   | 是   | —      | 图像（PNG/JPG/JPEG/BMP/WEBP）或 PDF 文件         |
| `prompt`       | string | 否   | `OCR:` | 自定义 prompt 文本（仅当 `prompt_type` 未知时使用）|
| `prompt_type`  | string | 否   | `ocr`  | 预设 prompt 类型                                |
| `dpi`          | int    | 否   | `200`  | PDF 渲染 DPI（仅对 PDF 有效）                    |
| `max_pages`    | int    | 否   | `10`   | PDF 最大页数，服务端会强制 clamp 到 `--max_pdf_pages`|

文件类型通过魔数 + 扩展名判定：魔数优先，扩展名兜底。冲突时以魔数为准。

**响应 — 图像（JSON）：**

```json
{
  "type": "image",
  "text": "识别出的文字内容",
  "markdown": "识别出的文字内容",
  "metrics": { ... },
  "truncated": false
}
```

**响应 — PDF（JSON）：**

```json
{
  "type": "pdf",
  "text": "第 1 页文本\n\n第 2 页文本",
  "markdown": "## Page 1\n\n第 1 页文本\n\n---\n\n## Page 2\n\n第 2 页文本",
  "metrics": { ... },
  "truncated": false,
  "total_pages": 2,
  "pages": [
    { "page": 1, "text": "...", "markdown": "## Page 1\n\n..." },
    { "page": 2, "text": "...", "markdown": "## Page 2\n\n..." }
  ]
}
```

`metrics` 字段对图像为本次推理的指标；对 PDF 为第 1 页的指标（每页都会在服务端 stdout 打印一次）。`truncated` 为 `true` 表示 PDF 实际页数超过 `max_pages` 上限被截断。

**curl 示例 — 图像：**

```bash
curl -X POST http://192.168.46.102:8080/ocr \
  -F "file=@/userdata/rknn_paddleocr_vl_demo/model/test.png" \
  -F "prompt_type=ocr"
```

**curl 示例 — PDF：**

```bash
curl -X POST http://192.168.46.102:8080/ocr \
  -F "file=@/tmp/doc.pdf" \
  -F "prompt_type=ocr" \
  -F "dpi=300" \
  -F "max_pages=5"
```

### 2. `GET /health` — 健康检查

```bash
curl http://192.168.46.102:8080/health
```

```json
{
  "status": "ok",
  "model_dir": "/userdata/rknn_paddleocr_vl_demo/model",
  "target": "rk1820"
}
```

`status` 为 `not_ready` 表示模型尚未加载完成。

## 三、Prompt 参数说明

`prompt_type` 优先于 `prompt`。`prompt_type` 命中预设时忽略 `prompt`；未命中时使用 `prompt` 字段的自定义文本；两者都缺省则回退到 `OCR:`。

| `prompt_type` | 实际 prompt 文本         | 用途         |
|---------------|--------------------------|-------------|
| `ocr`         | `OCR:`                   | 文字识别（默认）|
| `table`       | `Table Recognition:`     | 表格识别      |
| `chart`       | `Chart Recognition:`     | 图表识别      |
| `formula`     | `Formula Recognition:`   | 公式识别      |
| `image`       | `Image Recognition:`     | 图像描述      |

实际推理时 prompt 会被前缀 `<image> `（图像占位符）。

## 四、客户端使用

```bash
# 图像 OCR（默认）
python3 client.py --file /userdata/rknn_paddleocr_vl_demo/model/test.png

# 指定服务端
python3 client.py --server http://192.168.46.102:8080 --file test.png

# PDF 识别
python3 client.py --file doc.pdf --max_pages 5 --dpi 300

# 表格识别
python3 client.py --file table.png --prompt_type table

# 自定义 prompt（prompt_type 设为非预设值）
python3 client.py --file test.png --prompt_type custom --prompt "请将图中中文翻译为英文"
```

### 客户端参数

| 参数             | 默认值                          | 说明                              |
|------------------|--------------------------------|----------------------------------|
| `--server`       | `http://192.168.46.102:8080`   | 服务端地址                         |
| `--file`         | （必填）                        | 图像或 PDF 文件路径                |
| `--prompt`       | `OCR:`                         | 自定义 prompt 文本                 |
| `--prompt_type`  | `ocr`                          | 预设 prompt 类型                   |
| `--dpi`          | `200`                          | PDF 渲染 DPI                      |
| `--max_pages`    | `10`                           | PDF 最大页数                       |
| `--timeout`      | `600`                          | HTTP 超时（秒）                    |

客户端会打印 OCR 文本、Markdown 拼接结果（PDF 模式按 `## Page N` 分页），以及性能指标表。

## 五、性能指标说明

服务端每次推理（PDF 为每页）会在 stdout 打印一次性能表；客户端收到响应后也打印一次。`metrics` 字段含义：

| 指标              | 单位    | 说明                              |
|-------------------|--------|-----------------------------------|
| `vision_latency`  | ms     | 视觉模型推理耗时                    |
| `prefill_latency` | ms     | Prefill 阶段耗时（首 token 前）     |
| `decode_latency`  | ms     | Decode 阶段耗时（生成 token）       |
| `ttft`            | ms     | Time To First Token                |
| `prefill_tokens`  | 个     | Prefill 阶段 token 数               |
| `decode_tokens`   | 个     | Decode 阶段 token 数                |
| `prefill_tps`     | tok/s  | Prefill 吞吐率                      |
| `prefill_tpt`     | ms/tok | Prefill 每 token 耗时               |
| `decode_tps`      | tok/s  | Decode 吞吐率                       |
| `decode_tpt`      | ms/tok | Decode 每 token 耗时                |
| `tps`             | tok/s  | 整体吞吐率                          |
| `tpt`             | ms/tok | 整体每 token 耗时                    |

## 六、单元测试

`tests/` 目录下的测试不依赖 NPU，可在本地或板端运行：

```bash
cd paddleocr_vl/rknn3lite
python3 -m pytest tests/ -v
```

覆盖范围：`_detect_type` 文件类型判定、`_build_page_markdown` 分页 Markdown、`EngineConfig` 默认值、`_resolve_prompt` 模板解析、`_compute_metrics` 指标计算、`_generate_position_embedding_on_the_fly` 形状校验、与 `inference.py` 常量/参数一致性。

## 七、注意事项

1. 服务端启动加载模型需要数秒，等待 `[server] Starting on ...` 日志后再发请求。
2. 推理为串行处理（`threaded=False`），同一时刻只处理一个请求；并发请求会排队。
3. PDF 处理时每页渲染为 PNG 后独立推理，N 页 PDF 约为单图耗时的 N 倍。
4. 上传文件以临时文件落盘，请求结束后自动清理；PDF 每页的 PNG 也会在 finally 块清理。
5. `position_embedding_model.bin` 缺失时自动在线生成（`_generate_position_embedding_on_the_fly`），不影响功能。
6. NPU 同一时刻只能被一个进程占用，`inference.py` 与 `server.py` 不能同时运行；切换前先停掉另一个。
7. `rknn3_transfer` 进程不可被 kill，否则 NPU 推理失败。
