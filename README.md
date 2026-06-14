# Image Remove Background — Claude Code Skill

> 一个 Claude Code Skill，用于对**均匀背景色**的图片进行精细抠图，输出透明背景 PNG。
>
> 支持自动检测背景色、保留独立小物体（如金币、彩带）、消除边缘颜色污染。

---

## 效果对比

| 原图 | V1：纯 AI 抠图 | V2：AI + HSV + 去污染 |
|------|---------------|----------------------|
| 带粉色背景 | ❌ 金币/彩带丢失 | ✅ **全部保留** |
| 带粉色背景 | ⚠️ 边缘粉痕 | ✅ **彻底清除** |

## 算法原理

```
输入图片
  ├── AI 抠图 (InSPyReNet) ──→ 主体 mask（软边缘）
  ├── HSV 颜色分割 ──→ 非背景元素 mask（捕获小物体）
  ├── Mask 融合 ──→ 取并集 + 距离变换羽化
  ├── 颜色去污染 ──→ F = (C - B×(1-α)) / α
  └── 粉色验证 ──→ 仍偏粉的像素设为透明
```

详细算法说明：[references/algorithm-detail.md](references/algorithm-detail.md)

---

## 安装

### 前置要求

- **Claude Code CLI**（已安装）
- **Python 3.10+**
- **NVIDIA GPU**（可选，无 GPU 用 CPU 模式）

### 步骤 1：安装 Python 依赖

```bash
pip install transparent-background opencv-python Pillow numpy
```

如需 GPU 加速（CUDA）：
```bash
pip install transparent-background[gpu] opencv-python Pillow numpy
```

### 步骤 2：安装 Skill

#### 方式 A：直接克隆到当前项目（推荐）

```bash
# 进入你当前 Claude Code 项目目录
cd your-project

# 克隆仓库
git clone https://github.com/wholubo/image-remove-bg-skill.git .claude/skills/image-remove-bg

# 删除多余的 README（skill 目录下不需要）
rm .claude/skills/image-remove-bg/README.md
```

#### 方式 B：克隆后手动复制

```bash
git clone https://github.com/wholubo/image-remove-bg-skill.git
cp -r image-remove-bg-skill/* /path/to/your-project/.claude/skills/image-remove-bg/
```

#### 方式 C：安装到全局（所有项目可用）

```bash
# Windows
cp -r image-remove-bg-skill/* $env:USERPROFILE\.claude\skills\image-remove-bg\

# macOS / Linux
cp -r image-remove-bg-skill/* ~/.claude/skills/image-remove-bg/
```

---

## 使用方法

### 方式 1：通过 Claude Code 自动触发

在 Claude Code 中输入以下任何指令，skill 会自动加载：

```
把 D:\Pictures\products 里面的图片背景去掉
帮我对这些图片抠图
remove background from images in this folder
make all images in this directory transparent
```

### 方式 2：直接运行脚本

```bash
# 批量处理整个文件夹
python scripts/remove_bg.py /path/to/images --suffix _nobg

# 处理单张图片
python scripts/remove_bg.py /path/to/image.jpg --suffix _nobg

# 快速预览模式（更快但精度稍低）
python scripts/remove_bg.py /path/to/images --mode fast

# 分析背景色（调试用）
python scripts/analyze_bg_color.py /path/to/image.jpg
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `input` | — | 输入目录（批量）或文件路径（单张） |
| `--suffix` | `_nobg` | 输出文件名后缀（如 `cat_nobg.png`） |
| `--mode` | `base` | AI 模型模式：`base`（精细）/ `fast`（快速）/ `base-nightly`（实验） |
| `--no-jit` | — | 禁用 JIT 优化（兼容性优先） |
| `--device` | 自动检测 | 强制指定 `cpu` 或 `cuda` |

---

## 输出结果

输入文件 `photo.png`，输出文件 `photo_nobg.png`（与原图在同一目录）。

### 文件说明

| 文件 | 说明 |
|------|------|
| `photo.png` | 原图（不被修改） |
| `photo_nobg.png` | **输出结果** — 透明背景 PNG |

---

## 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| "Missing dependencies" | Python 包未安装 | `pip install transparent-background opencv-python Pillow numpy` |
| GPU 未使用 | 无 CUDA 或 PyTorch 版本不匹配 | 使用 `--device cpu` 或安装 `transparent-background[gpu]` |
| 边缘仍有背景色残留 | 去污染阈值偏高 | 降低 `pink_threshold`（`scripts/remove_bg.py` 第 80 行，改为 60 或 40） |
| 小物体被误删 | 背景色检测不够准确 | 运行 `analyze_bg_color.py` 检查检测结果 |
| 首次运行慢 | 正在下载 ~175MB AI 模型 | 等待下载完成，后续会缓存 |
| Python 3.14 兼容 | onnxruntime 不支持 3.14 | 本 skill 使用 PyTorch 版的 `transparent-background`，兼容 3.14 |

---

## 文件结构

```
image-remove-bg/
├── SKILL.md                       # Skill 核心文件（Claude Code 读取入口）
├── scripts/
│   ├── remove_bg.py               # 主处理脚本
│   └── analyze_bg_color.py        # 背景色分析工具
├── references/
│   └── algorithm-detail.md        # 算法原理详细说明
└── README.md                      # 本文件
```

---

## 许可证

MIT
