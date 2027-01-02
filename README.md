# 豆包图片去水印（Windows 绿色软件 / 原生单文件版）

去除豆包生成图片上的「豆包 AI生成」水印。**不需要 ComfyUI、不需要显卡**，CPU 上每张约 0.4 秒。

- 把图片或整个文件夹拖进窗口，自动找到水印位置（任意位置、任意大小），只重画水印那一小块，其余像素不变
- 预览里画出找到的位置；找错或没找到时，开「手动框选」在图上拖一个框，按这个框处理
- 结果列表带缩略图和状态；点「显示原图 / 按住看原图」前后对比
- 输出位置、文件名、格式（保持原格式 / PNG / JPG）、遇到同名文件怎么办，都可以设置，并会记住

有两个版本，功能相同、结果一致：

| | 原生版（v3，推荐） | Python 版（v2） |
|---|---|---|
| 单文件 exe 大小 | **约 140 MB**（下载的 zip 110 MB） | 约 340 MB（zip 355 MB） |
| 启动 | 1 秒内出窗口 | 10～30 秒（先把自己解压到临时目录） |
| 依赖 | Windows 10/11；一般自带 VC++ 运行库 | 无 |
| 实现 | Rust + ONNX Runtime + egui，源码在 `rust\` | PyTorch + PySide6，源码在 `doubao_wm\` |

**效果范围**：只用 LaMa 修复（相当于 ComfyUI 版里「Flux 精修」关掉时的效果）。水印在纯色、纹理背景上（商品图、卡片、墙面）
很干净；水印压在复杂细节（文字、花纹、人物）上时，补出来的区域会偏模糊。要那种情况下的精细修复，或要超分 / 扩图，用 ComfyUI 版工作流。

## Windows 上使用

### 原生版（推荐）

1. 到仓库 Releases 下载 `DoubaoWatermarkRemover-native-windows-exe.zip`，解压出来只有一个 `DoubaoWatermarkRemover.exe`，拷到哪都能用，双击运行。
2. 把图片或文件夹拖进窗口，点「开始处理」。结果默认在原图旁边的 `去水印` 文件夹里。

设置保存在 exe 旁边的 `settings.json`，不写注册表。

- **双击提示缺少 `msvcp140.dll` / `vcruntime140.dll`**：这台电脑没有 VC++ 运行库（大多数电脑都有）。下载
  `DoubaoWatermarkRemover-native-windows-portable.zip`，里面是同一个 exe 加上这几个 DLL，一起解压就能用；
  或者装一次微软的 [VC++ 2015-2022 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)。
- **双击没有反应**：看 exe 旁边的 `error.log`。
- 远程桌面 / 虚拟机 / 没有显卡驱动的机器也能打开界面（界面用 DirectX 12，必要时自动退到软件渲染）。

命令行（cmd / PowerShell 里；因为是不带控制台窗口的程序，提示符会立刻返回、处理在后台继续，输出直接打到当前窗口；
想等它做完用 `start /wait DoubaoWatermarkRemover.exe --cli ...`）：

```
DoubaoWatermarkRemover.exe 路径1 [路径2 ...]                  打开窗口并载入
DoubaoWatermarkRemover.exe --cli 图片或文件夹 [...]            命令行处理（已有结果则跳过；--overwrite 覆盖）
                       [-o 输出文件夹] [--threshold 0.4] [--no-fallback] [--recursive] [--quality 95]
                       [--manual X,Y,W,H] [--detect-only]
DoubaoWatermarkRemover.exe --selftest                        无界面自检，结果写到 selftest.log
```

原生版同样用 GitHub Actions 生成（见下），或者在本机编译：装好 Rust 工具链，先按「方式二」准备 Python 环境并生成
`models\lama.onnx`（`python -m doubao_wm.lama --convert big-lama.pt` 得到权重后，`python export\export_lama.py`），
然后在 `rust\` 里 `cargo build --release`，得到 `rust\target\release\DoubaoWatermarkRemover.exe`。
（Mac 上预编译的 ONNX Runtime 静态库链接不过，改用 `cargo build --release --no-default-features --features dynamic-ort,gui`，
并把 `ORT_DYLIB_PATH` 指向一个 `libonnxruntime.dylib`，例如 Python 包 onnxruntime 里的那个。）

### Python 版：方式一：绿色版（不用装 Python）

两种绿色版，按需要选：

- **单文件版 `DoubaoWatermarkRemover.exe`**：所有东西都打在这一个文件里（约 400 MB），拷到哪都能用，双击运行。
  代价是每次启动要先把自己解压到临时目录（约 1 GB），**窗口要等 10～30 秒才出现**，期间没有任何反馈——这是正常的，别重复双击
  （第二份会提示「程序已经在运行」）。
- **文件夹版**：`DoubaoWatermarkRemover` 文件夹（exe + `_internal`），整个文件夹一起拷，**启动只要 1～2 秒**。

两种的设置都保存在 exe 旁边的 `settings.json`，不写注册表。

绿色版需要在一台 Windows 机器上生成一次（PyInstaller 不能从 Mac 交叉打包），二选一：

- **用 GitHub Actions 生成**（不需要 Windows）：把这个目录推到一个 GitHub 仓库（权重文件不要传，工作流会自己下载转换），然后推一个 `v2` 开头的 tag（如 `v2.0.1`），
  或在 Actions 页手动运行 "Build Windows portable"。工作流会先做无界面自检（`--selftest`），通过了才把 `DoubaoWatermarkRemover-windows-exe.zip`（单文件版）和
  `DoubaoWatermarkRemover-windows-folder.zip`（文件夹版）附到仓库的 Releases。原生版是推 `v3` 开头的 tag，或手动运行 "Build Windows native exe"。
- **在本机生成**：先按下面「方式二」装好环境，然后双击 `build_portable.bat`（单文件版，得到 `dist\DoubaoWatermarkRemover.exe`）
  或 `build_folder.bat`（文件夹版，得到 `dist\DoubaoWatermarkRemover\`）。

### Python 版：方式二：用 Python 运行

1. 安装 Python 3.10 ~ 3.12（<https://www.python.org/downloads/windows/>），安装时勾选 **Add python.exe to PATH**
2. 双击 `install.bat`（联网下载约 500 MB，只需一次；失败会自动换国内镜像重试）
3. 双击 `start.bat` 打开窗口；或者把图片 / 文件夹拖到 `drag_and_drop.bat` 上走命令行

Mac / Linux：`pip install -r requirements.txt`，然后 `python -m doubao_wm.app`。

## 界面说明

- **左边 任务列表**：添加图片 / 添加文件夹；每行显示缩略图、尺寸、状态（待处理 / 已去除 / 未检测到→右下角 / 已去除（手动） / 出错 / 已跳过）、用时。
  右键某一行可以「重新处理这张」「打开原图位置」「移除」。
- **中间 预览**：绿色框 = 自动检测到的水印；橙色 = 没检测到，用的默认右下角位置；蓝色 = 手动框选。
  Ctrl/⌘ + 滚轮缩放，「适合窗口」回到整图。
- **右边 设置**：检测阈值、没检测到时的处理方式、输出位置 / 文件名 / 格式 / JPG 质量 / 同名处理、是否包含子文件夹。
- **底部**：「开始处理」只处理状态为「待处理」的图；处理中可以「取消」；「日志」展开处理记录。

## 命令行（Python 版）

```
python -m doubao_wm 图片或文件夹 [...] [-o 输出文件夹] [--threshold 0.4] [--no-fallback] [--recursive] [--skip-existing]
```

## 输出

- 默认：`原图所在文件夹\去水印\原文件名`，不覆盖原图
- jpg 按 95% 质量（可调）重新保存，png 无损；bmp / tif 存成 png；保留原图的方向信息和色彩配置（ICC）

## 常见问题

- **某张图没检测到**：列表里显示「未检测到→右下角」。如果是位置特殊，选中它，开「手动框选」拖一个框，再点「开始处理」；
  如果是整体偏小 / 偏淡，把检测阈值从 0.40 调到 0.30 再「重试选中」。
- **install.bat 提示找不到 Python**：没有安装，或安装时没勾 "Add python.exe to PATH"。双击 python 却弹出 Microsoft Store 也说明没有装。
- **安装很慢或失败**：脚本会自动改用国内镜像（阿里云的 PyTorch 镜像、清华 PyPI）重试；再失败就检查网络后重新运行 `install.bat`（可以重复运行）。
- **杀毒软件报警**：Python + PyTorch 的安装包和 PyInstaller 打包的 exe 偶尔会被误报，选择允许即可。
- **打包（build_portable.bat）失败**：PyInstaller + PyTorch 偶尔缺模块，把报错发给开发者。

## 实现说明

- **检测**：用从真实豆包图片裁出的水印字形模板，在局部对比度图上做多尺度归一化互相关匹配（缩放步长 4.5%），并用局部能量门限排除平坦区域的假匹配。
  阈值 0.40 在 281 张图上验证过：真水印得分 0.79 ~ 0.99，其它图 ≤ 0.35。大图先缩小再搜索，范围按图片宽度自动放宽。
  Python 版用 OpenCV 的 FFT 做，原生版用 rustfft 自己实现，找到的位置和分数一致。
- **修复**：LaMa（big-lama）用普通 PyTorch 重新实现（`doubao_wm/lama_model.py`，网络与原 TorchScript 模型逐层一致），权重在 `models\big-lama-weights.pth`
  （卷积权重以 float16 存储，文件 103 MB，比 float32 小一半；加载后转回 float32 计算）。
  裁剪水印四周 128 像素作参考，修复后羽化贴回；结果与 ComfyUI 版的 LaMa 节点输出差异不超过 1/255，肉眼不可见。
  之所以不用原来的 `big-lama.pt`：它是 TorchScript 格式，PyTorch 2.16 起已移除 `torch.jit.load`。
- **原生版**（`rust\`）：同一套网络导出成 ONNX（`export/export_lama.py`，`models\lama.onnx` 107 MB，权重 float16 存储），编进 exe，
  由 ONNX Runtime 推理；检测、裁剪、羽化贴回、读写图片（含 EXIF 方向和 ICC）都是 Rust。导出时把 LaMa 里的二维 FFT 改写成等价的
  DFT 矩阵乘法（ONNX Runtime 没有 FFT 算子），精度与 PyTorch 版相差不超过 0.002（输出范围 0～1），
  整条流程的结果与 Python 版逐像素比较不超过 5 个色阶、涉及像素不到 0.3%，肉眼看不出。
- 仅用于处理你自己生成或有权处理的图片。
