# 豆包图片去水印（Qt 桌面版，可打包成 Windows 绿色软件）

去除豆包生成图片上的「豆包 AI生成」水印。**不需要 ComfyUI、不需要显卡**，CPU 上每张约 1 秒。

- 把图片或整个文件夹拖进窗口，自动找到水印位置（任意位置、任意大小），只重画水印那一小块，其余像素不变
- 预览里画出找到的位置；找错或没找到时，开「手动框选」在图上拖一个框，按这个框处理
- 结果列表带缩略图和状态；点「显示原图 / 按住看原图」前后对比
- 输出位置、文件名、格式（保持原格式 / PNG / JPG）、遇到同名文件怎么办，都可以设置，并会记住

**效果范围**：只用 LaMa 修复（相当于 ComfyUI 版里「Flux 精修」关掉时的效果）。水印在纯色、纹理背景上（商品图、卡片、墙面）
很干净；水印压在复杂细节（文字、花纹、人物）上时，补出来的区域会偏模糊。要那种情况下的精细修复，或要超分 / 扩图，用 ComfyUI 版工作流。

## 界面说明

- **左边 任务列表**：添加图片 / 添加文件夹；每行显示缩略图、尺寸、状态（待处理 / 已去除 / 未检测到→右下角 / 已去除（手动） / 出错 / 已跳过）、用时。
  右键某一行可以「重新处理这张」「打开原图位置」「移除」。
- **中间 预览**：绿色虚线框 = 自动检测到的水印；橙色 = 没检测到，用的默认右下角位置；蓝色 = 手动框选。
  滚轮缩放，拖动平移。
- **右边 设置**：检测阈值、没检测到时的处理方式、输出位置 / 文件名 / 格式 / JPG 质量 / 同名处理、是否包含子文件夹、运行设备。
- **底部**：「开始处理」只处理状态为「待处理」的图；处理中可以「取消」。

## Windows 上使用

### 方式一：绿色版（推荐，不用装 Python）

两种绿色版，按需要选：

- **单文件版 `DoubaoWatermarkRemover.exe`**：所有东西都打在这一个文件里（约 400 MB），拷到哪都能用，双击运行。
  代价是每次启动要先把自己解压到临时目录（约 1 GB），**窗口要等 10～30 秒才出现**，期间没有任何反馈——这是正常的，别重复双击
  （第二份会提示「程序已经在运行」）。
- **文件夹版**：`DoubaoWatermarkRemover` 文件夹（exe + `_internal`），整个文件夹一起拷，**启动只要 1～2 秒**。

两种的设置都保存在 exe 旁边的 `settings.json`，不写注册表。

绿色版需要在一台 Windows 机器上生成一次（PyInstaller 不能从 Mac 交叉打包），二选一：

- **用 GitHub Actions 生成**（不需要 Windows）：把这个目录推到一个 GitHub 仓库（权重文件不要传，工作流会自己下载转换），然后推一个 `v` 开头的 tag（如 `v2.0.0`），
  或在 Actions 页手动运行 "Build Windows portable"。工作流会先做无界面自检（`--selftest`），通过了才把 `DoubaoWatermarkRemover-windows-exe.zip`（单文件版）和
  `DoubaoWatermarkRemover-windows-folder.zip`（文件夹版）附到仓库的 Releases。
- **在本机生成**：先按下面「方式二」装好环境，然后双击 `build_portable.bat`（单文件版，得到 `dist\DoubaoWatermarkRemover.exe`）
  或 `build_folder.bat`（文件夹版，得到 `dist\DoubaoWatermarkRemover\`）。

### 方式二：用 Python 运行

1. 安装 Python 3.10 ~ 3.12（<https://www.python.org/downloads/windows/>），安装时勾选 **Add python.exe to PATH**
2. 双击 `install.bat`（联网下载约 500 MB，只需一次；失败会自动换国内镜像重试）
3. 双击 `start.bat` 打开窗口；或者把图片 / 文件夹拖到 `drag_and_drop.bat` 上走命令行

Mac / Linux：`pip install -r requirements.txt`，然后 `python -m doubao_wm.app`。

## 命令行

```
DoubaoWatermarkRemover.exe 路径1 [路径2 ...]        打开窗口并载入
DoubaoWatermarkRemover.exe --selftest                无界面自检，结果写到 selftest.log
python -m doubao_wm 图片或文件夹 [...] [-o 输出文件夹] [--threshold 0.4] [--no-fallback] [--recursive] [--skip-existing]
```

## 输出

- 默认：`原图所在文件夹\去水印\原文件名`，不覆盖原图
- jpg 按 95% 质量（可调）重新保存，png 无损；bmp / tif 存成 png

## 常见问题

- **install.bat 提示找不到 Python**：没有安装，或安装时没勾 "Add python.exe to PATH"。双击 python 却弹出 Microsoft Store 也说明没有装。
- **安装很慢或失败**：脚本会自动改用国内镜像（阿里云的 PyTorch 镜像、清华 PyPI）重试；再失败就检查网络后重新运行 `install.bat`（可以重复运行）。
- **杀毒软件报警**：Python + PyTorch 的安装包和 PyInstaller 打包的 exe 偶尔会被误报，选择允许即可。
- **双击没有反应**：看同目录下的 `error.log`。
- **某张图没检测到**：列表里显示「未检测到→右下角」。如果是位置特殊，选中它，开「手动框选」拖一个框，再点「开始处理」；
  如果是整体偏小 / 偏淡，把检测阈值从 0.40 调到 0.30 再「重试选中」。
- **打包（build_portable.bat）失败**：PyInstaller + PyTorch 偶尔缺模块，把报错发给开发者；这条路径还没有在 Windows 上验证过。

## 实现说明

- **检测**：用从真实豆包图片裁出的水印字形模板，在局部对比度图上做多尺度归一化互相关匹配（缩放步长 4.5%），并用局部能量门限排除平坦区域的假匹配。
  阈值 0.40 在 281 张图上验证过：真水印得分 0.79 ~ 0.99，其它图 ≤ 0.35。大图先缩小再搜索，范围按图片宽度自动放宽。
- **修复**：LaMa（big-lama）用普通 PyTorch 重新实现（`doubao_wm/lama_model.py`，网络与原 TorchScript 模型逐层一致），权重在 `models\big-lama-weights.pth`
  （卷积权重以 float16 存储，文件 103 MB，比 float32 小一半；加载后转回 float32 计算）。
  裁剪水印四周 128 像素作参考，修复后羽化贴回；结果与 ComfyUI 版的 LaMa 节点输出差异不超过 1/255，肉眼不可见。
  之所以不用原来的 `big-lama.pt`：它是 TorchScript 格式，PyTorch 2.16 起已移除 `torch.jit.load`。
- 仅用于处理你自己生成或有权处理的图片。
