# Neurite App

这是一个独立的神经元可视化 App 仓库。GUI、打包脚本和运行时依赖都放在这个目录里，不再要求先进入上层 `connectome` 仓库才能启动。

## 当前第一版能力

- 批量选择或拖入 `.swc` 文件。
- 拖入文件夹时自动递归寻找 `.swc`。
- 在同一个 3D 画布里显示多个神经元。
- 手动开关单个神经元。
- 手动修改单个神经元颜色。
- 搜索脑区 acronym 或 ID。
- 同时显示多个脑区 OBJ。
- 手动开关、删除、改脑区颜色和透明度。

投射终末上色还没有接进 GUI。下一步会把 `NeuronTree.terminaledges` 接到右侧脑区面板，做成一个独立显示模式。

## 本地运行

先安装运行依赖：

```bash
python -m pip install numpy matplotlib pandas PyQt5 pynrrd requests vispy
```

然后在当前目录运行：

```bash
python connectome_viewer.py
```

## 数据目录

第一版默认读取这些本地资源：

- 脑区 OBJ：`data/local/allobj`
- ontology：`data/local/misc/1.json`
- SWC 默认打开位置：`data/local/swcdata`

这些数据很大，不建议直接塞进仓库或软件包。更稳的做法是把数据单独放在本地，然后：

- 启动后在 App 里手动选择数据目录
- 或者提前设置环境变量 `CONNECTOME_DATA_ROOT=/你的/data/local`

## macOS 打包

打包脚本在同一目录：

```bash
bash build_macos.sh
```

它会尝试生成：

- `dist/Neurite.app`
- `dist/Neurite.dmg`

正式发布给其他电脑时，后续还需要加 Developer ID 签名和 Apple notarization。

## Icon

当前放了一个 SVG 源文件：`assets/icon_source.svg`，风格按 Neurite 的极简深色科技视觉做。

最终打包用的 macOS 图标应放在：

```text
assets/app.icns
```

有了 `app.icns` 后，`build_macos.sh` 会自动把它带进 `.app`。

启动加载页使用：

```text
assets/splash.png
```
