# 如何启动 Trinity Framework

## ⚠️ 重要提示

**必须使用启动脚本运行应用程序！** 直接运行 `python trinity_app.py` 会导致 STOUT 功能不可用。

## 🚀 启动方法

### 方法 1：使用启动脚本（推荐）

在终端中运行：

```bash
cd "/Users/amy/OTR DNA"
./run.sh
```

### 方法 2：使用 macOS 启动器（双击运行）

在 Finder 中双击 `launch_trinity.command` 文件。

这将自动：
- ✅ 激活 `trinity-stout` conda 环境
- ✅ 设置 `JAVA_HOME` 环境变量
- ✅ 验证 STOUT 是否可用
- ✅ 在正确的环境中启动应用程序

## ❌ 不要这样做

**不要直接运行：**
```bash
python trinity_app.py  # ❌ 错误！这会导致 STOUT 不可用
```

## 🔍 验证环境

启动脚本会自动验证：
- ✅ Java 已安装并配置
- ✅ Conda 环境已激活
- ✅ STOUT 可用

如果看到 "✅ STOUT 可用" 消息，说明环境配置正确。

## 🆘 故障排除

如果遇到问题：

1. **确保 conda 环境存在：**
   ```bash
   conda env list | grep trinity-stout
   ```

2. **确保 STOUT 已安装：**
   ```bash
   conda activate trinity-stout
   python -c "from STOUT import translate_forward; print('OK')"
   ```

3. **确保 Java 已安装：**
   ```bash
   brew install openjdk@11
   ```

4. **检查启动脚本：**
   ```bash
   cd "/Users/amy/OTR DNA"
   bash -x ./run.sh
   ```

