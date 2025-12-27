# Trinity Framework - 启动指南

## ⚠️ 重要提示

**必须使用启动脚本运行应用程序！** 直接运行 `python trinity_app.py` 会导致 STOUT 不可用的错误。

## 🚀 快速启动

### 方法 1：使用启动脚本（推荐）

在终端中运行：

```bash
cd "/Users/amy/OTR DNA"
./run.sh
```

### 方法 2：手动启动

```bash
cd "/Users/amy/OTR DNA"
conda activate trinity-stout
export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home
export PATH="$JAVA_HOME/bin:$PATH"
python trinity_app.py
```

## ✅ 验证环境

运行以下命令验证环境是否正确配置：

```bash
conda activate trinity-stout
python -c "from STOUT import translate_forward; print('✅ STOUT 可用')"
```

如果看到 "✅ STOUT 可用"，说明环境配置正确。

## 🔧 常见问题

### 问题 1: "STOUT 不可用" 错误

**原因**: 没有在 `trinity-stout` conda 环境中运行应用程序。

**解决方案**: 
- 使用 `./run.sh` 启动脚本
- 或手动激活环境：`conda activate trinity-stout`

### 问题 2: 找不到 conda 命令

**解决方案**:
```bash
# 对于 bash
source ~/miniconda3/etc/profile.d/conda.sh

# 对于 zsh
source ~/miniconda3/etc/profile.d/conda.sh
```

### 问题 3: trinity-stout 环境不存在

**解决方案**:
```bash
conda create -n trinity-stout python=3.10
conda activate trinity-stout
conda install -c decimer stout-pypi
pip install -r requirements.txt
```

### 问题 4: Java 未找到

**解决方案**:
```bash
brew install openjdk@11
export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home
```

## 📋 启动脚本功能

`run.sh` 脚本会自动：
1. ✅ 设置 Java 环境变量
2. ✅ 激活 `trinity-stout` conda 环境
3. ✅ 验证 STOUT 是否可用
4. ✅ 启动 Trinity Framework 应用程序

## 🎯 新功能

Trinity Framework 现在包含：

1. **脚本环境** - 在 GUI 中编写和执行 Python 脚本
2. **基因分析可视化** - MATLAB 风格的基因分析图表

使用这些功能时，确保使用 `./run.sh` 启动应用程序。

