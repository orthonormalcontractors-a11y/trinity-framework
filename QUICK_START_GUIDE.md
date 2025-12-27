# Quick Start Guide - Trinity Framework

## 问题：STOUT 不可用错误

如果您看到 "STOUT 不可用" 的错误，这意味着您没有在正确的 conda 环境中运行应用程序。

## 解决方案

### 方法 1：使用启动脚本（推荐）

在终端中运行：

```bash
cd "/Users/amy/OTR DNA"
./run.sh
```

或者使用完整启动脚本：

```bash
cd "/Users/amy/OTR DNA"
./start_with_stout.sh
```

### 方法 2：手动激活环境

在终端中运行：

```bash
cd "/Users/amy/OTR DNA"
conda activate trinity-stout
export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home
python trinity_app.py
```

## 验证环境

运行以下命令验证环境是否正确：

```bash
conda activate trinity-stout
python -c "from STOUT import translate_forward; print('✅ STOUT 可用')"
```

如果看到 "✅ STOUT 可用"，说明环境配置正确。

## 常见问题

### 1. 找不到 conda 命令

确保 conda 已正确安装并初始化。运行：

```bash
# 对于 bash
source ~/miniconda3/etc/profile.d/conda.sh

# 对于 zsh
source ~/miniconda3/etc/profile.d/conda.sh
```

### 2. trinity-stout 环境不存在

创建环境并安装依赖：

```bash
conda create -n trinity-stout python=3.10
conda activate trinity-stout
conda install -c decimer stout-pypi
pip install -r requirements.txt
```

### 3. Java 未找到

安装 Java：

```bash
brew install openjdk@11
export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home
```

## 新功能：脚本环境和基因分析

现在 Trinity Framework 包含两个新功能：

### 1. 脚本环境（Scripting Environment）

- 在 GUI 中编写和执行 Python 脚本
- 交互式 REPL 控制台
- 访问所有 Trinity 模块
- 保存和加载脚本

### 2. 基因分析可视化（Gene Analysis）

- MATLAB 风格的图表
- 突变可能性分析
- 热点评分可视化
- 世代演化分析
- 张量范数分析
- 综合分析仪表板

使用这些功能时，确保在正确的环境中运行应用程序。

