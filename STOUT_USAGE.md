# STOUT 安装和使用说明

## ✅ 安装完成

STOUT V2.0 已成功安装在 conda 环境 `trinity-stout` 中。

## ⚠️ 额外要求

STOUT 需要 **Java Runtime Environment (JRE)** 才能运行。

### 安装 Java（macOS）

```bash
# 使用 Homebrew 安装
brew install openjdk@11

# 或者下载并安装 Oracle JDK
# 访问: https://www.oracle.com/java/technologies/downloads/
```

### 安装 Java（Linux）

```bash
# Ubuntu/Debian
sudo apt-get install default-jre

# CentOS/RHEL
sudo yum install java-11-openjdk
```

### 安装 Java（Windows）

下载并安装 Oracle JDK 或 OpenJDK：
- https://www.oracle.com/java/technologies/downloads/
- https://adoptium.net/

## 使用方法

### 选项 1: 在 conda 环境中运行（推荐）

```bash
# 激活 conda 环境
conda activate trinity-stout

# 安装其他依赖（如果需要）
pip install -r requirements.txt

# 运行应用程序
python trinity_app.py
```

### 选项 2: 在当前环境中安装 STOUT

如果您想在当前 Python 环境中使用 STOUT，需要：

1. 确保 Python 版本为 3.10（STOUT 需要 TensorFlow 2.10，只支持 Python 3.8-3.10）
2. 安装 TensorFlow 2.10.1 和 STOUT

```bash
# 注意：这可能会与现有依赖冲突
pip install tensorflow==2.10.1
pip install STOUT-pypi
```

### 选项 3: 使用回退命名（无需安装）

如果 STOUT 不可用，系统会自动使用自定义 IUPAC 命名逻辑。虽然准确性较低，但仍然可用。

## 验证安装

在 conda 环境中测试：

```bash
conda activate trinity-stout
python -c "from STOUT import translate_forward; print(translate_forward('CCC'))"
# 应该输出: propane
```

## 当前状态

- ✅ STOUT 已安装在 `trinity-stout` conda 环境中
- ⚠️ 需要在 conda 环境中运行应用程序才能使用 STOUT
- ✅ 如果不在 conda 环境中，系统会自动使用回退命名

## 注意事项

- STOUT 需要 TensorFlow 2.10，只支持 Python 3.8-3.10
- 如果您的系统是 Python 3.11+，必须使用 conda 环境
- 在 conda 环境中，所有依赖都会自动解决

