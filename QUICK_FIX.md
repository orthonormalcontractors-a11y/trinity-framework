# 🔧 快速修复：STOUT 模块未找到

## 问题
错误信息：`No module named 'STOUT'`

## 原因
您没有在 `trinity-stout` conda 环境中运行应用程序。

## 立即解决方案

### 方法 1: 使用快速启动脚本（最简单）

```bash
cd "/Users/amy/OTR DNA"
./run.sh
```

### 方法 2: 手动激活环境

```bash
# 1. 切换到项目目录
cd "/Users/amy/OTR DNA"

# 2. 设置 Java
export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home

# 3. 激活 conda 环境（重要！）
conda activate trinity-stout

# 4. 验证环境
which python
# 应该显示: .../trinity-stout/bin/python

# 5. 运行应用程序
python trinity_app.py
```

### 方法 3: 使用完整启动脚本

```bash
"/Users/amy/OTR DNA/start_with_stout.sh"
```

## 验证

运行前验证环境：

```bash
conda activate trinity-stout
which python
# 应该显示: /Users/amy/miniconda3/envs/trinity-stout/bin/python

python -c "from STOUT import translate_forward; print('✅ STOUT 可用')"
# 应该输出: ✅ STOUT 可用
```

## 关键点

- ✅ **必须激活 conda 环境**: `conda activate trinity-stout`
- ✅ **STOUT 只在 trinity-stout 环境中**: 系统 Python 没有 STOUT
- ✅ **使用启动脚本**: 自动处理所有配置

## 如果仍然失败

检查 STOUT 是否真的安装在环境中：

```bash
conda activate trinity-stout
conda list | grep stout
# 应该显示: stout-pypi

python -c "import STOUT; print(STOUT.__file__)"
# 应该显示 STOUT 的安装路径
```

