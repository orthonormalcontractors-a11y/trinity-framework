# 🚀 如何运行 Trinity Framework

## ⚠️ 重要：必须使用正确的环境

应用程序**必须**在 `trinity-stout` conda 环境中运行，因为 STOUT 已安装在该环境中。

## 推荐方法：使用启动脚本

```bash
"/Users/amy/OTR DNA/start_with_stout.sh"
```

这个脚本会：
- ✅ 自动设置 JAVA_HOME
- ✅ 激活 trinity-stout conda 环境
- ✅ 验证 STOUT 可用性
- ✅ 启动应用程序

## 手动运行（如果启动脚本不工作）

```bash
# 1. 切换到项目目录
cd "/Users/amy/OTR DNA"

# 2. 设置 Java 环境变量
export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home
export PATH="$JAVA_HOME/bin:$PATH"

# 3. 激活 conda 环境（重要！）
conda activate trinity-stout

# 4. 验证环境
which python
# 应该显示: /Users/amy/miniconda3/envs/trinity-stout/bin/python

# 5. 验证 STOUT
python -c "from STOUT import translate_forward; print('✅ STOUT 可用')"

# 6. 运行应用程序
python trinity_app.py
```

## 常见错误

### 错误: "No module named 'STOUT'"

**原因**: 没有激活 conda 环境，或使用了错误的 Python

**解决方案**:
```bash
# 检查当前 Python
which python

# 如果显示的不是 trinity-stout 环境，激活它
conda activate trinity-stout

# 再次检查
which python
# 应该显示: .../trinity-stout/bin/python
```

### 错误: "STOUT is REQUIRED for IUPAC naming but is not available"

**原因**: STOUT 模块无法导入（通常是环境问题）

**解决方案**:
1. 确保在 trinity-stout 环境中：
   ```bash
   conda activate trinity-stout
   python -c "import STOUT; print('OK')"
   ```

2. 如果失败，重新安装 STOUT：
   ```bash
   conda activate trinity-stout
   conda install -c decimer stout-pypi -y
   ```

3. 检查 Java：
   ```bash
   export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home
   $JAVA_HOME/bin/java -version
   ```

## 验证安装

运行以下命令验证一切正常：

```bash
conda activate trinity-stout
export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home
cd "/Users/amy/OTR DNA"

# 测试 1: Python 环境
python -c "import sys; print('Python:', sys.executable)"
# 应该显示: .../trinity-stout/bin/python

# 测试 2: STOUT
python -c "from STOUT import translate_forward; print('STOUT:', translate_forward('CCC'))"
# 应该输出: STOUT: propane

# 测试 3: JAX
python -c "import jax; print('JAX:', jax.__version__)"
# 应该显示 JAX 版本

# 如果所有测试通过，运行应用程序
python trinity_app.py
```

## 快速检查清单

运行前检查：
- [ ] 在项目目录: `cd "/Users/amy/OTR DNA"`
- [ ] Conda 环境已激活: `conda activate trinity-stout`
- [ ] Python 路径正确: `which python` 显示 trinity-stout
- [ ] Java 已设置: `export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home`
- [ ] STOUT 可用: `python -c "from STOUT import translate_forward"`

## 提示

如果经常使用，可以创建一个别名：

```bash
# 添加到 ~/.zshrc
alias trinity='cd "/Users/amy/OTR DNA" && export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home && conda activate trinity-stout && python trinity_app.py'
```

然后运行：
```bash
source ~/.zshrc
trinity
```

