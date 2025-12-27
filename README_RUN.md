# 如何运行 Trinity Framework

## 问题
如果您看到错误：
```
python: can't open file '/Users/amy/trinity_app.py': [Errno 2] No such file or directory
```

这是因为您在错误的目录下运行命令。

## 解决方案

### 方法 1: 切换到项目目录（推荐）

```bash
# 1. 切换到项目目录（注意目录名中有空格，需要用引号）
cd "/Users/amy/OTR DNA"

# 2. 激活 conda 环境（如果使用 STOUT）
conda activate trinity-stout

# 3. 运行应用程序
python trinity_app.py
```

### 方法 2: 使用启动脚本

```bash
# 从任何目录运行
"/Users/amy/OTR DNA/run_app.sh"
```

### 方法 3: 使用完整路径

```bash
# 激活环境
conda activate trinity-stout

# 使用完整路径运行
python "/Users/amy/OTR DNA/trinity_app.py"
```

### 方法 4: 创建别名（方便以后使用）

在您的 `~/.zshrc` 或 `~/.bashrc` 文件中添加：

```bash
alias trinity='cd "/Users/amy/OTR DNA" && conda activate trinity-stout && python trinity_app.py'
```

然后运行：
```bash
source ~/.zshrc  # 或 source ~/.bashrc
trinity  # 以后直接运行这个命令即可
```

## 快速命令（复制粘贴）

```bash
cd "/Users/amy/OTR DNA" && conda activate trinity-stout && python trinity_app.py
```

## 验证

运行前可以检查文件是否存在：
```bash
ls -la "/Users/amy/OTR DNA/trinity_app.py"
```

如果文件存在，您应该看到类似输出：
```
-rw-r--r--@ 1 amy  staff  76168 ... trinity_app.py
```

