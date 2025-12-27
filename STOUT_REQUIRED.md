# ✅ STOUT 已配置为必需

## 重要变更

**STOUT 现在是 IUPAC 命名的唯一方法，已禁用所有回退命名。**

如果 STOUT 不可用，应用程序将无法启动并显示明确的错误信息。

## 已完成的配置

1. ✅ **Java 已安装**: OpenJDK 11
2. ✅ **STOUT 已安装**: 在 `trinity-stout` conda 环境中
3. ✅ **代码已更新**: 禁用回退命名，STOUT 为必需
4. ✅ **启动脚本已创建**: `start_with_stout.sh`

## 运行应用程序

### 方法 1: 使用专用启动脚本（推荐）

```bash
"/Users/amy/OTR DNA/start_with_stout.sh"
```

这个脚本会：
- 自动设置 JAVA_HOME
- 激活 conda 环境
- 验证 STOUT 可用性
- 启动应用程序

### 方法 2: 手动启动

```bash
# 1. 切换到项目目录
cd "/Users/amy/OTR DNA"

# 2. 设置 Java 环境变量
export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home
export PATH="$JAVA_HOME/bin:$PATH"

# 3. 激活 conda 环境
conda activate trinity-stout

# 4. 运行应用程序
python trinity_app.py
```

## 验证安装

测试 STOUT 是否正常工作：

```bash
conda activate trinity-stout
export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home
python -c "from STOUT import translate_forward; print(translate_forward('CCC'))"
# 应该输出: propane
```

## 如果遇到错误

### 错误: "STOUT is REQUIRED for IUPAC naming but is not available"

**原因**: STOUT 未安装或 Java 未配置

**解决方案**:
1. 确保 conda 环境已激活: `conda activate trinity-stout`
2. 检查 STOUT 是否安装: `conda list | grep stout`
3. 设置 JAVA_HOME: `export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home`
4. 验证 Java: `$JAVA_HOME/bin/java -version`

### 错误: "Cannot generate IUPAC name: SMILES string is empty"

**原因**: 分子无法生成有效的 SMILES 字符串

**解决方案**: 检查分子生成逻辑，确保能生成有效的 SMILES

### 错误: "STOUT failed to generate IUPAC name"

**原因**: STOUT 无法处理该 SMILES 字符串

**解决方案**: 检查 SMILES 字符串是否有效，或联系开发者

## 永久设置 JAVA_HOME（可选）

如果您想永久设置 JAVA_HOME，可以添加到 `~/.zshrc`:

```bash
echo 'export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home' >> ~/.zshrc
source ~/.zshrc
```

## 当前配置状态

- ✅ Java: OpenJDK 11.0.29
- ✅ STOUT: 2.0.5
- ✅ Conda 环境: trinity-stout (Python 3.10.8)
- ✅ 回退命名: **已禁用**
- ✅ STOUT 测试: 成功（CCC → propane）

## 注意事项

1. **必须使用 STOUT**: 系统不再使用自定义命名逻辑
2. **Java 必需**: 每次运行前确保 JAVA_HOME 已设置
3. **Conda 环境**: 必须在 `trinity-stout` 环境中运行
4. **错误处理**: 如果 STOUT 失败，应用程序会显示明确的错误信息

