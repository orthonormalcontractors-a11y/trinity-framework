#!/bin/bash
# 快速启动脚本 - Trinity Framework
# 此脚本确保在正确的 conda 环境中运行应用程序

cd "/Users/amy/OTR DNA"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🚀 启动 Trinity Framework"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# 设置 Java
JAVA_PATH="$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home"
if [ -f "$JAVA_PATH/bin/java" ]; then
    export JAVA_HOME="$JAVA_PATH"
    export PATH="$JAVA_HOME/bin:$PATH"
    # 确保 Java 在 PATH 中优先
    export PATH="$JAVA_HOME/bin:$PATH"
    echo "✅ Java 已配置: $JAVA_HOME"
    echo "   Java 版本: $($JAVA_HOME/bin/java -version 2>&1 | head -1)"
else
    echo "❌ 错误: 找不到 Java"
    echo "请运行: brew install openjdk@11"
    exit 1
fi

# 初始化并激活 conda 环境
if command -v conda &> /dev/null; then
    # 初始化 conda（支持 bash 和 zsh）
    CONDA_BASE=$(conda info --base)
    if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
        source "$CONDA_BASE/etc/profile.d/conda.sh"
    else
        # 尝试使用 conda hook（根据 shell 类型）
        if [ -n "$ZSH_VERSION" ]; then
            eval "$(conda shell.zsh hook 2>/dev/null)"
        else
            eval "$(conda shell.bash hook 2>/dev/null)"
        fi
    fi
    
    conda activate trinity-stout
    if [ $? -ne 0 ]; then
        echo "❌ 错误: 无法激活 trinity-stout 环境"
        echo "请运行: conda activate trinity-stout"
        exit 1
    fi
    echo "✅ Conda 环境已激活: trinity-stout"
    echo "   Python: $(which python)"
else
    echo "❌ 错误: conda 未找到"
    echo "请安装 conda 或使用: conda activate trinity-stout"
    exit 1
fi

# 验证 STOUT（必须在设置 JAVA_HOME 之后）
echo "验证 STOUT..."
# 确保 JAVA_HOME 在 Python 环境中可用
export JAVA_HOME
STOUT_CHECK=$(python -c "from STOUT import translate_forward; print('OK')" 2>&1)
if [ $? -ne 0 ]; then
    echo "❌ 错误: STOUT 不可用"
    echo "错误详情: $STOUT_CHECK"
    echo ""
    echo "请确保:"
    echo "  1. conda activate trinity-stout"
    echo "  2. conda install -c decimer stout-pypi"
    echo "  3. Java 已正确安装: brew install openjdk@11"
    echo "  4. JAVA_HOME 已设置: $JAVA_HOME"
    exit 1
else
    echo "✅ STOUT 可用"
fi

# 运行应用程序
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "启动应用程序..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
python trinity_app.py
