#!/bin/bash
# Trinity Framework 启动脚本 - 使用 STOUT（必需）
# 此脚本确保 Java 和 STOUT 正确配置

cd "/Users/amy/OTR DNA"

# 设置 JAVA_HOME（STOUT 需要）
JAVA_PATH="$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home"
if [ -f "$JAVA_PATH/bin/java" ]; then
    export JAVA_HOME="$JAVA_PATH"
    export PATH="$JAVA_HOME/bin:$PATH"
    echo "✅ Java 已配置: $JAVA_HOME"
    java -version
else
    echo "❌ 错误: 找不到 Java"
    echo "请运行: brew install openjdk@11"
    exit 1
fi

# 激活 conda 环境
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
    echo "   Python 版本: $(python --version)"
else
    echo "❌ 错误: conda 未找到"
    echo "请安装 conda 或使用: conda activate trinity-stout"
    exit 1
fi

# 验证 STOUT
echo "验证 STOUT..."
python -c "from STOUT import translate_forward; print('✅ STOUT 可用')" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ 错误: STOUT 不可用"
    echo "请确保:"
    echo "  1. conda activate trinity-stout"
    echo "  2. conda install -c decimer stout-pypi"
    exit 1
fi

# 启动应用程序
echo ""
echo "🚀 启动 Trinity Framework..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
python trinity_app.py

