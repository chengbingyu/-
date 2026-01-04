"""
测试matplotlib中文字体配置
Test Matplotlib Chinese Font Configuration
"""

import matplotlib
import matplotlib.pyplot as plt
import platform
import os

def setup_chinese_font():
    """配置matplotlib中文字体"""
    system = platform.system()
    
    # 可用中文字体列表（按优先级排序）
    if system == 'Darwin':  # macOS
        font_names = ['Hei', 'STHeiti', 'PingFang HK', 'Heiti TC', 'LiHei Pro']
    elif system == 'Linux':
        font_names = ['WenQuanYi Zen Hei', 'Droid Sans Fallback', 'SimHei']
    elif system == 'Windows':
        font_names = ['SimHei', 'Microsoft YaHei', 'SimSun']
    else:
        font_names = ['SimHei']
    
    # 查找可用的中文字体
    import matplotlib.font_manager as fm
    available_fonts = set(f.name for f in fm.fontManager.ttflist)
    
    selected_font = None
    for font_name in font_names:
        if font_name in available_fonts:
            selected_font = font_name
            break
    
    if selected_font:
        matplotlib.rcParams['font.sans-serif'] = [selected_font] + matplotlib.rcParams['font.sans-serif']
        matplotlib.rcParams['axes.unicode_minus'] = False
        print(f"✓ 已配置中文字体: {selected_font}")
        return True
    else:
        print(f"✗ 警告: 未找到中文字体，可用字体: {list(available_fonts)[:5]}")
        return False

def test_chinese_font():
    """测试中文字体显示"""
    print("=" * 60)
    print("测试matplotlib中文字体配置")
    print("=" * 60)
    
    # 配置中文字体
    success = setup_chinese_font()
    
    # 创建测试图表
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('中文字体测试 / Chinese Font Test', fontsize=16)
    
    # 测试1：标题和标签
    axes[0, 0].plot([1, 2, 3, 4], [1, 4, 2, 3], 'b-', linewidth=2)
    axes[0, 0].set_title('测试图表1：标题和标签', fontsize=14)
    axes[0, 0].set_xlabel('X轴标签', fontsize=12)
    axes[0, 0].set_ylabel('Y轴标签', fontsize=12)
    axes[0, 0].grid(True, alpha=0.3)
    
    # 测试2：图例
    axes[0, 1].plot([1, 2, 3, 4], [1, 2, 3, 4], 'r-', label='红色线条')
    axes[0, 1].plot([1, 2, 3, 4], [4, 3, 2, 1], 'b-', label='蓝色线条')
    axes[0, 1].set_title('测试图表2：图例', fontsize=14)
    axes[0, 1].set_xlabel('X轴', fontsize=12)
    axes[0, 1].set_ylabel('Y轴', fontsize=12)
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 测试3：文本标注
    axes[1, 0].bar(['类别A', '类别B', '类别C'], [10, 20, 15], color=['red', 'green', 'blue'])
    axes[1, 0].set_title('测试图表3：柱状图', fontsize=14)
    axes[1, 0].set_xlabel('类别', fontsize=12)
    axes[1, 0].set_ylabel('数值', fontsize=12)
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # 测试4：特殊字符
    x = [1, 2, 3, 4, 5]
    y1 = [1, 2, 3, 2, 1]
    y2 = [2, 1, 2, 3, 2]
    axes[1, 1].plot(x, y1, 'g-', label='数据集1')
    axes[1, 1].plot(x, y2, 'm-', label='数据集2')
    axes[1, 1].set_title('测试图表4：特殊字符 (α, β, γ)', fontsize=14)
    axes[1, 1].set_xlabel('时间 (小时)', fontsize=12)
    axes[1, 1].set_ylabel('温度 (°C)', fontsize=12)
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存测试图片
    output_path = 'test_chinese_font.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ 测试图表已保存到: {output_path}")
    
    # 显示当前字体配置
    print("\n当前matplotlib字体配置:")
    print(f"  sans-serif: {matplotlib.rcParams['font.sans-serif']}")
    print(f"  axes.unicode_minus: {matplotlib.rcParams['axes.unicode_minus']}")
    
    # 检查字体文件
    print("\n字体文件检查:")
    system = platform.system()
    if system == 'Darwin':
        font_paths = [
            '/System/Library/Fonts/PingFang.ttc',
            '/System/Library/Fonts/PingFang SC.ttc',
            '/System/Library/Fonts/STHeiti Light.ttc',
        ]
    elif system == 'Linux':
        font_paths = [
            '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
            '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf',
        ]
    elif system == 'Windows':
        font_paths = [
            'C:/Windows/Fonts/simhei.ttf',
            'C:/Windows/Fonts/simsun.ttc',
        ]
    else:
        font_paths = []
    
    for font_path in font_paths:
        exists = '✓' if os.path.exists(font_path) else '✗'
        print(f"  {exists} {font_path}")
    
    print("\n" + "=" * 60)
    if success:
        print("✓ 中文字体配置成功！")
    else:
        print("✗ 中文字体配置失败，请手动安装中文字体")
    print("=" * 60)
    
    plt.show()

if __name__ == '__main__':
    test_chinese_font()