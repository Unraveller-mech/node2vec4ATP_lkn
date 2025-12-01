# -*- coding: utf-8 -*-
"""
随机变量矩的意义演示

这个脚本通过可视化和计算，帮助理解随机变量各阶矩的统计意义。
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

def calculate_moments(data):
    """
    计算随机变量的各阶矩
    
    Args:
        data: 随机变量的样本数据
        
    Returns:
        dict: 包含各阶矩的字典
    """
    mean = np.mean(data)
    variance = np.var(data, ddof=0)  # 总体方差
    std = np.std(data, ddof=0)
    
    # 计算各阶原点矩
    raw_moments = {
        '1st (mean)': mean,
        '2nd': np.mean(data**2),
        '3rd': np.mean(data**3),
        '4th': np.mean(data**4)
    }
    
    # 计算中心矩
    centered_data = data - mean
    central_moments = {
        '1st (should be 0)': np.mean(centered_data),
        '2nd (variance)': np.var(centered_data, ddof=0),
        '3rd': np.mean(centered_data**3),
        '4th': np.mean(centered_data**4)
    }
    
    # 计算标准化矩
    standardized_data = centered_data / std if std > 0 else centered_data
    skewness = np.mean(standardized_data**3)
    kurtosis = np.mean(standardized_data**4)
    
    return {
        'mean': mean,
        'variance': variance,
        'std': std,
        'raw_moments': raw_moments,
        'central_moments': central_moments,
        'skewness': skewness,
        'kurtosis': kurtosis
    }

def plot_distribution_comparison():
    """
    比较不同分布的矩特征
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('不同分布的矩特征比较', fontsize=16, fontweight='bold')
    
    # 1. 正态分布（对称，中等峰度）
    normal_data = np.random.normal(0, 1, 10000)
    moments_normal = calculate_moments(normal_data)
    
    axes[0, 0].hist(normal_data, bins=50, density=True, alpha=0.7, color='blue')
    axes[0, 0].set_title(f'正态分布\n均值={moments_normal["mean"]:.3f}, '
                        f'方差={moments_normal["variance"]:.3f}\n'
                        f'偏度={moments_normal["skewness"]:.3f}, '
                        f'峰度={moments_normal["kurtosis"]:.3f}')
    axes[0, 0].set_xlabel('值')
    axes[0, 0].set_ylabel('概率密度')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 右偏分布（指数分布）
    exponential_data = np.random.exponential(2, 10000)
    moments_exp = calculate_moments(exponential_data)
    
    axes[0, 1].hist(exponential_data, bins=50, density=True, alpha=0.7, color='red')
    axes[0, 1].set_title(f'指数分布（右偏）\n均值={moments_exp["mean"]:.3f}, '
                        f'方差={moments_exp["variance"]:.3f}\n'
                        f'偏度={moments_exp["skewness"]:.3f}, '
                        f'峰度={moments_exp["kurtosis"]:.3f}')
    axes[0, 1].set_xlabel('值')
    axes[0, 1].set_ylabel('概率密度')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 高峰度分布（t分布，自由度小）
    t_data = np.random.standard_t(3, 10000)
    moments_t = calculate_moments(t_data)
    
    axes[1, 0].hist(t_data, bins=50, density=True, alpha=0.7, color='green')
    axes[1, 0].set_title(f't分布（高峰度，厚尾）\n均值={moments_t["mean"]:.3f}, '
                        f'方差={moments_t["variance"]:.3f}\n'
                        f'偏度={moments_t["skewness"]:.3f}, '
                        f'峰度={moments_t["kurtosis"]:.3f}')
    axes[1, 0].set_xlabel('值')
    axes[1, 0].set_ylabel('概率密度')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 均匀分布（低峰度）
    uniform_data = np.random.uniform(-3, 3, 10000)
    moments_uniform = calculate_moments(uniform_data)
    
    axes[1, 1].hist(uniform_data, bins=50, density=True, alpha=0.7, color='orange')
    axes[1, 1].set_title(f'均匀分布（低峰度）\n均值={moments_uniform["mean"]:.3f}, '
                        f'方差={moments_uniform["variance"]:.3f}\n'
                        f'偏度={moments_uniform["skewness"]:.3f}, '
                        f'峰度={moments_uniform["kurtosis"]:.3f}')
    axes[1, 1].set_xlabel('值')
    axes[1, 1].set_ylabel('概率密度')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('moments_comparison.png', dpi=300, bbox_inches='tight')
    print("分布比较图已保存为 moments_comparison.png")
    plt.close()

def demonstrate_moment_meaning():
    """
    演示各阶矩的直观意义
    """
    # 生成一个示例数据集
    np.random.seed(42)
    data = np.random.normal(5, 2, 10000)
    
    moments = calculate_moments(data)
    
    print("=" * 60)
    print("随机变量矩的意义演示")
    print("=" * 60)
    print(f"\n样本数据：正态分布，n=10000")
    print(f"\n【一阶矩 - 均值（期望值）】")
    print(f"  值: {moments['mean']:.4f}")
    print(f"  意义: 描述数据的中心位置，所有数据的'重心'")
    print(f"  物理类比: 质量分布的重心位置")
    
    print(f"\n【二阶矩 - 方差】")
    print(f"  值: {moments['variance']:.4f}")
    print(f"  标准差: {moments['std']:.4f}")
    print(f"  意义: 描述数据相对于均值的分散程度")
    print(f"  物理类比: 质量分布相对于重心的分散程度")
    
    print(f"\n【三阶矩 - 偏度】")
    print(f"  值: {moments['skewness']:.4f}")
    print(f"  意义: 描述分布的不对称性")
    if abs(moments['skewness']) < 0.1:
        print(f"  解释: 接近0，分布基本对称")
    elif moments['skewness'] > 0:
        print(f"  解释: 正值，右偏分布（右侧尾部更长）")
    else:
        print(f"  解释: 负值，左偏分布（左侧尾部更长）")
    
    print(f"\n【四阶矩 - 峰度】")
    print(f"  值: {moments['kurtosis']:.4f}")
    print(f"  意义: 描述分布的尾部厚度和峰值尖锐程度")
    if moments['kurtosis'] > 3:
        print(f"  解释: 大于3，尖峰厚尾分布（极端值概率更高）")
    elif moments['kurtosis'] < 3:
        print(f"  解释: 小于3，平峰薄尾分布（极端值概率更低）")
    else:
        print(f"  解释: 等于3，与正态分布相同")
    
    print(f"\n【各阶原点矩】")
    for order, value in moments['raw_moments'].items():
        print(f"  {order}阶矩: {value:.4f}")
    
    print(f"\n【各阶中心矩】")
    for order, value in moments['central_moments'].items():
        print(f"  {order}阶矩: {value:.4f}")
    
    print("\n" + "=" * 60)

def visualize_moment_effects():
    """
    可视化不同矩参数对分布形状的影响
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('矩参数对分布形状的影响', fontsize=16, fontweight='bold')
    
    x = np.linspace(-5, 5, 1000)
    
    # 1. 不同均值（一阶矩）的影响
    ax = axes[0, 0]
    for mu in [-2, 0, 2]:
        y = stats.norm.pdf(x, mu, 1)
        ax.plot(x, y, label=f'均值={mu}', linewidth=2)
    ax.set_title('一阶矩（均值）的影响：改变分布的位置')
    ax.set_xlabel('值')
    ax.set_ylabel('概率密度')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. 不同方差（二阶矩）的影响
    ax = axes[0, 1]
    for sigma in [0.5, 1, 2]:
        y = stats.norm.pdf(x, 0, sigma)
        ax.plot(x, y, label=f'标准差={sigma}', linewidth=2)
    ax.set_title('二阶矩（方差）的影响：改变分布的离散程度')
    ax.set_xlabel('值')
    ax.set_ylabel('概率密度')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. 不同偏度（三阶矩）的影响
    ax = axes[1, 0]
    # 使用偏态正态分布
    from scipy.stats import skewnorm
    for a in [-3, 0, 3]:
        y = skewnorm.pdf(x, a, 0, 1)
        moments = calculate_moments(skewnorm.rvs(a, 0, 1, size=10000))
        ax.plot(x, y, label=f'偏度≈{moments["skewness"]:.2f}', linewidth=2)
    ax.set_title('三阶矩（偏度）的影响：改变分布的不对称性')
    ax.set_xlabel('值')
    ax.set_ylabel('概率密度')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. 不同峰度（四阶矩）的影响
    ax = axes[1, 1]
    # 比较正态分布和t分布
    y_normal = stats.norm.pdf(x, 0, 1)
    y_t = stats.t.pdf(x, 3)  # 自由度3的t分布
    ax.plot(x, y_normal, label='正态分布（峰度=3）', linewidth=2)
    ax.plot(x, y_t, label='t分布（峰度>3，厚尾）', linewidth=2)
    ax.set_title('四阶矩（峰度）的影响：改变分布的尾部厚度')
    ax.set_xlabel('值')
    ax.set_ylabel('概率密度')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-4, 4)
    
    plt.tight_layout()
    plt.savefig('moment_effects.png', dpi=300, bbox_inches='tight')
    print("矩影响图已保存为 moment_effects.png")
    plt.close()

def moment_generating_function_demo():
    """
    演示矩生成函数的概念
    """
    print("\n" + "=" * 60)
    print("矩生成函数（MGF）演示")
    print("=" * 60)
    
    # 对于正态分布 N(μ, σ²)，MGF = exp(μt + σ²t²/2)
    mu, sigma = 0, 1
    
    def normal_mgf(t):
        """正态分布的矩生成函数"""
        return np.exp(mu * t + (sigma**2 * t**2) / 2)
    
    def mgf_derivative(t, order):
        """计算MGF的n阶导数（数值方法）"""
        h = 1e-5
        if order == 0:
            return normal_mgf(t)
        elif order == 1:
            return (normal_mgf(t + h) - normal_mgf(t - h)) / (2 * h)
        else:
            # 递归计算高阶导数
            prev = mgf_derivative(t, order - 1)
            return (mgf_derivative(t + h, order - 1) - 
                   mgf_derivative(t - h, order - 1)) / (2 * h)
    
    print("\n通过矩生成函数计算各阶矩：")
    print("MGF(t) = exp(μt + σ²t²/2) 对于正态分布 N(0, 1)")
    print("\n各阶矩 = MGF的n阶导数在t=0处的值：")
    
    for k in range(1, 5):
        moment = mgf_derivative(0, k)
        print(f"  {k}阶矩: {moment:.6f}")
    
    # 理论值验证
    print("\n理论值验证（对于N(0,1)）：")
    print("  1阶矩（均值）: 0")
    print("  2阶矩: 1")
    print("  3阶矩: 0")
    print("  4阶矩: 3")
    
    print("\n" + "=" * 60)

def main():
    """
    主函数
    """
    print("开始演示随机变量矩的意义...\n")
    
    # 1. 计算并展示矩的意义
    demonstrate_moment_meaning()
    
    # 2. 比较不同分布的矩
    print("\n生成分布比较图...")
    plot_distribution_comparison()
    
    # 3. 可视化矩参数的影响
    print("\n生成矩影响图...")
    visualize_moment_effects()
    
    # 4. 矩生成函数演示
    moment_generating_function_demo()
    
    print("\n演示完成！")
    print("\n生成的文件：")
    print("  - moments_comparison.png: 不同分布的矩特征比较")
    print("  - moment_effects.png: 矩参数对分布形状的影响")

if __name__ == "__main__":
    main()
