# -*- coding: utf-8 -*-
"""
定理图可视化工具

这个脚本提供了交互式可视化工具，用于探索定理之间的关系网络，
包括定理依赖图、相似性网络和社区结构的可视化。
"""

import os
import json
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pyvis.network import Network
from gensim.models import KeyedVectors
from sklearn.manifold import TSNE
from typing import Dict, List, Tuple, Optional
import pandas as pd
from tqdm import tqdm
import pickle
import random

# 配置参数
class Config:
    # 输出路径
    OUTPUT_PATH = "output"
    # 可视化输出路径
    VIZ_PATH = os.path.join(OUTPUT_PATH, "visualization")
    # 嵌入文件路径
    EMBEDDING_PATH = os.path.join(OUTPUT_PATH, "theorem_embeddings.emb")
    # 图文件路径
    GRAPH_PATH = os.path.join(OUTPUT_PATH, "theorem_graph.gexf")
    # 相似性图文件路径
    SIM_GRAPH_PATH = os.path.join(OUTPUT_PATH, "theorem_similarity_graph.gexf")

# 创建输出目录
os.makedirs(Config.VIZ_PATH, exist_ok=True)

def load_graph(graph_path: str = None) -> nx.Graph:
    """
    加载定理图
    
    Args:
        graph_path: 图文件路径
        
    Returns:
        NetworkX图对象
    """
    if graph_path is None:
        graph_path = Config.GRAPH_PATH
        
    try:
        graph = nx.read_gexf(graph_path)
        print(f"成功加载图，包含 {graph.number_of_nodes()} 个节点和 {graph.number_of_edges()} 条边")
        return graph
    except Exception as e:
        print(f"加载图时出错: {e}")
        return None

def load_embeddings(embedding_path: str = None) -> KeyedVectors:
    """
    加载定理嵌入向量
    
    Args:
        embedding_path: 嵌入向量文件路径
        
    Returns:
        KeyedVectors对象，包含定理嵌入向量
    """
    if embedding_path is None:
        embedding_path = Config.EMBEDDING_PATH
        
    try:
        # 尝试加载Word2Vec格式的嵌入向量
        embeddings = KeyedVectors.load_word2vec_format(embedding_path)
        print(f"成功加载嵌入向量，包含 {len(embeddings)} 个定理")
        return embeddings
    except Exception as e:
        print(f"加载嵌入向量时出错: {e}")
        return None

def create_interactive_graph(graph: nx.Graph, output_path: str = None, max_nodes: int = 500):
    """
    创建交互式定理依赖图可视化
    
    Args:
        graph: 定理图
        output_path: 输出路径
        max_nodes: 最大节点数，以避免可视化过于复杂
    """
    if output_path is None:
        output_path = Config.VIZ_PATH
    
    # 如果图太大，选择一个子图
    if graph.number_of_nodes() > max_nodes:
        print(f"图太大，选择前 {max_nodes} 个最重要的节点进行可视化")
        # 使用度中心性选择最重要的节点
        degree_centrality = nx.degree_centrality(graph)
        important_nodes = sorted(degree_centrality, key=degree_centrality.get, reverse=True)[:max_nodes]
        graph = graph.subgraph(important_nodes)
    
    # 创建交互式网络
    net = Network(height="800px", width="100%", notebook=False, directed=True)
    
    # 添加节点
    for node in graph.nodes():
        # 使用节点的度作为节点大小
        size = 10 + graph.degree(node)
        net.add_node(node, label=node, title=node, size=size)
    
    # 添加边
    for source, target in graph.edges():
        net.add_edge(source, target)
    
    # 设置物理布局
    net.barnes_hut(gravity=-80000, central_gravity=0.3, spring_length=250, spring_strength=0.001, damping=0.09)
    
    # 保存为HTML文件
    html_path = os.path.join(output_path, "theorem_dependency_graph.html")
    net.save_graph(html_path)
    
    print(f"交互式定理依赖图已保存到 {html_path}")

def create_3d_embedding_visualization(embeddings: KeyedVectors, output_path: str = None, max_points: int = 1000):
    """
    创建3D嵌入可视化
    
    Args:
        embeddings: 定理嵌入向量
        output_path: 输出路径
        max_points: 最大点数，以避免可视化过于复杂
    """
    if output_path is None:
        output_path = Config.VIZ_PATH
    
    # 获取所有向量
    vectors = embeddings.vectors
    theorem_names = embeddings.index_to_key
    
    # 如果点太多，随机采样
    if len(vectors) > max_points:
        indices = np.random.choice(len(vectors), max_points, replace=False)
        vectors = vectors[indices]
        theorem_names = [theorem_names[i] for i in indices]
    
    # 使用t-SNE降维到3D
    tsne = TSNE(n_components=3, random_state=42, perplexity=30)
    vectors_3d = tsne.fit_transform(vectors)
    
    # 创建3D散点图
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 使用不同颜色表示不同区域的点
    colors = cm.rainbow(np.linspace(0, 1, len(vectors_3d)))
    
    # 绘制散点图
    scatter = ax.scatter(
        vectors_3d[:, 0], 
        vectors_3d[:, 1], 
        vectors_3d[:, 2],
        c=colors,
        alpha=0.7,
        s=50
    )
    
    # 添加标题
    ax.set_title('3D Visualization of Theorem Embeddings')
    
    # 保存图像
    plt.savefig(os.path.join(output_path, '3d_theorem_embeddings.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 创建交互式3D可视化（使用HTML和JavaScript）
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>3D Theorem Embeddings</title>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    </head>
    <body>
        <div id="myDiv" style="width: 100%; height: 800px;"></div>
        <script>
            var data = [{
                x: %s,
                y: %s,
                z: %s,
                mode: 'markers',
                type: 'scatter3d',
                marker: {
                    size: 5,
                    color: %s,
                    colorscale: 'Viridis',
                    opacity: 0.8
                },
                text: %s,
                hoverinfo: 'text'
            }];
            
            var layout = {
                title: '3D Visualization of Theorem Embeddings',
                margin: {l: 0, r: 0, b: 0, t: 50}
            };
            
            Plotly.newPlot('myDiv', data, layout);
        </script>
    </body>
    </html>
    """ % (
        vectors_3d[:, 0].tolist(),
        vectors_3d[:, 1].tolist(),
        vectors_3d[:, 2].tolist(),
        list(range(len(vectors_3d))),
        theorem_names
    )
    
    # 保存HTML文件
    html_path = os.path.join(output_path, "3d_theorem_embeddings.html")
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"3D嵌入可视化已保存到 {html_path}")

def visualize_theorem_communities(graph: nx.Graph, output_path: str = None):
    """
    可视化定理社区结构
    
    Args:
        graph: 定理图
        output_path: 输出路径
    """
    if output_path is None:
        output_path = Config.VIZ_PATH
    
    # 尝试加载社区检测结果
    communities_path = os.path.join(Config.OUTPUT_PATH, 'theorem_communities.json')
    try:
        with open(communities_path, 'r', encoding='utf-8') as f:
            communities_data = json.load(f)
            
        # 将社区ID转换为整数
        communities = {int(k): v for k, v in communities_data.items()}
    except Exception as e:
        print(f"无法加载社区检测结果，使用内置社区检测算法: {e}")
        # 使用内置社区检测算法
        from community import community_louvain
        communities_dict = community_louvain.best_partition(graph)
        
        # 重新组织社区数据
        communities = {}
        for node, community_id in communities_dict.items():
            if community_id not in communities:
                communities[community_id] = []
            communities[community_id].append(node)
    
    # 创建社区可视化
    net = Network(height="800px", width="100%", notebook=False)
    
    # 为每个社区分配一个颜色
    community_colors = {}
    for community_id in communities.keys():
        # 生成随机颜色
        r = random.randint(0, 255)
        g = random.randint(0, 255)
        b = random.randint(0, 255)
        community_colors[community_id] = f'rgb({r},{g},{b})'
    
    # 添加节点（按社区分组）
    for community_id, nodes in communities.items():
        for node in nodes:
            if node in graph:  # 确保节点在图中
                # 使用节点的度作为节点大小
                size = 5 + graph.degree(node) * 0.5
                net.add_node(
                    node, 
                    label=node, 
                    title=f"Community: {community_id}", 
                    size=size,
                    color=community_colors[community_id],
                    group=community_id  # 使用社区ID作为组
                )
    
    # 添加边
    for source, target in graph.edges():
        if source in net.nodes and target in net.nodes:  # 确保节点已添加到网络中
            net.add_edge(source, target, color='rgba(200,200,200,0.5)')
    
    # 设置物理布局
    net.barnes_hut(gravity=-80000, central_gravity=0.3, spring_length=250, spring_strength=0.001, damping=0.09)
    
    # 保存为HTML文件
    html_path = os.path.join(output_path, "theorem_communities_visualization.html")
    net.save_graph(html_path)
    
    print(f"定理社区可视化已保存到 {html_path}")

def create_similarity_heatmap(output_path: str = None, max_theorems: int = 100):
    """
    创建定理相似性热图
    
    Args:
        output_path: 输出路径
        max_theorems: 最大定理数量，以避免热图过大
    """
    if output_path is None:
        output_path = Config.VIZ_PATH
    
    # 尝试加载相似性矩阵
    matrix_path = os.path.join(Config.OUTPUT_PATH, "similarity_matrix.pkl")
    try:
        with open(matrix_path, 'rb') as f:
            data = pickle.load(f)
            similarity_matrix = data['matrix']
            theorem_names = data['theorem_names']
    except Exception as e:
        print(f"无法加载相似性矩阵: {e}")
        return
    
    # 如果定理太多，只选择前max_theorems个
    if len(theorem_names) > max_theorems:
        similarity_matrix = similarity_matrix[:max_theorems, :max_theorems]
        theorem_names = theorem_names[:max_theorems]
    
    # 创建热图
    plt.figure(figsize=(15, 12))
    plt.imshow(similarity_matrix, cmap='YlGnBu', interpolation='nearest')
    
    # 添加颜色条
    plt.colorbar(label='Cosine Similarity')
    
    # 设置坐标轴标签
    plt.xticks(np.arange(len(theorem_names)), theorem_names, rotation=90, fontsize=8)
    plt.yticks(np.arange(len(theorem_names)), theorem_names, fontsize=8)
    
    # 添加标题
    plt.title('Theorem Similarity Heatmap')
    plt.tight_layout()
    
    # 保存图像
    plt.savefig(os.path.join(output_path, 'theorem_similarity_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"定理相似性热图已保存")
    
    # 创建交互式热图（使用HTML和JavaScript）
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Interactive Theorem Similarity Heatmap</title>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    </head>
    <body>
        <div id="myDiv" style="width: 100%; height: 800px;"></div>
        <script>
            var data = [{
                z: %s,
                x: %s,
                y: %s,
                type: 'heatmap',
                colorscale: 'YlGnBu',
                hovertemplate: 'Similarity between %{y} and %{x}: %{z:.4f}<extra></extra>'
            }];
            
            var layout = {
                title: 'Interactive Theorem Similarity Heatmap',
                xaxis: {title: 'Theorems'},
                yaxis: {title: 'Theorems'}
            };
            
            Plotly.newPlot('myDiv', data, layout);
        </script>
    </body>
    </html>
    """ % (
        similarity_matrix.tolist(),
        theorem_names,
        theorem_names
    )
    
    # 保存HTML文件
    html_path = os.path.join(output_path, "interactive_similarity_heatmap.html")
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"交互式相似性热图已保存到 {html_path}")

def visualize_theorem_importance(output_path: str = None, top_n: int = 50):
    """
    可视化定理重要性
    
    Args:
        output_path: 输出路径
        top_n: 显示前N个重要定理
    """
    if output_path is None:
        output_path = Config.VIZ_PATH
    
    # 尝试加载中心性数据
    centrality_path = os.path.join(Config.OUTPUT_PATH, 'theorem_centrality.csv')
    try:
        centrality_df = pd.read_csv(centrality_path)
    except Exception as e:
        print(f"无法加载中心性数据: {e}")
        return
    
    # 创建交互式可视化（使用HTML和JavaScript）
    top_theorems = centrality_df.nlargest(top_n, 'Degree')
    
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Theorem Importance Visualization</title>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        <style>
            .container {
                display: flex;
                flex-direction: column;
                width: 100%%;
                height: 100vh;
            }
            .plot {
                width: 100%%;
                height: 50%%;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div id="degreeDiv" class="plot"></div>
            <div id="betweennessDiv" class="plot"></div>
        </div>
        <script>
            // Degree Centrality
            var degreeData = [{
                x: %s,
                y: %s,
                type: 'bar',
                marker: {
                    color: 'rgba(58, 71, 80, 0.6)',
                    line: {
                        color: 'rgba(58, 71, 80, 1.0)',
                        width: 1
                    }
                }
            }];
            
            var degreeLayout = {
                title: 'Top Theorems by Degree Centrality',
                xaxis: {title: 'Degree Centrality'},
                yaxis: {title: 'Theorem', automargin: true}
            };
            
            Plotly.newPlot('degreeDiv', degreeData, degreeLayout);
            
            // Betweenness Centrality
            var betweennessData = [{
                x: %s,
                y: %s,
                type: 'bar',
                marker: {
                    color: 'rgba(158, 202, 225, 0.6)',
                    line: {
                        color: 'rgba(158, 202, 225, 1.0)',
                        width: 1
                    }
                }
            }];
            
            var betweennessLayout = {
                title: 'Top Theorems by Betweenness Centrality',
                xaxis: {title: 'Betweenness Centrality'},
                yaxis: {title: 'Theorem', automargin: true}
            };
            
            Plotly.newPlot('betweennessDiv', betweennessData, betweennessLayout);
        </script>
    </body>
    </html>
    """ % (
        top_theorems['Degree'].tolist(),
        top_theorems['Theorem'].tolist(),
        centrality_df.nlargest(top_n, 'Betweenness')['Betweenness'].tolist(),
        centrality_df.nlargest(top_n, 'Betweenness')['Theorem'].tolist()
    )
    
    # 保存HTML文件
    html_path = os.path.join(output_path, "theorem_importance_visualization.html")
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"定理重要性可视化已保存到 {html_path}")

def main():
    """
    主函数
    """
    print("加载定理图...")
    graph = load_graph()
    if graph is None:
        print("无法加载定理图，请先运行theorem_embedding.py生成图")
        return
    
    print("\n加载定理嵌入向量...")
    embeddings = load_embeddings()
    if embeddings is None:
        print("无法加载嵌入向量，请先运行theorem_embedding.py生成嵌入向量")
        return
    
    print("\n创建交互式定理依赖图...")
    create_interactive_graph(graph)
    
    print("\n创建3D嵌入可视化...")
    create_3d_embedding_visualization(embeddings)
    
    print("\n可视化定理社区结构...")
    visualize_theorem_communities(graph)
    
    print("\n创建定理相似性热图...")
    create_similarity_heatmap()
    
    print("\n可视化定理重要性...")
    visualize_theorem_importance()
    
    print("\n所有可视化完成!")
    print(f"可视化结果保存在 {Config.VIZ_PATH} 目录下")
    print("提示: 打开HTML文件以查看交互式可视化")

if __name__ == "__main__":
    main()