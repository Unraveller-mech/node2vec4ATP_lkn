# -*- coding: utf-8 -*-
"""
定理向量分析工具

这个脚本提供了一系列分析工具，用于研究定理向量表示之间的关系，
包括相似性分析、社区检测和可视化等功能。
"""

import os
import json
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, DBSCAN
from gensim.models import Word2Vec, KeyedVectors
import pickle
from typing import Dict, List, Tuple, Set, Optional
import pandas as pd
from tqdm import tqdm
import seaborn as sns
from community import community_louvain

# 配置参数
class Config:
    # 输出路径
    OUTPUT_PATH = "output"
    # 嵌入文件路径
    EMBEDDING_PATH = os.path.join(OUTPUT_PATH, "theorem_embeddings.emb")
    # 模型文件路径
    MODEL_PATH = os.path.join(OUTPUT_PATH, "theorem_embeddings.model")
    # 图文件路径
    GRAPH_PATH = os.path.join(OUTPUT_PATH, "theorem_graph.gexf")

# 创建输出目录
os.makedirs(Config.OUTPUT_PATH, exist_ok=True)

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

def compute_similarity_matrix(embeddings: KeyedVectors, output_path: str = None) -> np.ndarray:
    """
    计算定理之间的相似性矩阵
    
    Args:
        embeddings: 定理嵌入向量
        output_path: 输出路径
        
    Returns:
        相似性矩阵
    """
    if output_path is None:
        output_path = Config.OUTPUT_PATH
        
    # 获取所有向量
    vectors = embeddings.vectors
    theorem_names = embeddings.index_to_key
    
    # 计算余弦相似度矩阵
    similarity_matrix = cosine_similarity(vectors)
    
    # 保存相似性矩阵
    matrix_path = os.path.join(output_path, "similarity_matrix.pkl")
    with open(matrix_path, 'wb') as f:
        pickle.dump({
            'matrix': similarity_matrix,
            'theorem_names': theorem_names
        }, f)
    
    print(f"相似性矩阵已保存到 {matrix_path}")
    
    # 可视化相似性矩阵热图（仅显示前100个定理，避免图像过大）
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        similarity_matrix[:100, :100], 
        xticklabels=theorem_names[:100], 
        yticklabels=theorem_names[:100],
        cmap="YlGnBu"
    )
    plt.title('Theorem Similarity Matrix (Top 100)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, 'similarity_heatmap.png'), dpi=300)
    plt.close()
    
    return similarity_matrix

def detect_theorem_communities(graph: nx.Graph, output_path: str = None) -> Dict:
    """
    使用社区检测算法分析定理社区结构
    
    Args:
        graph: 定理图
        output_path: 输出路径
        
    Returns:
        社区划分结果
    """
    if output_path is None:
        output_path = Config.OUTPUT_PATH
    
    # 使用Louvain算法进行社区检测
    partition = community_louvain.best_partition(graph)
    
    # 统计社区信息
    communities = {}
    for node, community_id in partition.items():
        if community_id not in communities:
            communities[community_id] = []
        communities[community_id].append(node)
    
    # 保存社区检测结果
    with open(os.path.join(output_path, 'theorem_communities.json'), 'w', encoding='utf-8') as f:
        json.dump(communities, f, indent=2, ensure_ascii=False)
    
    # 可视化社区结构
    plt.figure(figsize=(15, 15))
    pos = nx.spring_layout(graph, seed=42)  # 使用弹簧布局
    
    # 为每个社区使用不同的颜色
    cmap = plt.cm.get_cmap('tab20', max(partition.values()) + 1)
    
    # 绘制节点
    for community_id in set(partition.values()):
        # 获取属于当前社区的节点列表
        community_nodes = [node for node in graph.nodes() if partition[node] == community_id]
        nx.draw_networkx_nodes(
            graph, 
            pos, 
            nodelist=community_nodes,
            node_color=[cmap(community_id)],
            node_size=50,
            alpha=0.8
        )
    
    # 绘制边
    nx.draw_networkx_edges(graph, pos, alpha=0.2)
    
    plt.title('Theorem Communities')
    plt.axis('off')
    plt.savefig(os.path.join(output_path, 'theorem_communities.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"检测到 {len(communities)} 个定理社区，结果已保存")
    
    return communities

def analyze_theorem_clusters(embeddings: KeyedVectors, output_path: str = None, n_clusters: int = 10):
    """
    使用K-means对定理进行聚类分析
    
    Args:
        embeddings: 定理嵌入向量
        output_path: 输出路径
        n_clusters: 聚类数量
    """
    if output_path is None:
        output_path = Config.OUTPUT_PATH
    
    # 获取所有向量
    vectors = embeddings.vectors
    theorem_names = embeddings.index_to_key
    
    # K-means聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(vectors)
    
    # 使用t-SNE降维以便可视化
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    vectors_2d = tsne.fit_transform(vectors)
    
    # 可视化聚类结果
    plt.figure(figsize=(12, 10))
    
    # 为每个聚类使用不同的颜色
    for i in range(n_clusters):
        # 获取属于当前聚类的点
        cluster_points = vectors_2d[clusters == i]
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1], label=f'Cluster {i}', alpha=0.7)
    
    plt.title('Theorem Clusters Visualization')
    plt.legend()
    plt.savefig(os.path.join(output_path, 'theorem_clusters.png'), dpi=300)
    plt.close()
    
    # 保存聚类结果
    cluster_results = {}
    for i, theorem in enumerate(theorem_names):
        cluster_id = int(clusters[i])  # 确保cluster_id是整数
        if cluster_id not in cluster_results:
            cluster_results[cluster_id] = []
        cluster_results[cluster_id].append(theorem)
    
    # 将聚类结果保存到文件
    with open(os.path.join(output_path, 'theorem_clusters.json'), 'w', encoding='utf-8') as f:
        json.dump(cluster_results, f, indent=2, ensure_ascii=False)
    
    print(f"聚类分析完成，结果已保存")
    
    return cluster_results

def find_theorem_path(graph: nx.Graph, source: str, target: str) -> List[str]:
    """
    查找从一个定理到另一个定理的最短路径
    
    Args:
        graph: 定理图
        source: 源定理
        target: 目标定理
        
    Returns:
        定理路径列表
    """
    try:
        path = nx.shortest_path(graph, source=source, target=target)
        return path
    except nx.NetworkXNoPath:
        print(f"从定理 '{source}' 到定理 '{target}' 不存在路径")
        return []
    except nx.NetworkXError as e:
        print(f"查找路径时出错: {e}")
        return []

def analyze_theorem_importance(graph: nx.Graph, output_path: str = None, top_n: int = 20):
    """
    分析定理的重要性（基于中心性度量）
    
    Args:
        graph: 定理图
        output_path: 输出路径
        top_n: 显示前N个重要定理
    """
    if output_path is None:
        output_path = Config.OUTPUT_PATH
    
    # 计算度中心性
    degree_centrality = nx.degree_centrality(graph)
    
    # 计算接近中心性
    # 注意：对于非连通图，接近中心性计算可能会出错，所以我们使用最大连通分量
    largest_cc = max(nx.connected_components(graph), key=len)
    largest_subgraph = graph.subgraph(largest_cc)
    closeness_centrality = nx.closeness_centrality(largest_subgraph)
    
    # 计算介数中心性（可能比较耗时）
    print("计算介数中心性（这可能需要一些时间）...")
    betweenness_centrality = nx.betweenness_centrality(graph, k=500)  # 使用采样以加速计算
    
    # 计算特征向量中心性
    eigenvector_centrality = nx.eigenvector_centrality_numpy(graph)
    
    # 创建数据框以便于分析
    centrality_df = pd.DataFrame({
        'Theorem': list(degree_centrality.keys()),
        'Degree': list(degree_centrality.values()),
        'Betweenness': [betweenness_centrality.get(node, 0) for node in degree_centrality.keys()],
        'Eigenvector': [eigenvector_centrality.get(node, 0) for node in degree_centrality.keys()]
    })
    
    # 添加接近中心性（仅对最大连通分量中的节点）
    centrality_df['Closeness'] = centrality_df['Theorem'].apply(
        lambda x: closeness_centrality.get(x, 0) if x in largest_cc else 0
    )
    
    # 保存中心性数据
    centrality_df.to_csv(os.path.join(output_path, 'theorem_centrality.csv'), index=False)
    
    # 可视化前N个重要定理（基于度中心性）
    top_degree = centrality_df.nlargest(top_n, 'Degree')
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Degree', y='Theorem', data=top_degree)
    plt.title(f'Top {top_n} Theorems by Degree Centrality')
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, 'top_theorems_degree.png'), dpi=300)
    plt.close()
    
    # 可视化前N个重要定理（基于介数中心性）
    top_betweenness = centrality_df.nlargest(top_n, 'Betweenness')
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Betweenness', y='Theorem', data=top_betweenness)
    plt.title(f'Top {top_n} Theorems by Betweenness Centrality')
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, 'top_theorems_betweenness.png'), dpi=300)
    plt.close()
    
    print(f"定理重要性分析完成，结果已保存")
    
    return centrality_df

def create_theorem_similarity_network(embeddings: KeyedVectors, threshold: float = 0.7, 
                                     output_path: str = None, max_edges: int = 5000):
    """
    创建基于相似性的定理网络
    
    Args:
        embeddings: 定理嵌入向量
        threshold: 相似性阈值，只有相似度高于此值的定理对才会被连接
        output_path: 输出路径
        max_edges: 最大边数，以避免图过于密集
    """
    if output_path is None:
        output_path = Config.OUTPUT_PATH
    
    # 获取所有定理名称
    theorem_names = embeddings.index_to_key
    
    # 创建相似性图
    similarity_graph = nx.Graph()
    
    # 添加节点
    for theorem in theorem_names:
        similarity_graph.add_node(theorem)
    
    # 添加边（只连接相似度高于阈值的定理对）
    edge_count = 0
    print("构建相似性网络...")
    
    # 为了效率，我们只处理一部分定理对
    # 如果定理数量太多，可以进一步减少采样
    sample_size = min(1000, len(theorem_names))
    sampled_theorems = np.random.choice(theorem_names, sample_size, replace=False)
    
    for i, theorem1 in enumerate(tqdm(sampled_theorems)):
        # 找出与当前定理最相似的定理
        similar_theorems = embeddings.most_similar(theorem1, topn=20)
        
        for theorem2, similarity in similar_theorems:
            if similarity >= threshold and theorem1 != theorem2:
                similarity_graph.add_edge(theorem1, theorem2, weight=similarity)
                edge_count += 1
                
                if edge_count >= max_edges:
                    break
        
        if edge_count >= max_edges:
            break
    
    # 保存相似性图
    nx.write_gexf(similarity_graph, os.path.join(output_path, "theorem_similarity_graph.gexf"))
    
    # 可视化相似性图
    plt.figure(figsize=(15, 15))
    pos = nx.spring_layout(similarity_graph, seed=42)
    
    # 根据边权重（相似度）设置边的颜色
    edge_colors = [similarity_graph[u][v]['weight'] for u, v in similarity_graph.edges()]
    
    # 绘制节点和边
    nx.draw_networkx_nodes(similarity_graph, pos, node_size=50, alpha=0.7)
    edges = nx.draw_networkx_edges(
        similarity_graph, 
        pos, 
        edge_color=edge_colors,
        width=2,
        alpha=0.6,
        edge_cmap=plt.cm.YlOrRd
    )
    
    # 添加颜色条以显示相似度
    plt.colorbar(edges, label='Similarity')
    
    plt.title('Theorem Similarity Network')
    plt.axis('off')
    plt.savefig(os.path.join(output_path, 'theorem_similarity_network.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"相似性网络已创建，包含 {similarity_graph.number_of_nodes()} 个节点和 {similarity_graph.number_of_edges()} 条边")
    
    return similarity_graph

def main():
    """
    主函数
    """
    print("加载定理嵌入向量...")
    embeddings = load_embeddings()
    if embeddings is None:
        print("无法加载嵌入向量，请先运行theorem_embedding.py生成嵌入向量")
        return
    
    print("\n加载定理图...")
    graph = load_graph()
    if graph is None:
        print("无法加载定理图，请先运行theorem_embedding.py生成图")
        return
    
    print("\n计算定理相似性矩阵...")
    similarity_matrix = compute_similarity_matrix(embeddings)
    
    print("\n进行定理聚类分析...")
    cluster_results = analyze_theorem_clusters(embeddings, n_clusters=15)
    
    print("\n检测定理社区...")
    communities = detect_theorem_communities(graph)
    
    print("\n分析定理重要性...")
    centrality_df = analyze_theorem_importance(graph)
    
    print("\n创建定理相似性网络...")
    similarity_graph = create_theorem_similarity_network(embeddings, threshold=0.7)
    
    # 示例：查找两个重要定理之间的路径
    important_theorems = centrality_df.nlargest(10, 'Degree')['Theorem'].tolist()
    if len(important_theorems) >= 2:
        source = important_theorems[0]
        target = important_theorems[1]
        print(f"\n查找从定理 '{source}' 到定理 '{target}' 的路径:")
        path = find_theorem_path(graph, source, target)
        if path:
            print(f"路径: {' -> '.join(path)}")
    
    print("\n所有分析完成!")

if __name__ == "__main__":
    main()