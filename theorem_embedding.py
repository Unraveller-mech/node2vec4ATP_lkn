# -*- coding: utf-8 -*-
"""
Theorem Embedding using Node2Vec

这个脚本使用Node2Vec技术对mathlib4中的定理进行向量化表示，
从而发现和表述定理之间的相似性和相关性。
"""

import os
import json
import glob
import networkx as nx
import numpy as np
from node2vec import Node2Vec
from node2vec.edges import HadamardEmbedder
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle
from typing import Dict, List, Tuple, Set, Optional

# 配置参数
class Config:
    # 数据路径
    LIBRARY_PATH = "libarary"
    # 输出路径
    OUTPUT_PATH = "output"
    # 嵌入维度
    DIMENSIONS = 64  # 降低维度以减少内存使用
    # 随机游走长度
    WALK_LENGTH = 30  # 降低随机游走长度
    # 每个节点的随机游走数量
    NUM_WALKS = 64  # 大幅降低随机游走数量
    # 返回参数
    P = 1
    # 进出参数
    Q = 1
    # 并行工作进程数
    WORKERS = 1  # Windows下设为1以避免并行处理问题
    # 嵌入窗口大小
    WINDOW = 10
    # 最小计数
    MIN_COUNT = 1
    # 批处理大小
    BATCH_WORDS = 32  # 减小批处理大小

# 创建输出目录
os.makedirs(Config.OUTPUT_PATH, exist_ok=True)

def load_json_files(directory: str) -> List[Dict]:
    """
    加载目录中的所有JSON文件并返回合并后的数据
    
    Args:
        directory: JSON文件所在的目录路径
        
    Returns:
        包含所有JSON文件数据的列表
    """
    all_data = []
    json_files = glob.glob(os.path.join(directory, "*.json"))
    
    print(f"找到{len(json_files)}个JSON文件")
    
    for json_file in tqdm(json_files, desc="加载JSON文件"):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                all_data.extend(data)
        except Exception as e:
            print(f"加载文件 {json_file} 时出错: {e}")
    
    print(f"总共加载了 {len(all_data)} 个定理/定义")
    return all_data

def build_graph(data: List[Dict]) -> nx.Graph:
    """
    根据定理数据构建图
    
    Args:
        data: 包含定理数据的列表
        
    Returns:
        构建好的NetworkX图
    """
    G = nx.Graph()
    
    # 添加节点
    for item in tqdm(data, desc="添加节点"):
        name = item.get("name")
        if name:
            G.add_node(name)
    
    # 添加边
    for item in tqdm(data, desc="添加边"):
        name = item.get("name")
        references = item.get("references", [])
        
        if name and references:
            for ref in references:
                if ref in G:  # 确保引用的节点存在于图中
                    G.add_edge(name, ref)
    
    print(f"图构建完成: {G.number_of_nodes()} 个节点, {G.number_of_edges()} 条边")
    return G

def train_node2vec(graph: nx.Graph, output_path: str) -> Tuple[Node2Vec, object]:
    """
    使用Node2Vec训练图嵌入
    
    Args:
        graph: NetworkX图
        output_path: 输出路径
        
    Returns:
        训练好的Node2Vec模型和嵌入模型
    """
    print(f"开始Node2Vec训练，图大小: {graph.number_of_nodes()} 节点, {graph.number_of_edges()} 边")
    print(f"使用参数: 维度={Config.DIMENSIONS}, 游走长度={Config.WALK_LENGTH}, 游走数量={Config.NUM_WALKS}")
    
    # 检查图的大小，如果太大则提示用户
    if graph.number_of_nodes() > 10000 or graph.number_of_edges() > 50000:
        print("警告: 图非常大，可能需要大量内存。如果遇到内存错误，请考虑进一步降低参数或对图进行采样。")
    
    try:
        # 预计算概率并生成随机游走
        node2vec = Node2Vec(
            graph, 
            dimensions=Config.DIMENSIONS, 
            walk_length=Config.WALK_LENGTH, 
            num_walks=Config.NUM_WALKS, 
            p=Config.P, 
            q=Config.Q, 
            workers=Config.WORKERS
        )
        
        # 训练模型
        model = node2vec.fit(
            window=Config.WINDOW, 
            min_count=Config.MIN_COUNT, 
            batch_words=Config.BATCH_WORDS
        )
        
        # 保存模型
        model_path = os.path.join(output_path, "theorem_embeddings.model")
        embedding_path = os.path.join(output_path, "theorem_embeddings.emb")
        
        model.save(model_path)
        model.wv.save_word2vec_format(embedding_path)
        
        print(f"模型已保存到 {model_path}")
        print(f"嵌入向量已保存到 {embedding_path}")
        
        return node2vec, model
    
    except MemoryError:
        print("\n遇到内存错误! 尝试使用更低的参数值...")
        # 在内存错误的情况下使用更低的参数值重试
        reduced_config = {
            "dimensions": max(32, Config.DIMENSIONS // 2),
            "walk_length": max(10, Config.WALK_LENGTH // 2),
            "num_walks": max(16, Config.NUM_WALKS // 4),
            "workers": 1
        }
        
        print(f"使用降低的参数: 维度={reduced_config['dimensions']}, "
              f"游走长度={reduced_config['walk_length']}, "
              f"游走数量={reduced_config['num_walks']}")
        
        # 使用降低的参数重试
        node2vec = Node2Vec(
            graph, 
            dimensions=reduced_config["dimensions"], 
            walk_length=reduced_config["walk_length"], 
            num_walks=reduced_config["num_walks"], 
            p=Config.P, 
            q=Config.Q, 
            workers=reduced_config["workers"]
        )
        
        model = node2vec.fit(
            window=Config.WINDOW, 
            min_count=Config.MIN_COUNT, 
            batch_words=Config.BATCH_WORDS // 2
        )
        
        # 保存模型
        model_path = os.path.join(output_path, "theorem_embeddings.model")
        embedding_path = os.path.join(output_path, "theorem_embeddings.emb")
        
        model.save(model_path)
        model.wv.save_word2vec_format(embedding_path)
        
        print(f"模型已保存到 {model_path}")
        print(f"嵌入向量已保存到 {embedding_path}")
        
        return node2vec, model

def find_similar_theorems(model, theorem_name: str, top_n: int = 10) -> List[Tuple[str, float]]:
    """
    查找与给定定理最相似的其他定理
    
    Args:
        model: 训练好的模型
        theorem_name: 定理名称
        top_n: 返回的相似定理数量
        
    Returns:
        相似定理列表，每个元素为(定理名称, 相似度)的元组
    """
    try:
        similar_theorems = model.wv.most_similar(theorem_name, topn=top_n)
        return similar_theorems
    except KeyError:
        print(f"定理 '{theorem_name}' 不在训练集中")
        return []

def analyze_theorem_clusters(model, output_path: str, n_clusters: int = 10):
    """
    分析定理聚类
    
    Args:
        model: 训练好的模型
        output_path: 输出路径
        n_clusters: 聚类数量
    """
    from sklearn.cluster import KMeans
    from sklearn.manifold import TSNE
    
    # 获取所有向量
    vectors = model.wv.vectors
    theorem_names = model.wv.index_to_key
    
    # K-means聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(vectors)
    
    # 使用t-SNE降维以便可视化
    tsne = TSNE(n_components=2, random_state=42)
    vectors_2d = tsne.fit_transform(vectors)
    
    # 可视化聚类结果
    plt.figure(figsize=(12, 10))
    
    # 为每个聚类使用不同的颜色
    for i in range(n_clusters):
        # 获取属于当前聚类的点
        cluster_points = vectors_2d[clusters == i]
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1], label=f'Cluster {i}')
    
    plt.title('Theorem Clusters Visualization')
    plt.legend()
    plt.savefig(os.path.join(output_path, 'theorem_clusters.png'))
    plt.close()
    
    # 保存聚类结果
    cluster_results = {}
    for i, theorem in enumerate(theorem_names):
        cluster_id = clusters[i]
        if cluster_id not in cluster_results:
            cluster_results[cluster_id] = []
        cluster_results[cluster_id].append(theorem)
    
    # 将聚类结果保存到文件
    with open(os.path.join(output_path, 'theorem_clusters.json'), 'w', encoding='utf-8') as f:
        json.dump(cluster_results, f, indent=2, ensure_ascii=False)
    
    print(f"聚类分析完成，结果已保存到 {output_path}")

def main():
    """
    主函数
    """
    print("开始加载定理数据...")
    data = load_json_files(Config.LIBRARY_PATH)
    
    print("\n构建定理图...")
    graph = build_graph(data)
    
    # 保存图结构
    nx.write_gexf(graph, os.path.join(Config.OUTPUT_PATH, "theorem_graph.gexf"))
    print(f"图结构已保存到 {os.path.join(Config.OUTPUT_PATH, 'theorem_graph.gexf')}")
    
    print("\n训练Node2Vec模型...")
    node2vec, model = train_node2vec(graph, Config.OUTPUT_PATH)
    
    # 示例：查找与特定定理相似的定理
    # 选择图中度最高的节点作为示例
    degrees = dict(graph.degree())
    example_theorem = max(degrees, key=degrees.get)
    
    print(f"\n示例：查找与定理 '{example_theorem}' 相似的定理:")
    similar_theorems = find_similar_theorems(model, example_theorem)
    for theorem, similarity in similar_theorems:
        print(f"  {theorem}: {similarity:.4f}")
    
    # 分析定理聚类
    print("\n进行定理聚类分析...")
    analyze_theorem_clusters(model, Config.OUTPUT_PATH)
    
    print("\n所有处理完成!")

if __name__ == "__main__":
    main()