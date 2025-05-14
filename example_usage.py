# -*- coding: utf-8 -*-
"""
定理向量化示例用法

这个脚本展示了如何使用项目中的工具进行定理向量化和相似性分析的基本操作。
"""

import os
import json
import networkx as nx
import numpy as np
from gensim.models import Word2Vec, KeyedVectors
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict

# 配置参数
OUTPUT_PATH = "output"
EMBEDDING_PATH = os.path.join(OUTPUT_PATH, "theorem_embeddings.emb")
MODEL_PATH = os.path.join(OUTPUT_PATH, "theorem_embeddings.model")
GRAPH_PATH = os.path.join(OUTPUT_PATH, "theorem_graph.gexf")

def load_resources():
    """
    加载必要的资源（嵌入向量和图）
    
    Returns:
        tuple: (embeddings, graph) 嵌入向量和图对象
    """
    # 检查输出目录是否存在
    if not os.path.exists(OUTPUT_PATH):
        print(f"输出目录 {OUTPUT_PATH} 不存在，请先运行 theorem_embedding.py")
        return None, None
    
    # 加载嵌入向量
    try:
        embeddings = KeyedVectors.load_word2vec_format(EMBEDDING_PATH)
        print(f"成功加载嵌入向量，包含 {len(embeddings)} 个定理")
    except Exception as e:
        print(f"加载嵌入向量时出错: {e}")
        embeddings = None
    
    # 加载图
    try:
        graph = nx.read_gexf(GRAPH_PATH)
        print(f"成功加载图，包含 {graph.number_of_nodes()} 个节点和 {graph.number_of_edges()} 条边")
    except Exception as e:
        print(f"加载图时出错: {e}")
        graph = None
    
    return embeddings, graph

def find_similar_theorems(embeddings, theorem_name: str, top_n: int = 10) -> List[Tuple[str, float]]:
    """
    查找与给定定理最相似的其他定理
    
    Args:
        embeddings: 嵌入向量
        theorem_name: 定理名称
        top_n: 返回的相似定理数量
        
    Returns:
        相似定理列表，每个元素为(定理名称, 相似度)的元组
    """
    try:
        similar_theorems = embeddings.most_similar(theorem_name, topn=top_n)
        return similar_theorems
    except KeyError:
        print(f"定理 '{theorem_name}' 不在训练集中")
        return []

def find_theorem_path(graph, source: str, target: str) -> List[str]:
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

def get_theorem_neighbors(graph, theorem_name: str) -> List[str]:
    """
    获取定理的邻居（直接引用或被引用的定理）
    
    Args:
        graph: 定理图
        theorem_name: 定理名称
        
    Returns:
        邻居定理列表
    """
    try:
        neighbors = list(graph.neighbors(theorem_name))
        return neighbors
    except nx.NetworkXError as e:
        print(f"获取邻居时出错: {e}")
        return []

def main():
    """
    主函数，展示基本用法
    """
    print("加载资源...")
    embeddings, graph = load_resources()
    
    if embeddings is None or graph is None:
        print("无法加载必要资源，退出")
        return
    
    # 示例1：查找与特定定理相似的定理
    # 选择图中度最高的节点作为示例
    degrees = dict(graph.degree())
    example_theorem = max(degrees, key=degrees.get)
    
    print(f"\n示例1：查找与定理 '{example_theorem}' 相似的定理:")
    similar_theorems = find_similar_theorems(embeddings, example_theorem)
    for theorem, similarity in similar_theorems:
        print(f"  {theorem}: {similarity:.4f}")
    
    # 示例2：查找两个定理之间的路径
    # 选择两个重要的定理
    important_theorems = sorted(degrees, key=degrees.get, reverse=True)[:10]
    if len(important_theorems) >= 2:
        source = important_theorems[0]
        target = important_theorems[1]
        print(f"\n示例2：查找从定理 '{source}' 到定理 '{target}' 的路径:")
        path = find_theorem_path(graph, source, target)
        if path:
            print(f"  路径: {' -> '.join(path)}")
    
    # 示例3：获取定理的邻居
    print(f"\n示例3：获取定理 '{example_theorem}' 的邻居:")
    neighbors = get_theorem_neighbors(graph, example_theorem)
    print(f"  邻居数量: {len(neighbors)}")
    print(f"  前5个邻居: {', '.join(neighbors[:5])}")
    
    # 示例4：计算两个定理之间的相似度
    if len(important_theorems) >= 2:
        theorem1 = important_theorems[0]
        theorem2 = important_theorems[1]
        similarity = embeddings.similarity(theorem1, theorem2)
        print(f"\n示例4：定理 '{theorem1}' 和 '{theorem2}' 之间的相似度: {similarity:.4f}")
    
    print("\n示例用法演示完成!")

if __name__ == "__main__":
    main()