from __future__ import annotations
import json
import re
import hashlib
from typing import List, Dict, Any, Tuple
from dataclasses import asdict
from datetime import datetime
import numpy as np
import os
from pathlib import Path

dataset_description = {
    'Emotion': 'a dataset of English Twitter messages for emotion classification with six labels: anger, fear, joy, love, sadness, and surprise.',
    'MedicalAbstracts': 'a dataset of medical abstracts for classification tasks, containing abstracts from various medical journals.',
}

# def save_object(obj, name, save_dir="checkpoints"):
#     """
#     通用保存函数，支持保存任意 JSON 结构的对象到指定目录。
#     文件名将自动为：{name}.json
#     """
#     # 统一处理为 Path 对象
#     save_dir = Path(save_dir)
#     os.makedirs(save_dir, exist_ok=True)
#     path = save_dir / f"{name}.json"
    
#     with open(path, "w", encoding="utf-8") as f:
#         json.dump(obj, f, ensure_ascii=False, indent=2)

#     print(f"✅ [{name}] saved to {path}")


def save_object(obj, name, save_dir="checkpoints"):
    """
    通用保存函数，支持保存任意 JSON 结构的对象到指定目录。
    文件名将自动为：{name}.json
    """
    # 统一处理为 Path 对象
    save_dir = Path(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    path = save_dir / f"{name}.json"
    
    # 自定义 JSON 编码器，处理 NumPy 类型
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return super(NumpyEncoder, self).default(obj)
    
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)

    print(f"✅ [{name}] saved to {path}")
    
def load_object(name, save_dir="checkpoints"):
    """
    通用加载函数。若文件存在，则返回其内容；否则返回 None。
    """
    path = save_dir / f"{name}.json"
    if not os.path.exists(path):
        print(f"⚠️ [{name}] not found at {path}, will recompute.")
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"✅ [{name}] loaded from {path}")
    return data
