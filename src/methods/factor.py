from email.mime import text
from pyexpat import model
import pandas as pd
from ..utils import get_llm_base_url
from openai import OpenAI
import requests
import hashlib
from time import sleep
import time
import random
from pathlib import Path
import copy
from .factor_utils import *
from .prompt_utils import *
import os
import json
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import torch
import textwrap
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    print("Warning: matplotlib and/or seaborn not available. Plotting features will be disabled.")
import re

import warnings
warnings.filterwarnings("ignore", message=".*encoder_attention_mask.*is deprecated.*", category=FutureWarning)

# from checkpoint import *

from google import genai
import hdbscan
from collections import defaultdict

model_real_name = {
    "deepseek": "deepseek-chat",
    "qwen": "qwen-plus",
    "gemini": "gemini-2.5-flash",
    "gpt": "gpt-4o"
}

class FactorMethod:
    def __init__(self, args):
        """
        Initialize the DirectMethod with OpenAI API credentials and model parameters.

        Args:
            api_key (str): OpenAI API key.
            model (str): OpenAI model to use (default: "text-davinci-003").
            max_tokens (int): Maximum tokens for the response (default: 50).
        """
        print("Initializing factor model")
        self.api_key = args.api_key
        self.model = model_real_name[args.llm_model]
        self.max_tokens = args.max_tokens

        self.dataset_name = args.dataset_name

        self.base_url = get_llm_base_url(args)

        if "qwen" in self.model or "deepseek" in self.model or "gpt" in self.model:
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        elif "gemini" in self.model:
            self.client = genai.Client(api_key=self.api_key)
        print("Factor model initialized.")

        self.temperature = args.temperature if hasattr(args, 'temperature') else 0.7

        self.embedding_model = self.get_embedding_model(args.embedding_model)
        print("EMBEDDING MODEL LOADED")

        self.api_call_count = 0
        self.runtime_stats = {}

        self.output_dir = Path(args.project_root) / "results" / args.dataset_name / args.method
        self.checkpoint_dir = Path(args.project_root) / "checkpoints" / args.dataset_name / args.method

        os.makedirs(self.output_dir, exist_ok=True)
        
        self.labels = args.labels

        # Recording Hyperparameter for checking
        self.num_shot = args.samples_per_label
        self.llm_type = args.llm_model
        
        self.postfix = "_" + "_".join([self.llm_type, "batch"+str(self.num_shot)])

        print("Initializing factor model")
        

    
    def train(self, data, args, test_data=None):
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        print("📊 === Data Splitting ===")

        self.train_df = data

        print("🔧 === Building Basic Factors ===")
        if args.factor_method == 'direct':
            # self.structured_factors = self.build_factors_directly(self.train_df, args)
            self.structured_factors = self.record_stage(
                "initial_generation",
                self.build_factors_directly,
                self.train_df, args
            )
        elif args.factor_method == 'direct_iter':
            # self.structured_factors = self.build_factors_directly(self.train_df, args, is_iter=True)
            self.structured_factors = self.record_stage(
                "initial_generation",
                self.build_factors_directly,
                self.train_df, args, True
            )
            
        
        
        print("\n🎯 === Initial Evaluation ===")
        self.evaluate(test_data, args, is_train=True)  
        initial_acc = self.eval_results['accuracy']
        print(f"✅ Initial Accuracy: {initial_acc:.4f}")

        initial_eval_results = copy.deepcopy(self.eval_results)
        save_object(initial_eval_results, "eval_results_initial_iter" + self.postfix, self.checkpoint_dir)
        print(f"✅ Initial Evaluation results saved to: eval_results_initial_iter")

        # === 保存当前的 runtime / api 统计（Initial snapshot） ===
        try:
            # 做一次深拷贝，防止后续阶段修改 self.runtime_stats
            initial_runtime_stats = copy.deepcopy(getattr(self, "runtime_stats", {}))
            # 如果 record_stage 没有为 cn/cs 填充条目，保证存在默认条目
            for k in ("initial_generation", "cn_generation", "cn_refine", "cs_generation", "cs_refine"):
                if k not in initial_runtime_stats:
                    initial_runtime_stats.setdefault(k, {"duration_sec": 0.0, "api_calls": 0})

            # 保存二进制 checkpoint（项目已有接口）
            save_object(initial_runtime_stats, "runtime_api_stats_initial_iter" + self.postfix, self.checkpoint_dir)
            # 另外写入可读 JSON 方便查看
            json_path = os.path.join(self.checkpoint_dir, f"runtime_api_stats_initial_iter{self.postfix}.json")
            with open(json_path, "w", encoding="utf-8") as jf:
                json.dump(initial_runtime_stats, jf, ensure_ascii=False, indent=2)
            print(f"💾 Initial runtime & api stats saved to: {json_path}")
        except Exception as e:
            print(f"⚠️ Failed to save initial runtime stats: {e}")

        
        cn_refined = load_object("structured_factors_cn_refined"+self.postfix, self.checkpoint_dir)
        if cn_refined and not getattr(args, 'force_refine', False):
            print("✅ Loading existing Cn refined factors...")
            self.structured_factors = cn_refined
            # mark as zero-cost load
            self.runtime_stats["cn_refine"] = {"duration_sec": 0.0, "api_calls": 0, "loaded_from_checkpoint": True}
        else:
            # self.structured_factors = self.iterative_factor_extraction_and_refinement(
            #     args=args,
            #     train_df=self.train_df,
            #     structured_factors=self.structured_factors,
            #     model=self.embedding_model,
            #     val_df=self.train_df,
            #     topk=2,
            #     max_extraction_rounds=args.max_extraction_rounds,  
            #     max_refine_rounds=args.max_refine_rounds,      
            #     save_dir_prefix="cn_factors_refined"
            # )
            self.structured_factors = self.record_stage(
                "cn_refine",
                self.iterative_factor_extraction_and_refinement,
                args,
                self.train_df,
                self.structured_factors,
                self.embedding_model,
                self.train_df,
                2,
                args.max_extraction_rounds,
                args.max_refine_rounds,
                "cn_factors_refined"
            )

        # print("\n🎯 === Evaluation After Cn Refinement ===")
        # self.evaluate(test_data, args, is_train=True)
        # cn_refine_eval_results = copy.deepcopy(self.eval_results)
        # save_object(cn_refine_eval_results, "cn_refine_eval_results", self.checkpoint_dir)
        # print(f"✅ Initial Evaluation results saved to: cn_refine_eval_results")



        
        # print("\n🔄 === Cn Factor Refinement ===")
        # cn_refined = load_object("structured_factors_cn_refined", self.checkpoint_dir)
        # if cn_refined and not getattr(args, 'force_refine', False):
        #     print("✅ Loading existing Cn refined factors...")
        #     self.structured_factors = cn_refined
        # else:
        #     print("🔄 Starting Cn refinement...")
        #     self.structured_factors = self.refine_until_converged(
        #     args=args,
        #     train_df=self.train_df,      
        #     val_df=self.train_df,          
        #     structured_factors=self.structured_factors,
        #     model=self.embedding_model,
        #     topk=1,
        #     select_method="embedding"
        # )
        # save_object(self.structured_factors, "structured_factors_cn_refined", self.checkpoint_dir)
        # print("✅ Cn refinement completed!")
        
        
        # cn_acc = self.eval_results['accuracy']
        # cn_improvement = cn_acc - initial_acc
        # print(f"✅ After Cn Refine: {cn_acc:.4f} (improvement: {cn_improvement:+.4f})")
        


        print("\n🔄 === Cs Factor Refinement ===")

        cs_refined = load_object("structured_factors_cs_refined" + self.postfix, self.checkpoint_dir)
        if cs_refined and not getattr(args, 'force_refine', False):
            print("✅ Loading existing Cs refined factors...")
            self.structured_factors = cs_refined
            
        else:
            print("🔄 Starting Cs iterative refinement...")
                
            # self.structured_factors = self.iterative_cs_factor_extraction_and_refinement(
            #     args=args,
            #     train_df=self.train_df,
            #     structured_factors=self.structured_factors,
            #     model=self.embedding_model,
            #     max_extraction_rounds=args.max_extraction_rounds ,  
            #     max_refine_rounds=args.max_refine_rounds,      
            #     save_dir_prefix="cs_factors_refined",
            # )
            self.structured_factors = self.record_stage(
                "cs_refine",
                self.iterative_cs_factor_extraction_and_refinement,
                args=args,
                train_df=self.train_df,
                structured_factors=self.structured_factors,
                model=self.embedding_model,
                max_extraction_rounds=args.max_extraction_rounds,
                max_refine_rounds=args.max_refine_rounds,
                save_dir_prefix="cs_factors_refined"
            )
            
            save_object(self.structured_factors, "structured_factors_cs_refined" + self.postfix, self.checkpoint_dir)
            print("✅ Cs iterative refinement completed!")
            


        

        # =========================== cs refine ===========================

        # cs_refined = load_object("structured_factors_refined", self.checkpoint_dir)
        # if cs_refined and not getattr(args, 'force_refine', False):
        #     print("✅ Loading existing Cs refined factors...")
        #     self.structured_factors = cs_refined
        # else:
        #     print("🔄 Starting Cs refinement...")
        #     self.structured_factors = self.refine_until_converged_for_cs(
        #         args=args,
        #         train_df=self.train_df,      
        #         val_df=self.train_df,         
        #         structured_factors=self.structured_factors,
        #         model=self.embedding_model,
        #         topk=3,
        #         num_ref_samples=3,
        #         max_rounds=3
        #     )
        #     save_object(self.structured_factors, "structured_factors_refined", self.checkpoint_dir)
        #     print("✅ Cs refinement completed!")
        
        # print("\n🎯 === Final Evaluation ===")
        # self.evaluate(test_data, args, is_train=True)
        # final_acc = self.eval_results['accuracy']
        # print(f"✅ Final Accuracy: {final_acc:.4f}")

        # 🎯 记录 Final Evaluation 的耗时与 API 调用
        self.record_stage("final_evaluation", self.evaluate, test_data, args, True)
        final_acc = self.eval_results.get('accuracy', 0.0)
        print(f"✅ Final Accuracy: {final_acc:.4f}")



        # final_improvement = final_acc - cn_acc
        # total_improvement = final_acc - initial_acc
        
        # print(f"✅ Final Accuracy: {final_acc:.4f} (Cs improvement: {final_improvement:+.4f})")
        # print(f"\n🏆 === Summary ===")
        # print(f"Initial:     {initial_acc:.4f}")
        # print(f"After Cn:    {cn_acc:.4f} ({cn_improvement:+.4f})")
        # print(f"Final:       {final_acc:.4f} ({final_improvement:+.4f})")
        # print(f"Total gain:  {total_improvement:+.4f}")
        
        save_object(self.eval_results, "final_train_results" + self.postfix, self.checkpoint_dir)

        # 保存最终的 runtime / api 统计（覆盖或新增）
        try:
            save_object(self.runtime_stats, "runtime_api_stats" + self.postfix, self.checkpoint_dir)
            json_path = os.path.join(self.checkpoint_dir, f"runtime_api_stats{self.postfix}.json")
            with open(json_path, "w", encoding="utf-8") as jf:
                json.dump(self.runtime_stats, jf, ensure_ascii=False, indent=2)
            print(f"💾 Saved runtime & api stats to: {json_path}")
        except Exception as e:
            print(f"⚠️ Failed to save runtime stats: {e}")

        
        return self.eval_results
    
    def train_embedding_model(self, args, test_data=None):
        from sentence_transformers import SentenceTransformer, InputExample, losses
        from torch.utils.data import DataLoader
        import torch
        import numpy as np
        from sklearn.metrics.pairwise import cosine_similarity
        from sklearn.manifold import TSNE
        from collections import defaultdict
        import random
        
        print("\n🤖 === Training Embedding Model ===")
        
        # if not hasattr(self, 'train_df') or self.train_df is None:
        #     print("❌ No training data found!")
        #     return None, None
        
        # if hasattr(self, 'structured_factors') and self.structured_factors:
        #     structured_factors = self.structured_factors
        # else:
        #     structured_factors_path = os.path.join(self.checkpoint_dir, "structured_factors.json")
        #     if os.path.exists(structured_factors_path):
        #         structured_factors = load_object("structured_factors", self.checkpoint_dir)
        #         self.structured_factors = structured_factors
        #     else:
        #         print("❌ No structured factors found!")
        #         return None, None
        structured_factors = load_object("structured_factors_initial_iter" + self.postfix, self.checkpoint_dir)
        
        print("📋 Preparing training data...")
        
        loss_function_name = getattr(args, 'embedding_loss', 'cosine')
        print(f"Using loss function: {loss_function_name}")
        if loss_function_name == 'mixture':
            mnrl_train_examples = []
            cosine_train_examples = []
        else:
            train_examples = []
        
        label_to_factors = defaultdict(list)
        all_factors = []
        
        print("✅ Creating positive and negative pairs...")
        positive_pairs = []
        negative_pairs = []

        samples_by_label = defaultdict(list)
        for idx, row in self.train_df.iterrows():
            label = row['label_text']
            text = row['text']
            samples_by_label[label].append(text)

        all_labels = list(samples_by_label.keys())

        for label, factors_dict in structured_factors.items():
            if 'Cn' in factors_dict:
                for factor in factors_dict['Cn']:
                    factor_text = factor['description']
                    all_factors.append(factor_text)
                    if label in samples_by_label:
                        for sample in samples_by_label[label]:
                            positive_pairs.append((sample, factor_text, 1.0))
                    
                    other_labels = [l for l in all_labels if l != label]
                    for other_label in other_labels:
                        if other_label in samples_by_label:
                            # 随机选择一些负样本
                            num_negative_samples = min(len(samples_by_label[other_label]), 1)
                            selected_samples = random.sample(samples_by_label[other_label], num_negative_samples)
                            for sample in selected_samples:
                                negative_pairs.append((sample, factor_text, 0.0))

        print(f"📊 Data statistics:")
        print(f"   - Labels: {len(samples_by_label)}")
        print(f"   - Total factors: {len(all_factors)}")
        print(f"   - Training samples: {len(self.train_df)}")
        print(f"   - Positive pairs created: {len(positive_pairs)}")
        print(f"   - Negative pairs created: {len(negative_pairs)}")
        # 平衡正负样本数量
        print("⚖️ Balancing positive and negative pairs...")
        min_pairs = min(len(positive_pairs), len(negative_pairs))
        if min_pairs == 0:
            print("❌ No valid training pairs found!")
            return None, None


        if loss_function_name == 'cosine': # Default to cosine_similarity
            all_pairs = positive_pairs + negative_pairs
            random.shuffle(all_pairs)
            for text1, text2, similarity in all_pairs:
                train_examples.append(InputExample(texts=[text1, text2], label=similarity))
        elif loss_function_name == 'mnrl':
            all_pairs = positive_pairs + negative_pairs
            for sample, factor, _ in all_pairs:
                train_examples.append(InputExample(texts=[sample, factor]))
        elif loss_function_name == 'mixture':
            for sample, factor, _ in positive_pairs:
                mnrl_train_examples.append(InputExample(texts=[sample, factor]))

            for sample, factor, similarity in negative_pairs:
                cosine_train_examples.append(InputExample(texts=[sample, factor], label=similarity))

        
        print(f"📊 Final training data:")
        if loss_function_name == 'triplet':
            print(f"   - Total training triplets: {len(train_examples)}")
        elif loss_function_name == 'cosine':
            print(f"   - Positive pairs: {len(positive_pairs)}")
            print(f"   - Negative pairs: {len(negative_pairs)}")
            print(f"   - Total training examples: {len(train_examples)}")
        elif loss_function_name == 'mixture':
            print(f"   - MNRL positive pairs: {len(mnrl_train_examples)}")
            print(f"   - Cosine negative pairs: {len(cosine_train_examples)}")
        
        model_name = getattr(args, 'embedding_model', 'all-MiniLM-L6-v2')
        print(f"🤖 Loading pre-trained model: {model_name}")
        model = SentenceTransformer(model_name)
        
        batch_size = getattr(args, 'embedding_batch_size', 16)
        if loss_function_name == 'mixture':
            print("Using mixture of MNRL and CosineSimilarity losses.")
            mnrl_dataloader = DataLoader(mnrl_train_examples, shuffle=True, batch_size=batch_size)
            cosine_dataloader = DataLoader(cosine_train_examples, shuffle=True, batch_size=batch_size)
        else:
            train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
        
        if loss_function_name == 'mixture':
            mnrl_loss = losses.MultipleNegativesRankingLoss(model)
            cosine_loss = losses.CosineSimilarityLoss(model)
        elif loss_function_name == 'mnrl':
            train_loss = losses.MultipleNegativesRankingLoss(model)
        else:
            train_loss = losses.CosineSimilarityLoss(model)
        
        num_epochs = getattr(args, 'embedding_epochs', 4)
        if loss_function_name == 'mixture':
            warmup_steps = int(len(mnrl_dataloader) * num_epochs * 0.1)
        else:
            warmup_steps = int(len(train_dataloader) * num_epochs * 0.1)
        
        print(f"🚀 Starting training...")
        print(f"   - Model: {model_name}")
        print(f"   - Epochs: {num_epochs}")
        print(f"   - Batch size: {batch_size}")
        print(f"   - Warmup steps: {warmup_steps}")
        print(f"   - Loss function: {loss_function_name}")
        
        if loss_function_name == 'mixture':
            model.fit(
                train_objectives=[(mnrl_dataloader, mnrl_loss), (cosine_dataloader, cosine_loss)],
                epochs=num_epochs,
                warmup_steps=warmup_steps,
                output_path=os.path.join(self.checkpoint_dir, "sample_factor_embedding_model"),
                show_progress_bar=True
            )
        else:
            model.fit(
                train_objectives=[(train_dataloader, train_loss)],
                epochs=num_epochs,
                warmup_steps=warmup_steps,
                output_path=os.path.join(self.checkpoint_dir, "sample_factor_embedding_model"),
                show_progress_bar=True
            )
        
        model_save_path = os.path.join(self.checkpoint_dir, "sample_factor_embedding_model_final")
        model.save(model_save_path)
        print(f"💾 Model saved to: {model_save_path}")
        
        print("\n📊 === Model Evaluation ===")
        
        original_embedding_model = self.embedding_model
        
        self.embedding_model = model
        
        try:
            if test_data is not None:
                print("🧪 Evaluating embedding model on test data using original evaluate function...")
                embedding_eval_results = self.evaluate(test_data, args, is_train=False)
                
                embedding_accuracy = self.eval_results.get('accuracy', 0.0)
                
                print(f"🎯 Embedding Model Test Accuracy: {embedding_accuracy:.4f}")
                
                if hasattr(self, 'eval_results') and 'original_accuracy' in self.eval_results:
                    original_accuracy = self.eval_results['original_accuracy']
                    improvement = embedding_accuracy - original_accuracy
                    print(f"🔄 Original factor method accuracy: {original_accuracy:.4f}")
                    print(f"📊 Embedding vs Original difference: {improvement:+.4f}")
                
                evaluation_results = {
                    'embedding_accuracy': embedding_accuracy,
                    'model_path': model_save_path,
                    'num_factors': len(all_factors),
                    'num_labels': len(all_labels),
                    'num_training_pairs': len(train_examples),
                    'eval_results': self.eval_results
                }
                
                if hasattr(self, 'eval_results') and 'original_accuracy' in self.eval_results:
                    evaluation_results['original_accuracy'] = self.eval_results['original_accuracy']
                    evaluation_results['improvement'] = improvement
                
            else:
                print("⚠️ No test data provided, skipping evaluation.")
                evaluation_results = {
                    'model_path': model_save_path,
                    'num_factors': len(all_factors),
                    'num_labels': len(all_labels),
                    'num_training_pairs': len(train_examples),
                    'message': 'No test data provided for evaluation'
                }
                
        finally:
            self.embedding_model = original_embedding_model
        
        return model, evaluation_results
    

    def record_stage(self, stage_name, func, *fargs, **fkwargs):
        """
        记录一个阶段的耗时与 LLM 调用次数（作为实例方法，方便访问 self.api_call_count）。
        用法： self.record_stage("stage_name", some_callable, arg1, arg2, kw=val)
        """
        before_api = getattr(self, "api_call_count", 0)
        t0 = time.time()
        result = func(*fargs, **fkwargs)
        dur = time.time() - t0
        after_api = getattr(self, "api_call_count", 0)
        api_used = after_api - before_api
        self.runtime_stats[stage_name] = {"duration_sec": dur, "api_calls": api_used}
        print(f"💡 Stage '{stage_name}': duration={dur:.2f}s, api_calls={api_used}")
        return result

    def iterative_factor_extraction_and_refinement(
        self,
        args,
        train_df,
        structured_factors,
        model,
        val_df=None,
        topk=2,
        max_extraction_rounds=3,
        max_refine_rounds=2,
        save_dir_prefix="cn_factors_refined"
    ):
        print("🔄 Starting iterative factor extraction and refinement...")

        # ================== Step 0: 检查是否有已保存的进度 ====================================
        checkpoint_file = os.path.join(self.checkpoint_dir, f"iterative_refinement_progress{self.postfix}.json")

        if os.path.exists(checkpoint_file):
            print("📂 Found existing progress, attempting to resume...")
            try:
                with open(checkpoint_file, "r", encoding='utf-8') as f:
                    progress = json.load(f)
                
                last_completed_round = progress.get("last_completed_round", 0)
                current_structured_factors = progress.get("current_structured_factors", structured_factors)
                
                print(f"✅ Resuming from round {last_completed_round + 1}")
                extraction_round = last_completed_round
                
            except Exception as e:
                print(f"⚠️ Error loading progress: {e}, starting fresh")
                current_structured_factors = structured_factors.copy()
                extraction_round = 0
        else:
            print("🆕 Starting fresh iteration")
            current_structured_factors = structured_factors.copy()
            extraction_round = 0
        
        while extraction_round < max_extraction_rounds:
            extraction_round += 1
            print(f"\n🔄 === Extraction Round {extraction_round} ===")
            
            print(f"🔧 Phase 1: Refining existing factors...")
            refined_factors = self.refine_until_converged(
                args=args,
                train_df=train_df,
                structured_factors=current_structured_factors,
                model=model,
                val_df=val_df,
                topk=topk,
                max_rounds=max_refine_rounds
            )
            
            current_structured_factors = refined_factors

            print(f"\n🧹 Phase 1.5: Cleaning factors with no correct samples...")
            def embed_text(text):
                return model.encode(text, normalize_embeddings=True)

            factors_removed = 0
            all_labels = list(train_df["label_text"].unique())

            for label in all_labels:
                if label not in current_structured_factors or "Cn" not in current_structured_factors[label]:
                    continue
                
                label_misclassified = []
                for i, row in train_df.iterrows():
                    if row["label_text"] != label:
                        continue

                    topk_labels, _, _ = self.get_topk_candidate_labels(
                        row["text"], 
                        current_structured_factors, 
                        model=model, 
                        k=topk, 
                        method=args.cn_embedding_method,
                        use_cs_scoring=False,
                        return_factor_details=True,
                        factor_embedding_method=args.factor_embedding_method
                    )
                    
                    preds = [l for l, _ in topk_labels]
                    if label not in preds:
                        label_misclassified.append({
                            "sample_index": i,
                            "text": row["text"]
                        })
                
                if not label_misclassified:
                    continue  

                factor_analysis = self.analyze_factors_with_errors(
                    label, current_structured_factors, label_misclassified, train_df
                )
                
                factors_to_remove = []
                for factor_info in factor_analysis:
                    if len(factor_info['correct_samples']) == 0:
                        print(f"    🗑️ Removing factor '{factor_info['factor_name']}' from label '{label}' (0 correct samples, {len(factor_info['misclassified_samples'])} errors)")
                        factors_to_remove.append(factor_info['factor_name'])
                        factors_removed += 1
                
                if factors_to_remove:
                    cn_factors = current_structured_factors[label]["Cn"]
                    valid_factors = [f for f in cn_factors if f["name"] not in factors_to_remove]
                    current_structured_factors[label]["Cn"] = valid_factors
                    
                    try:
                        if valid_factors:
                            full_desc = " ".join(f["description"] for f in valid_factors)
                            cn_embedding = embed_text(full_desc)
                            current_structured_factors[label]["cn_embedding"] = cn_embedding
                            print(f"    ✅ Updated embedding for label '{label}' with {len(valid_factors)} remaining factors")
                        else:
                            print(f"    ⚠️ Warning: No factors remaining for label '{label}'")
                    except Exception as e:
                        print(f"    ⚠️ Error updating embedding for label '{label}': {e}")

            print(f"🧹 Removed {factors_removed} factors with no correct samples")
                
            print(f"\n🗑️ Phase 1.6: Cleaning traces of persistently misclassified samples...")

            persistent_misclassified = {}  # {label: [sample_indices]}
            for label in all_labels:
                label_misclassified = []
                
                for i, row in train_df.iterrows():
                    if row["label_text"] != label:
                        continue

                    topk_labels, _, _ = self.get_topk_candidate_labels(
                        row["text"], 
                        current_structured_factors, 
                        model=model, 
                        k=topk, 
                        method=args.cn_embedding_method,
                        use_cs_scoring=False,
                        return_factor_details=True,
                        factor_embedding_method=args.factor_embedding_method
                    )
                    
                    preds = [l for l, _ in topk_labels]
                    if label not in preds:
                        label_misclassified.append(i)
                
                persistent_misclassified[label] = label_misclassified
            samples_cleaned = 0
            for label in all_labels:
                if label not in current_structured_factors or "Cn" not in current_structured_factors[label]:
                    continue
                
                misclassified_indices = set(persistent_misclassified[label])
                if not misclassified_indices:
                    continue
                
                cn_factors = current_structured_factors[label]["Cn"]
                for factor in cn_factors:
                    factor_name = factor["name"]
                    original_scores = factor.get("scores", [])
                    
                    filtered_scores = []
                    removed_count = 0
                    
                    for score, sample_id, reason in original_scores:
                        if sample_id in misclassified_indices:
                            removed_count += 1
                            samples_cleaned += 1
                            print(f"    🗑️ Removed sample {sample_id} from factor '{factor_name}' in label '{label}'")
                        else:
                            filtered_scores.append((score, sample_id, reason))
                    
                    if removed_count > 0:
                        factor["scores"] = filtered_scores
                        print(f"    📊 Factor '{factor_name}': removed {removed_count} misclassified samples, {len(filtered_scores)} scores remaining")

            print(f"🗑️ Cleaned {samples_cleaned} misclassified sample traces from factor scores")

            
            
            print(f"\n🔍 Phase 2: Checking for remaining misclassified samples...")
            misclassified_samples = self.collect_misclassified_samples(
                train_df, current_structured_factors, model, args, topk
            )
            
            if not misclassified_samples:
                print("🎉 ✅ Perfect convergence achieved! No misclassified samples remaining.")
                break
                
            print(f"📊 Found {len(misclassified_samples)} remaining misclassified samples")
            
            print(f"\n🧪 Phase 3: Extracting new factors for misclassified samples...")
            
            train_df_misclassified = self.create_misclassified_dataframe(
                misclassified_samples, train_df
            )
            
            if len(train_df_misclassified) == 0:
                print("⚠️ No valid misclassified samples for factor extraction")
                break
            
            new_save_dir = f"{save_dir_prefix}_round_{extraction_round}"
            

            new_cn_factors = self.extract_all_cn_concepts_iteratively(
                train_df_misclassified,
                list(train_df_misclassified["label_text"].unique()),
                n=5,
                max_concepts=2,  
                max_rounds=3,
                save_dir=new_save_dir,
                existing_factors=current_structured_factors  
            )
            
            if not new_cn_factors:
                print("⚠️ No new factors extracted, stopping iteration")
                break
                
            print(f"\n🔄 Phase 4: Merging new factors with existing ones...")
            current_structured_factors = self.merge_cn_factors(
                existing_factors=current_structured_factors,
                new_factors=new_cn_factors,
                model=model
            )
            self.save_iteration_progress(extraction_round, current_structured_factors, checkpoint_file)
       
            
            print(f"✅ Successfully merged factors for extraction round {extraction_round}")
            
        else:
            print(f"⚠️ Reached maximum extraction rounds ({max_extraction_rounds})")
        
        print(f"\n🎯 === Final Results ===")
        final_misclassified = self.collect_misclassified_samples(
            train_df, current_structured_factors, model, args, topk
        )
        print(f"📊 Final misclassified samples: {len(final_misclassified)}")

        try:
            save_object(current_structured_factors, "structured_factors_cn_refined"+self.postfix, self.checkpoint_dir)
            print(f"💾 Final CN structured factors saved to: structured_factors_cn_refined")
            
            if os.path.exists(checkpoint_file):
                os.remove(checkpoint_file)
                print(f"🗑️ Cleaned up temporary progress file")
                
        except Exception as e:
            print(f"⚠️ Error saving final structured factors: {e}")

        
        return current_structured_factors
    

    

    def iterative_cs_factor_extraction_and_refinement(
        self,
        args,
        train_df,
        structured_factors,
        model,
        max_extraction_rounds=5,  
        max_refine_rounds=3,       
        save_dir_prefix="cs_factors_refined",
        # max_cs_per_pair=20        
    ):

        print("🔄 Starting iterative CS factor extraction and refinement...")
        
        # Step 0: 检查断点续跑
        checkpoint_file = os.path.join(self.checkpoint_dir, f"iterative_cs_refinement_progress{self.postfix}.json")
        
        if os.path.exists(checkpoint_file):
            print("📂 Found existing CS progress, attempting to resume...")
            try:
                with open(checkpoint_file, "r", encoding='utf-8') as f:
                    progress = json.load(f)
                
                last_completed_round = progress.get("last_completed_round", 0)
                current_structured_factors = progress.get("current_structured_factors", structured_factors)
                
                print(f"✅ Resuming CS refinement from round {last_completed_round + 1}")
                extraction_round = last_completed_round
                
            except Exception as e:
                print(f"⚠️ Error loading CS progress: {e}, starting fresh")
                current_structured_factors = structured_factors.copy()
                extraction_round = 0
        else:
            print("🆕 Starting fresh CS iteration")
            current_structured_factors = structured_factors.copy()
            extraction_round = 0
        
        while extraction_round < max_extraction_rounds:
            extraction_round += 1
            print(f"\n🔄 === CS Extraction Round {extraction_round} ===")
            
            print(f"🔧 Phase 1: Refining existing CS factors...")
            refined_factors = self.refine_cs_until_converged(
                args, train_df, current_structured_factors, model, max_refine_rounds
            )
            current_structured_factors = refined_factors
            
            print(f"\n🔍 Phase 2: Checking for remaining misclassified samples...")
            remaining_errors = self.collect_all_cs_misclassified_samples(
                train_df, current_structured_factors, model, args
            )
            
            if not remaining_errors:
                print("🎉 CS convergence achieved! No misclassified samples remaining.")
                self.save_cs_iteration_progress(extraction_round, current_structured_factors, checkpoint_file, final=True)
                break
                
            print(f"📊 Found {len(remaining_errors)} remaining misclassified samples")
            
            print(f"\n🧪 Phase 3: Extracting new CS factors for misclassified samples...")
            new_save_dir = f"{save_dir_prefix}_round_{extraction_round}"
            
            new_cs_factors = self.extract_new_cs_factors_for_errors(
                remaining_errors, train_df, model, current_structured_factors, new_save_dir
            )
            
            if not new_cs_factors:
                print("⚠️ No new CS factors extracted, stopping iteration")
                break
            
            print(f"\n🔄 Phase 4: Adding new CS factors without merging...")
            current_structured_factors = self.add_new_cs_factors_directly(
                current_structured_factors, new_cs_factors
            )
            
            self.save_cs_iteration_progress(extraction_round, current_structured_factors, checkpoint_file)
            
            print(f"✅ Successfully merged CS factors for extraction round {extraction_round}")
            
        else:
            print(f"⚠️ Reached maximum CS extraction rounds ({max_extraction_rounds})")
            self.save_cs_iteration_progress(max_extraction_rounds, current_structured_factors, checkpoint_file, final=True)
        
        print(f"\n🎯 === Final CS Results ===")
        final_misclassified = self.collect_all_cs_misclassified_samples(
            train_df, current_structured_factors, model, args
        )
        print(f"📊 Final misclassified samples: {len(final_misclassified)}")
        try:
            save_object(current_structured_factors, "structured_factors_cs_refined"+self.postfix, self.checkpoint_dir)
            print(f"💾 Final CN structured factors saved to: structured_factors_cs_refined")
            
            if os.path.exists(checkpoint_file):
                os.remove(checkpoint_file)
                print(f"🗑️ Cleaned up temporary progress file")
                
        except Exception as e:
            print(f"⚠️ Error saving final structured factors: {e}")
        
        
        return current_structured_factors
    
    def add_new_cs_factors_directly(self, existing_factors, new_cs_factors):
        updated_factors = existing_factors.copy()
        
        for pair_key, new_factors in new_cs_factors.items():
            label_i, label_j = pair_key.split("__")
            
            if not new_factors:
                continue
                
            print(f"  ➕ Adding {len(new_factors)} new CS factors for {label_i} vs {label_j}")
            
            # 确保标签存在
            if label_i not in updated_factors:
                updated_factors[label_i] = {"Cn": [], "Cs": []}
            
            # 直接添加新因子到现有列表
            updated_factors[label_i]["Cs"].extend(new_factors)
            
            print(f"    ✅ Added CS factors for {label_i}: now has {len(updated_factors[label_i]['Cs'])} total CS factors")
        
        return updated_factors

    
    
    def refine_cs_until_converged(self, args, train_df, structured_factors, model, max_rounds=3):

        def embed_text(text):
            return model.encode(text, normalize_embeddings=True)

        label_set = list(train_df["label_text"].unique())

        for label_i in label_set:
            print(f"\n🔄 Refining Cs for label: {label_i} ...")
            rounds = 0

            while rounds < max_rounds:
                rounds += 1
                print(f"  Round {rounds}...")

                for label_j in label_set:
                    if label_i == label_j:
                        continue

                    # 找出真实是 i，被误判为 j 的样本
                    error_pairs = []
                    for i, row in train_df.iterrows():
                        if row["label_text"] != label_i:
                            continue

                        # 🚨 使用 Cs 评分的候选标签选择
                        topk_labels, _, factor_details = self.get_topk_candidate_labels(
                            row["text"], 
                            structured_factors, 
                            model, 
                            k = args.eval_topk,  # 只看 top1 预测
                            method=args.cn_embedding_method,
                            use_cs_scoring=True,  # 🚨 启用 Cs 评分
                            cs_method=args.score_method,
                            return_factor_details=True,
                            factor_embedding_method=args.factor_embedding_method
                        )

                        predicted_label = topk_labels[0][0] if topk_labels else None
                
                        if predicted_label == label_j:
                            # 🚨 使用你的 find_best_cs_factors 逻辑
                            result = self.find_best_cs_factors(
                                text=row["text"],
                                label_i=label_i, 
                                label_j=predicted_label,
                                structured_factors=structured_factors,
                                model=model
                            )
                            cs_ij_factor = result["cs_ij"]["factor"] if result["cs_ij"] else {}
                            cs_ji_factor = result["cs_ji"]["factor"] if result["cs_ji"] else {}

                            error_pairs.append({
                                "text": row["text"],
                                "true_label": label_i,
                                "predicted_label": label_j,
                                "cs_ij": cs_ij_factor,
                                "cs_ji": cs_ji_factor
                            })

                    if not error_pairs:
                        continue

                    print(f"    🔍 Found {len(error_pairs)} samples misclassified as {label_j}")

                    # 🚨 使用你的参考样本抽取逻辑
                    num_ref_samples = 3
                    ref_samples_i = train_df[train_df["label_text"] == label_i].sample(
                        n=min(num_ref_samples, len(train_df[train_df["label_text"] == label_i]))
                    )
                    ref_samples_j = train_df[train_df["label_text"] == label_j].sample(
                        n=min(num_ref_samples, len(train_df[train_df["label_text"] == label_j]))
                    )

                    # 🚨 使用你的 CS refinement 逻辑
                    updated_ij, updated_ji = self.refine_cs_for_label_pair(
                        label_i=label_i,
                        label_j=label_j,
                        error_samples=error_pairs,
                        ref_samples_i=ref_samples_i,
                        ref_samples_j=ref_samples_j,
                        structured_factors=structured_factors,
                        val_df=train_df  # 使用训练数据作为验证数据
                    )

                    # 🚨 新的描述选择策略：CS 特有的反相似度选择
                    self.select_best_cs_descriptions(
                        updated_ij, updated_ji, label_i, label_j, 
                        train_df, model, args
                    )

                    # 🚨 使用你的合并更新逻辑
                    # 合并更新 Cs(i,j)
                    structured_factors[label_i]["Cs"] = [
                        f for f in structured_factors[label_i]["Cs"]
                        if f["exclude_labels"] != [label_j]
                    ] + updated_ij

                    # 合并更新 Cs(j,i)
                    structured_factors[label_j]["Cs"] = [
                        f for f in structured_factors[label_j]["Cs"]
                        if f["exclude_labels"] != [label_i]
                    ] + updated_ji

            else:
                print(f"  ⚠️ Max rounds reached for {label_i} (Cs refine)")

        return structured_factors
    
    
    
    def select_best_cs_descriptions(self, updated_ij, updated_ji, label_i, label_j, train_df, model, args):

        # 获取标签样本
        samples_i = train_df[train_df["label_text"] == label_i]["text"].tolist()
        samples_j = train_df[train_df["label_text"] == label_j]["text"].tolist()
        
        # 处理 CS(i,j) - 应该与 label_j 样本相似度低
        for factor in updated_ij:
            if "candidate_descriptions" in factor:
                best_desc = self.select_cs_description_by_dissimilarity(
                    factor, samples_j, model, factor_type="exclude"
                )
                factor["description"] = best_desc
                del factor["candidate_descriptions"]
                print(f"      ✅ Selected CS(i,j) description for {factor['name']}")
        
        # 处理 CS(j,i) - 应该与 label_i 样本相似度低  
        for factor in updated_ji:
            if "candidate_descriptions" in factor:
                best_desc = self.select_cs_description_by_dissimilarity(
                    factor, samples_i, model, factor_type="exclude"
                )
                factor["description"] = best_desc
                del factor["candidate_descriptions"]
                print(f"      ✅ Selected CS(j,i) description for {factor['name']}")

    def select_cs_description_by_dissimilarity(self, factor, target_samples, model, factor_type="exclude"):
        """
        选择与目标样本相似度最低的描述（用于排斥性因子）
        """
        candidates = factor.get("candidate_descriptions", [])
        original_description = factor.get("description", "")
        
        # 将原始描述也加入候选
        all_candidates = []
        if original_description:
            all_candidates.append(original_description)
        all_candidates.extend(candidates)
        
        if not all_candidates or not target_samples:
            return all_candidates[0] if all_candidates else ""
        
        # 计算每个候选描述与目标样本的平均相似度
        target_embeddings = model.encode(target_samples, convert_to_numpy=True)
        target_avg_embedding = target_embeddings.mean(axis=0, keepdims=True)
        
        candidate_scores = []
        for i, desc in enumerate(all_candidates):
            desc_embedding = model.encode([desc], convert_to_numpy=True)
            similarity = cosine_similarity(desc_embedding, target_avg_embedding)[0][0]
            
            candidate_scores.append({
                "index": i,
                "description": desc,
                "similarity": similarity,
                "is_original": (i == 0 and original_description)
            })
            
            desc_type = "Original" if (i == 0 and original_description) else f"Candidate {i}"
            print(f"        {desc_type}: avg_similarity={similarity:.4f}")
        
        # 选择相似度最低的（最不像目标样本的）
        best_candidate = min(candidate_scores, key=lambda x: x["similarity"])
        
        print(f"      📉 Selected {'original' if best_candidate['is_original'] else 'candidate'} "
            f"description with lowest similarity: {best_candidate['similarity']:.4f}")
        
        return best_candidate["description"]
    
    def collect_all_cs_misclassified_samples(self, train_df, structured_factors, model, args):

        misclassified_samples = []
        
        for i, row in train_df.iterrows():
            true_label = row["label_text"]
            
            # 使用 CS 评分进行预测
            topk_labels, _, _ = self.get_topk_candidate_labels(
                row["text"], 
                structured_factors, 
                model=model, 
                k=args.eval_topk, 
                method=args.cn_embedding_method,
                use_cs_scoring=True,  # 🚨 启用 CS 评分
                cs_method=args.score_method,
                return_factor_details=True,
                factor_embedding_method=args.factor_embedding_method
            )
            
            predicted_label = topk_labels[0][0] if topk_labels else None
            
            if predicted_label != true_label:
                misclassified_samples.append({
                    "sample_index": i,
                    "text": row["text"],
                    "true_label": true_label,
                    "predicted_label": predicted_label
                })
        
        return misclassified_samples

    def collect_misclassified_samples_for_pair(self, train_df, structured_factors, model, args, true_label, pred_label):
        """
        收集特定标签对的误分类样本
        """
        error_samples = []
        
        for i, row in train_df.iterrows():
            if row["label_text"] != true_label:
                continue
            
            topk_labels, _, _ = self.get_topk_candidate_labels(
                row["text"], 
                structured_factors, 
                model=model, 
                k=args.eval_topk,
                method=args.cn_embedding_method,
                use_cs_scoring=True,
                cs_method=args.score_method,
                return_factor_details=True,
                factor_embedding_method=args.factor_embedding_method
            )
            
            predicted = topk_labels[0][0] if topk_labels else None
            
            if predicted == pred_label:
                # 找到最佳匹配的 CS 因子
                cs_result = self.find_best_cs_factors(
                    row["text"], true_label, pred_label, structured_factors, model
                )
                
                error_samples.append({
                    "text": row["text"],
                    "sample_index": i,
                    "true_label": true_label,
                    "predicted_label": pred_label,
                    "cs_ij": cs_result.get("cs_ij"),
                    "cs_ji": cs_result.get("cs_ji")
                })
        
        return error_samples
    
    def collect_misclassified_samples(self, train_df, structured_factors, model, args, topk):
        """
        收集所有误分类的样本
        
        Returns:
            List[Dict]: 误分类样本信息列表
        """
        misclassified_samples = []
        
        for i, row in train_df.iterrows():
            true_label = row["label_text"]
            
            topk_labels, _, _ = self.get_topk_candidate_labels(
                row["text"], 
                structured_factors, 
                model=model, 
                k=topk, 
                method=args.cn_embedding_method,
                use_cs_scoring=False,
                return_factor_details=True,
                factor_embedding_method=args.factor_embedding_method
            )
            
            preds = [l for l, _ in topk_labels]
            
            if true_label not in preds:
                misclassified_samples.append({
                    "sample_index": i,
                    "text": row["text"],
                    "true_label": true_label,
                    "predicted_labels": preds,
                    "predicted_top1": preds[0] if preds else "N/A"
                })
        
        return misclassified_samples
    
    def extract_new_cs_factors_for_errors(self, error_samples, train_df, model, existing_factors, save_dir):

        """
        为误分类样本抽取新的 CS 因子，每个标签对最多抽取 2 个
        """
        # 按标签对分组错误样本
        # 🚨 清理旧的保存目录
        if os.path.exists(save_dir):
            import shutil

            shutil.rmtree(save_dir)
            print(f"🗑️ Cleaned up existing save_dir: {save_dir}")

        pair_errors = defaultdict(list)
        for error in error_samples:
            true_label = error.get('true_label')
            predicted_label = error.get('predicted_label')
            
            if not true_label or not predicted_label:
                print(f"⚠️ Skipping error sample with missing labels: {error}")
                continue
            
            pair_key = f"{error['true_label']}__{error['predicted_label']}"
            pair_errors[pair_key].append(error)
        print(f"📊 Grouped errors into {len(pair_errors)} label pairs:")

        for pair_key, errors in pair_errors.items():
            print(f"  - {pair_key}: {len(errors)} errors")
        new_cs_factors = {}
        
        for pair_key, errors in pair_errors.items():
            true_label, pred_label = pair_key.split("__")
            
            print(f"🧪 Extracting new CS factors for {true_label} vs {pred_label}")
            
            # 构建训练样本：错误样本作为 true_label 的正例
            error_texts = [e["text"] for e in errors]
            
            # 调用原有的 CS 抽取函数（带去重功能）
            new_factors = self.extract_cs_factors_for_pair_with_deduplication(
                true_label, pred_label, 
                error_texts, 
                existing_factors,
                save_dir,
                max_concepts=2  # 🚨 每个标签对最多 2 个新因子
            )
            
            if new_factors:
                new_cs_factors[pair_key] = new_factors
        
        return new_cs_factors

    def extract_cs_factors_for_pair_with_deduplication(self, label_i, label_j, error_texts, existing_factors, save_dir, max_concepts=2):
        """
        抽取新的 CS 因子，复用原有的 extract_all_cs_concepts_pairwise_iteratively 逻辑
        """
        # 🚨 添加 error_texts 检查
        print(f"🔧 extract_cs_factors_for_pair_with_deduplication:")
        print(f"  - label_i: {label_i}, label_j: {label_j}")
        print(f"  - error_texts count: {len(error_texts) if error_texts else 0}")
        print(f"  - max_concepts: {max_concepts}")
        if not error_texts:
            print(f"⚠️ No error texts provided for CS factor extraction ({label_i} vs {label_j})")
            return []
        
         # 显示错误文本的前100个字符
        for i, text in enumerate(error_texts[:2]):
            print(f"  - Error text {i+1}: {text[:100]}...")
        
        
        # 构建包含错误样本的临时 DataFrame
        temp_df = pd.DataFrame({
            'text': error_texts,
            'label_text': [label_i] * len(error_texts)
        })
        print(f"🔧 Created temp DataFrame with {len(temp_df)} samples")
        print(f"  - DataFrame shape: {temp_df.shape}")
        print(f"  - DataFrame columns: {temp_df.columns.tolist()}")

        if not hasattr(self, 'train_df') or self.train_df is None:
            print(f"❌ self.train_df is None or doesn't exist!")
            return []
        print(f"  - self.train_df shape: {self.train_df.shape}")
        print(f"  - Available labels in train_df: {self.train_df['label_text'].unique()}")
    
        train_samples_i = self.train_df[self.train_df["label_text"] == label_i]
        train_samples_j = self.train_df[self.train_df["label_text"] == label_j]
        print(f"  - Training samples for {label_i}: {len(train_samples_i)}")
        print(f"  - Training samples for {label_j}: {len(train_samples_j)}")
        
        
        
        # 🚨 添加 DataFrame 验证
        if len(temp_df) == 0:
            print(f"⚠️ Empty temporary DataFrame for CS factor extraction ({label_i} vs {label_j})")
            return []
        
        print(f"🔧 Created temp DataFrame with {len(temp_df)} samples for CS extraction ({label_i} vs {label_j})")
        
        # 🚨 使用错误样本模式调用，传入完整的训练数据用于采样和评估
        try:
            cs_factors = self.extract_all_cs_concepts_pairwise_iteratively(
                temp_df,                    # 这个现在不用于采样，只是为了兼容接口
                [label_i, label_j],         # 只处理这一对标签
                n=min(3, len(error_texts)), # 使用较少的样本数
                max_concepts=max_concepts,
                max_rounds=2,
                save_dir=save_dir,
                is_error=True,              # 🚨 启用错误样本模式
                val_df=self.train_df        # 🚨 传入完整训练数据用于采样
            )
            
            pair_key = f"{label_i}__{label_j}"
            result = cs_factors.get(pair_key, [])
            print(f"✅ Extracted {len(result)} CS factors for pair {pair_key}")
            return result
            
        except Exception as e:
            print(f"❌ Error in CS factor extraction for {label_i} vs {label_j}: {e}")
            return []
    
    def merge_new_cs_factors(self, existing_factors, new_cs_factors, model, max_cs_per_pair=20):
        """
        合并新的 CS 因子，应用数量限制
        """
        merged_factors = existing_factors.copy()
        
        for pair_key, new_factors in new_cs_factors.items():
            label_i, label_j = pair_key.split("__")
            
            if not new_factors:
                continue
                
            print(f"  🔀 Merging {len(new_factors)} new CS factors for {label_i} vs {label_j}")
            
            # 确保标签存在
            if label_i not in merged_factors:
                merged_factors[label_i] = {"Cn": [], "Cs": []}
            
            # 获取现有的 CS(i,j) 因子
            existing_cs_ij = [
                f for f in merged_factors[label_i]["Cs"] 
                if label_j in f.get("exclude_labels", [])
            ]
            
            # 合并并应用数量限制
            all_cs_ij = existing_cs_ij + new_factors
            
            if len(all_cs_ij) > max_cs_per_pair:
                print(f"    ⚠️ CS(i,j) factors exceed limit ({len(all_cs_ij)} > {max_cs_per_pair}), keeping recent {max_cs_per_pair}")
                # 保留最近的因子（可以后续实现基于使用频率的删除策略）
                all_cs_ij = all_cs_ij[-max_cs_per_pair:]
            
            # 更新因子列表
            other_cs = [
                f for f in merged_factors[label_i]["Cs"] 
                if label_j not in f.get("exclude_labels", [])
            ]
            merged_factors[label_i]["Cs"] = other_cs + all_cs_ij
            
            print(f"    ✅ Updated CS factors for {label_i}: {len(all_cs_ij)} factors for excluding {label_j}")
        
        return merged_factors
    
    def save_cs_iteration_progress(self, round_num, structured_factors, checkpoint_file, final=False):
        """
        保存 CS 迭代进度
        """
        try:
            progress = {
                "last_completed_round": round_num,
                "current_structured_factors": structured_factors,
                "timestamp": str(pd.Timestamp.now()),
                "is_final": final,
                "progress_type": "cs_refinement"
            }
            
            temp_file = checkpoint_file + ".tmp"
            with open(temp_file, "w", encoding='utf-8') as f:
                json.dump(progress, f, ensure_ascii=False, indent=2, default=str)
            
            with open(temp_file, "r", encoding='utf-8') as f:
                json.load(f)
            
            os.rename(temp_file, checkpoint_file)
            
            status = "final" if final else "intermediate"
            print(f"💾 Saved CS {status} progress after round {round_num}")
            
        except Exception as e:
            print(f"⚠️ Error saving CS progress: {e}")
            if os.path.exists(temp_file):
                os.remove(temp_file)
    
    def create_misclassified_dataframe(self, misclassified_samples, original_train_df):
        """
        根据误分类样本信息创建新的 DataFrame，保持原始索引
        
        Args:
            misclassified_samples: 误分类样本信息列表
            original_train_df: 原始训练数据
            
        Returns:
            pd.DataFrame: 保持原始索引的误分类样本 DataFrame
        """
        if not misclassified_samples:
            return pd.DataFrame()
        
        # 提取误分类样本的索引
        misclassified_indices = [sample["sample_index"] for sample in misclassified_samples]
        
        # 🚨 关键：使用 .loc 保持原始索引
        train_df_misclassified = original_train_df.loc[misclassified_indices].copy()
        
        print(f"📋 Created misclassified DataFrame:")
        print(f"  - Total samples: {len(train_df_misclassified)}")
        print(f"  - Index range: {train_df_misclassified.index.min()} - {train_df_misclassified.index.max()}")
        
        # 验证索引一致性
        expected_indices = set(misclassified_indices)
        actual_indices = set(train_df_misclassified.index)
        if expected_indices != actual_indices:
            print(f"⚠️ Warning: Index mismatch detected!")
            print(f"  Expected: {len(expected_indices)} indices")
            print(f"  Actual: {len(actual_indices)} indices")
        
        # 按标签统计
        label_counts = train_df_misclassified["label_text"].value_counts()
        print(f"  - Label distribution:")
        for label, count in label_counts.items():
            print(f"    {label}: {count} samples")
        
        return train_df_misclassified
    
    def merge_cn_factors(self, existing_factors, new_factors, model):
        """
        将新抽取的因子与现有因子合并
        
        Args:
            existing_factors: 现有的结构化因子
            new_factors: 新抽取的因子字典
            model: embedding 模型
            
        Returns:
            dict: 合并后的结构化因子
        """
        merged_factors = existing_factors.copy()
        
        def embed_text(text):
            return model.encode(text, normalize_embeddings=True)
        
        for label, new_cn_list in new_factors.items():
            if not new_cn_list:
                continue
                
            print(f"  🔀 Merging {len(new_cn_list)} new factors for label '{label}'")
            
            # 确保标签存在于 merged_factors 中
            if label not in merged_factors:
                merged_factors[label] = {"Cn": [], "Cs": []}
            
            # 获取现有的 Cn 因子
            existing_cn_factors = merged_factors[label].get("Cn", [])
            
            # 合并新因子到现有因子列表
            all_cn_factors = existing_cn_factors + new_cn_list
            
            # 🚨 可选：去重逻辑（基于因子名称）
            seen_names = set()
            deduplicated_factors = []
            
            for factor in all_cn_factors:
                factor_name = factor.get("name", "")
                if factor_name and factor_name not in seen_names:
                    seen_names.add(factor_name)
                    deduplicated_factors.append(factor)
                elif not factor_name:
                    # 如果没有名称，保留因子但给它一个唯一名称
                    factor["name"] = f"unnamed_factor_{len(deduplicated_factors)}"
                    deduplicated_factors.append(factor)
            
            # 更新合并后的因子
            merged_factors[label]["Cn"] = deduplicated_factors
            
            # 重建该标签的 embedding
            try:
                full_desc = " ".join(f["description"] for f in deduplicated_factors)
                cn_embedding = embed_text(full_desc)
                merged_factors[label]["cn_embedding"] = cn_embedding
                
                print(f"    ✅ Updated '{label}': {len(existing_cn_factors)} existing + {len(new_cn_list)} new = {len(deduplicated_factors)} total factors")
                
            except Exception as e:
                print(f"    ⚠️ Error creating embedding for label '{label}': {e}")
        
        return merged_factors
    


    def build_factors_incrementally(self, data, args):
        """
        完整的增量式因子构建流水线：Prior -> Initial -> Merged -> Structured
        适合大数据集，支持断点续传
        """
        print("🔄 Using incremental factor building pipeline...")
        
        # Step 1: 初始化 Prior Factors
        print("=== Step 1: Prior Factors ===")
        self.prior_cn = load_object("prior_cn", self.checkpoint_dir)
        self.prior_cs = load_object("prior_cs", self.checkpoint_dir)
        
        if not self.prior_cn or not self.prior_cs:
            print("Generating prior factors...")
            seed_samples = data[:2]
            self.prior_cn, self.prior_cs = self.generate_cn_cs_priors(seed_samples, self.labels)
            save_object(self.prior_cn, "prior_cn", self.checkpoint_dir)
            save_object(self.prior_cs, "prior_cs", self.checkpoint_dir)
            print(f"✅ Prior factors saved: Cn={len(self.prior_cn)}, Cs={sum(len(v) for v in self.prior_cs.values())}")
        else:
            print(f"✅ Prior factors loaded: Cn={len(self.prior_cn)}, Cs={sum(len(v) for v in self.prior_cs.values())}")

        # Step 2: 初筛因子
        print("\n=== Step 2: Initial Factors ===")
        self.initial_factors = load_object("initial_factors" + self.postfix, self.checkpoint_dir)
        if not self.initial_factors:
            self.initial_factors = self.extract_initial_factors(data, self.labels)
            save_object(self.initial_factors, "initial_factors" + self.postfix, self.checkpoint_dir)
            print(f"✅ Initial factors extracted: {len(self.initial_factors)}")
        else:
            print(f"✅ Initial factors loaded: {len(self.initial_factors)}")

        # Step 3: 合并因子
        print("\n=== Step 3: Merging Factors ===")
        self.merged_factors = load_object("merged_factors", self.checkpoint_dir) or []
        merged_labels_list = set(load_object("merged_labels", self.checkpoint_dir) or [])
        
        merged_labels = set(merged_labels_list)
        remaining_labels = set(self.labels) - merged_labels
        print(f"Found {len(self.merged_factors)} merged factors for {len(merged_labels)} labels")
        print(f"Remaining labels to merge: {remaining_labels}")
        
        if remaining_labels:
            print("Continuing factor merging...")
            new_merged, new_labels = self.cluster_and_merge_factors_incremental(
                self.initial_factors, remaining_labels, self.merged_factors
            )
            
            self.merged_factors.extend(new_merged)
            merged_labels.update(new_labels)
            save_object(self.merged_factors, "merged_factors", self.checkpoint_dir)
            save_object(list(merged_labels), "merged_labels", self.checkpoint_dir)
            print(f"✅ Merged factors updated: {len(self.merged_factors)} total factors")
        else:
            print(f"✅ Factor merging completed: {len(self.merged_factors)} factors")

        # Step 4: 构建结构化因子
        print("\n=== Step 4: Structured Factors ===")
        structured_factors = load_object("structured_factors", self.checkpoint_dir) or {}
        completed_labels = set(structured_factors.keys())
        
        remaining_structured = set(self.labels) - completed_labels
        print(f"Found structured factors for {len(completed_labels)} labels")
        print(f"Remaining labels: {remaining_structured}")

        if remaining_structured:
            print("Continuing structured factor building...")
            new_structured = self.categorize_cn_cs_incremental(
                data, remaining_structured, self.merged_factors, structured_factors, cn_k=args.cn_k
            )
            
            structured_factors.update(new_structured)
            save_object(structured_factors, "structured_factors", self.checkpoint_dir)
            print(f"✅ Structured factors updated: {len(structured_factors)} labels")
        else:
            print(f"✅ Structured factors completed: {len(structured_factors)} labels")

        return structured_factors

    def build_factors_directly(self, data, args, is_iter=False):
        """
        直接提取 Cn/Cs 因子，跳过 merge 和 category 步骤
        适合中小数据集，快速原型验证
        """
        print("⚡ Using direct factor building (fast mode)...")

        

        structured_factors = load_object("structured_factors_initial_iter" + self.postfix, self.checkpoint_dir)


        if not structured_factors:
            print("Building structured factors directly...")
            # structured_factors = self.build_structured_factors(args, data, self.labels, k=args.batch_k, n = args.n_sample, is_iter=is_iter)
            # 请求在内部把 CN / CS 生成分别计时
            #每次输给llm的数量是 batch_k,
            structured_factors = self.build_structured_factors(args, data, self.labels, k=args.batch_k, n = args.n_sample, is_iter=is_iter, record_stages=True)
            
            save_object(structured_factors, "structured_factors_initial_iter" + self.postfix, self.checkpoint_dir)

            print(f"✅ Structured factors built: {len(structured_factors)} labels")
        else:
            print(f"✅ Structured factors loaded: {len(structured_factors)} labels")
        
        return structured_factors

    

       
    def call_llm(self, prompt):
        max_retries = 5  # 添加最大重试次数限制
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                self.api_call_count += 1
                if "qwen" in self.model or "deepseek" in self.model or "gpt" in self.model:    
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "user", "content": prompt},
                        ],
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,  # 添加 max_tokens 参数
                        stream=False
                    )
                    return response.choices[0].message.content.strip()
                elif "gemini" in self.model:
                    response = self.client.models.generate_content(
                        model=self.model, contents=prompt
                    )
                    return response.text
            except Exception as e:  # 捕获更广泛的异常，不只是 RequestException
                retry_count += 1
                print(f"[WARN] API error (attempt {retry_count}/{max_retries}): {e}")
                if retry_count >= max_retries:
                    raise e  # 超过最大重试次数时抛出异常
                time.sleep(3)




    def generate_cn_cs_priors(self, samples, label_list):
        prior_cn = {}
        prior_cs = {}

        for label in label_list:
            print(f"Generating prior Cn for label: {label}")
            prior_cn[label] = self.call_llm_for_cn(samples, label)

            cs_list = []
            for neg_label in label_list:
                if neg_label == label:
                    continue
                print(f"  Generating prior Cs: {label} vs {neg_label}")
                cs_list.extend(self.call_llm_for_cs(label, neg_label, samples))  # 多个排斥因子收集

            prior_cs[label] = cs_list

        return prior_cn, prior_cs
    
    
    def extract_initial_factors(self, train_df, label_names):
    
        factor_pool = []
        for label in label_names:
            samples = train_df[train_df["label_text"] == label]
            for idx, row in samples.iterrows():
                try:               
                    result = self.call_llm_extract_factors(row["text"], label)   
                    for f in result:
                        if "name" in f and "quote" in f:
                            factor_pool.append({
                                "name": f["name"],
                                "quote": f["quote"],
                                "label": label,  # 使用字符串格式的标签
                                "source_id": row.get("id", idx)
                            })
                        else:
                            print(f"⚠️ Factor missing required fields: {f}")
                            
                except Exception as e:
                    print(f"❌ Error processing sample {idx}: {e}")
                    continue

        return factor_pool
    
    # def build_structured_factors(self, args, train_df, label_names, k=10, n = 5, is_iter=False):
    def build_structured_factors(self, args, train_df, label_names, k=10, n = 5, is_iter=False, record_stages=False):
            """
            综合调用 Cn 和 Cs 抽取函数，生成结构化因子集合。
            输出: structured[label] = {"Cn": [...], "Cs": [...]} 格式
            """
            # if is_iter:
            #     cn = self.extract_all_cn_concepts_iteratively(train_df, label_names, n = args.n_sample, max_concepts=5, max_rounds=10)
            #     raw_cs = self.extract_all_cs_concepts_pairwise_iteratively(train_df, label_names, n= args.n_sample, max_concepts=5, max_rounds=10, save_dir="cs_factors")
            #     # 把 pairwise Cs 转成 per-label Cs
            if is_iter:
                if record_stages:
                    cn = self.record_stage("cn_generation", self.extract_all_cn_concepts_iteratively, train_df, label_names, n = args.n_sample, max_concepts=args.max_concpets, max_rounds=10, save_dir="cn_factors")
                    raw_cs = self.record_stage("cs_generation", self.extract_all_cs_concepts_pairwise_iteratively, train_df, label_names, n= args.n_sample, max_concepts=args.max_concpets, max_rounds=10, save_dir="cs_factors")
                else:
                    cn = self.extract_all_cn_concepts_iteratively(train_df, label_names, n = args.n_sample, max_concepts=args.max_concpets, max_rounds=5)
                    raw_cs = self.extract_all_cs_concepts_pairwise_iteratively(train_df, label_names, n= args.n_sample, max_concepts=args.max_concpets, max_rounds=10, save_dir="cs_factors")
                                
                cs = defaultdict(list)
                for pair_key, concept_list in raw_cs.items():
                    label_i, _ = pair_key.split("__")
                    cs[label_i].extend(concept_list)
            else:
                # cn = self.extract_cn_factors_from_samples(train_df, label_names, k)
                # cs = self.extract_cs_factors_pairwise(train_df, label_names, k)
                if record_stages:
                    cn = self.record_stage("cn_generation", self.extract_cn_factors_from_samples, train_df, label_names, k)
                    cs = self.record_stage("cs_generation", self.extract_cs_factors_pairwise, train_df, label_names, k)
                else:
                    cn = self.extract_cn_factors_from_samples(train_df, label_names, k)
                    cs = self.extract_cs_factors_pairwise(train_df, label_names, k)
 

            structured = {}
            for label in label_names:
                structured[label] = {
                    "Cn": cn.get(label, []),
                    "Cs": cs.get(label, [])
                }

            return structured


    def extract_all_cn_concepts_iteratively(
        self,
        train_df,
        label_list,
        n=5, # 提取Cn的时候的reference sample数量
        max_concepts=5, #
        max_rounds=10, 
        save_dir="cn_factors",
        existing_factors=None

    ):
        """
        针对每个 label 提取 Cn 概念，支持断点续跑与逐标签保存。
        每个 label 输出一个 json 文件：cn_factors/{label}.json
        最终返回结构：{label: [factor1, factor2, ...]}
        """

        os.makedirs(self.checkpoint_dir / save_dir, exist_ok=True)
        all_structured_factors = {}

        for label in label_list:
            # save_path = os.path.join(self.checkpoint_dir / save_dir, f"{label}.json")
            # sanitize label to be a safe filename (replace slashes etc.)
            safe_label = re.sub(r'[\\/]', '__', label)
            dir_path = os.path.join(self.checkpoint_dir, save_dir)
            os.makedirs(dir_path, exist_ok=True)
            save_path = os.path.join(dir_path, f"{safe_label}.json")

            if os.path.exists(save_path):
                print(f"⏩ Attempting to load existing label: {label}")
                try:
                    # 🚨 添加文件验证和错误处理
                    with open(save_path, "r", encoding='utf-8') as f:
                        content = f.read().strip()
                        if not content:
                            print(f"⚠️ Empty file found for {label}, regenerating...")
                            os.remove(save_path)  # 删除空文件
                        else:
                            loaded_data = json.loads(content)
                            all_structured_factors[label] = loaded_data
                            print(f"✅ Successfully loaded {label}")
                            continue
                            
                except json.JSONDecodeError as e:
                    print(f"⚠️ Corrupted JSON file for {label} (error: {e}), regenerating...")
                    os.remove(save_path)  # 删除损坏的文件
                except Exception as e:
                    print(f"⚠️ Error loading {label} (error: {e}), regenerating...")
                    os.remove(save_path)  # 删除有问题的文件


            print(f"\n🟢 Processing label: {label}")
            all_samples = train_df[train_df["label_text"] == label]
            # 🚨 添加样本数量检查
            if len(all_samples) == 0:
                print(f"⚠️ No samples found for label {label}, skipping...")
                all_structured_factors[label] = []
                continue

            # 🚨 获取该标签的已有因子
            label_existing_factors = []
            if existing_factors and label in existing_factors:
                label_existing_factors = existing_factors[label].get("Cn", [])
                print(f"  📋 Found {len(label_existing_factors)} existing factors for label '{label}'")
            
            remaining_samples = set(all_samples.index)
            accepted_concepts = []
            round_count = 0

            while round_count < max_rounds:
                round_count += 1
                print(f"[Round {round_count}] Remaining samples: {len(remaining_samples)}")

                if not remaining_samples and len(accepted_concepts) >= max_concepts:
                    break

                # 🚨 修改：优先从 remaining_samples 选择，不足时从所有样本补充
                selected_indices = []
                
                # Step 1: 优先选择剩余样本
                remaining_count = min(n, len(remaining_samples))
                if remaining_count > 0:
                    selected_indices.extend(random.sample(list(remaining_samples), remaining_count))
                
                # Step 2: 如果不足 n 个，从所有样本中补充
                if len(selected_indices) < n:
                    needed = n - len(selected_indices)
                    # 排除已选择的样本
                    available_samples = set(all_samples.index) - set(selected_indices)
                    if available_samples:
                        supplement_count = min(needed, len(available_samples))
                        supplement_indices = random.sample(list(available_samples), supplement_count)
                        selected_indices.extend(supplement_indices)
                        print(f"  📝 Added {supplement_count} supplement samples (total: {len(selected_indices)})")
                

                # sample_indices = random.sample(list(remaining_samples), min(n, len(remaining_samples)))
                selected_samples = all_samples.loc[selected_indices]

                all_known_concepts = label_existing_factors + accepted_concepts
                new_concepts = self.call_llm_propose_concepts(
                    selected_samples, all_known_concepts, label
                )
                for concept in new_concepts:
                    results = self.evaluate_concept_on_all_samples(concept, all_samples)

                    if not self.is_concept_valid(results):
                        continue

                    # if any(score == -1 for score, _, _ in results):
                    #     continue

                    explained_ids = [sample_id for (score, sample_id, _) in results if score == 1]
                    remaining_samples -= set(explained_ids)

                    accepted_concepts.append({
                        "name": concept["name"],
                        "description": concept.get("description", "").strip(),
                        "explanation": concept.get("explanation", ""),
                        "label": [label],
                        "scores": results
                    })

                # ✅ 判断是否满足停止条件：3个以上 concept 且 所有样本都有至少一个 score == 1
                if len(accepted_concepts) >= max_concepts:
                    all_ids = set(all_samples.index)
                    covered_ids = set()
                    for factor in accepted_concepts:
                        for score, sid, _ in factor["scores"]:
                            if score == 1:
                                covered_ids.add(sid)
                    if covered_ids == all_ids:
                        print("✅ All samples covered by at least one concept. Stopping.")
                        break

            try:
                # 先保存到临时文件
                # temp_path = save_path + ".tmp"
                # with open(temp_path, "w", encoding='utf-8') as f:
                #     json.dump(accepted_concepts, f, ensure_ascii=False, indent=2)

                # 先保存到临时文件，确保目录存在（防护）
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                temp_path = save_path + ".tmp"
                with open(temp_path, "w", encoding='utf-8') as f:
                    json.dump(accepted_concepts, f, ensure_ascii=False, indent=2)
                
                # 验证临时文件
                with open(temp_path, "r", encoding='utf-8') as f:
                    json.load(f)  # 验证可以正确解析
                
                # 替换原文件
                os.rename(temp_path, save_path)
                print(f"✅ Saved {label} to {save_path}")
                
            except Exception as e:
                print(f"❌ Error saving {label}: {e}")
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            # 继续执行，不中断整个流程
            all_structured_factors[label] = accepted_concepts

        return all_structured_factors


    
    def call_llm_propose_concepts(self, samples, known_concepts, label):
        """
        LLM 提出当前标签的 1–2 个新概念，用于辅助判断是否属于该标签。
        现在会考虑已有的概念，避免重复。
        
        Args:
            samples: 样本数据
            known_concepts: 已知概念列表（包括已有因子和本轮已接受的概念）
            label: 当前标签
        """
        # 🚨 格式化已有概念信息
        if known_concepts:
            existing_block = "\n".join([
                f"- {c['name']}: {c.get('description', 'No description available')}" 
                for c in known_concepts
            ])
        else:
            existing_block = "None"

        prompt = get_prompt_llm_propose_concepts_with_existing(
            self.dataset_name, samples, known_concepts, label, existing_block
        )

        response = self.call_llm(prompt)
        try:
            parsed = self.parse_deepseek_response(response, label)
        except Exception as e:
            print("[Concept Propose Error] Cannot parse response.")
            print(response)
            return []
        return parsed
    
    def evaluate_concept_on_all_samples(self, concept, samples):
        """
        对所有样本进行打分，判断该 concept 是否适用于该标签下的样本。
        返回值为 list，每项为 (score, sample_id, reason)
        
        Args:
            concept: 包含 name 和 description 的概念字典
            samples: pandas DataFrame 或类似的样本数据
        """
        concept_name = concept["name"]
        concept_description = concept["description"]

        # # 🚨 统一样本处理逻辑
        # sample_blocks = [
        #     f"[{i}] {row['text'].strip()}" for i, row in samples.iterrows()
        # ]
        # joined_samples = "\n\n".join(sample_blocks)
        sample_blocks = []
        index_mapping = {}  # 映射序号到实际的DataFrame索引
        
        for seq_idx, (df_idx, row) in enumerate(samples.iterrows()):
            sample_blocks.append(f"[{seq_idx}] {row['text'].strip()}")
            index_mapping[seq_idx] = df_idx  # 记录映射关系
        
        joined_samples = "\n\n".join(sample_blocks)

        prompt = get_prompt_evaluate_concept(self.dataset_name, concept_name, concept_description, 
                                             len(samples), joined_samples)
        response = self.call_llm(prompt)
        
        # 🚨 使用统一的解析方法
        try:
            parsed = self.parse_scoring_response(response)
        except Exception as e:
            print("[Concept Scoring Error] Cannot parse response:")
            print(response)
            return []

        results = []
        for item in parsed:
            if "index" in item and "score" in item:
                sample_id = samples.index[item["index"]]
                results.append((item["score"], int(sample_id), item.get("reason", "")))

        return results



    def extract_all_cs_concepts_pairwise_iteratively(
        self,
        train_df,
        label_list,
        n=5,
        max_concepts=5,
        max_rounds=10,
        save_dir="cs_factors",
        is_error=False,        # 🚨 新增参数
        val_df=None           # 🚨 新增参数
    ):
        """
        对所有标签对 (i, j) 提取支持 label i、排除 label j 的概念因子（Cs）
        自动保存每对标签组合结果，支持断点续跑
        
        Args:
            is_error: 是否为错误样本抽取模式
            val_df: 验证数据集，当 is_error=True 时用于采样
        """
        os.makedirs(self.checkpoint_dir / save_dir, exist_ok=True)
        structured_factors = {}

        for label_i in label_list:
            for label_j in label_list:
                if label_i == label_j:
                    continue

                # save_key = f"{label_i}__{label_j}"
                # save_path = os.path.join(self.checkpoint_dir / save_dir, f"{save_key}.json")

                save_key = f"{label_i}__{label_j}"
                # sanitize save_key to avoid creating nested dirs when labels contain '/'
                safe_key = re.sub(r'[\\/]', '__', save_key)
                dir_path = os.path.join(self.checkpoint_dir, save_dir)
                os.makedirs(dir_path, exist_ok=True)
                save_path = os.path.join(dir_path, f"{safe_key}.json")

                print(f"\n🧪 Processing pair: {save_key}")
                print(f"  - is_error mode: {is_error}")
                print(f"  - val_df provided: {val_df is not None}")
                


                # ✅ 若已有保存，直接跳过
                if os.path.exists(save_path):
                    print(f"⏩ Skipping {save_key} (already exists)")
                    try:
                        with open(save_path, "r") as f:
                            structured_factors[save_key] = json.load(f)
                    except Exception as e:
                        print(f"⚠️ Error loading {save_path}: {e}, will regenerate")
                        os.remove(save_path)
                    else:
                        continue

                print(f"\n🧪 Extracting Cs({label_i}, {label_j})")
                
                # 🚨 根据 is_error 参数选择数据源
                if is_error and val_df is not None:
                    # 错误样本模式：从 val_df 中抽取样本用于评估
                    df_i = val_df[val_df["label_text"] == label_i]
                    df_j = val_df[val_df["label_text"] == label_j]
                    print(f"📊 Error mode: Using val_df with {len(df_i)} samples for {label_i} vs {len(df_j)} samples for {label_j}")
                else:
                    # 正常模式：使用 train_df
                    df_i = train_df[train_df["label_text"] == label_i]
                    df_j = train_df[train_df["label_text"] == label_j]
                    print(f"📊 Normal mode: Using train_df with {len(df_i)} samples for {label_i} vs {len(df_j)} samples for {label_j}")

                print(f"  - df_i shape: {df_i.shape}")
                print(f"  - df_j shape: {df_j.shape}")
                
                # 🚨 添加数据验证
                if len(df_i) == 0:
                    print(f"⚠️ No samples found for label_i='{label_i}', skipping pair {save_key}")
                    structured_factors[save_key] = []
                    continue
                    
                if len(df_j) == 0:
                    print(f"⚠️ No samples found for label_j='{label_j}', skipping pair {save_key}")
                    structured_factors[save_key] = []
                    continue
                
                remaining_j = set(df_j.index)
                accepted_concepts = []
                round_count = 0

                while round_count < max_rounds:
                    round_count += 1
                    print(f"[Round {round_count}] Remaining J samples: {len(remaining_j)}")

                    if not remaining_j:
                        break
                    # if len(accepted_concepts) >= max_concepts:
                    #     break

                    # 🚨 修改采样逻辑
                    if is_error and val_df is not None:
                        # 错误样本模式：从 val_df 中采样，而不是从 train_df（temp_df）
                        samp_i = df_i.sample(n=min(10, len(df_i)))  # 固定采样10个
                        
                        def smart_sample_j_from_val(remaining_j_set, df_j_val, target_n=10):
                            selected = []
                            
                            # 1. 优先从剩余样本选择
                            remaining_list = list(remaining_j_set)
                            priority_count = min(target_n, len(remaining_list))
                            if priority_count > 0:
                                selected.extend(random.sample(remaining_list, priority_count))
                            
                            # 2. 不足时从所有 df_j_val 样本补充
                            if len(selected) < target_n:
                                needed = target_n - len(selected)
                                available = set(df_j_val.index) - set(selected)
                                supplement_count = min(needed, len(available))
                                if supplement_count > 0:
                                    selected.extend(random.sample(list(available), supplement_count))
                            
                            return selected
                        
                        j_indices = smart_sample_j_from_val(remaining_j, df_j, target_n=10)
                        samp_j = df_j.loc[j_indices]
                    else:
                        # 正常模式：保持原来的采样逻辑
                        samp_i = df_i.sample(n=min(n, len(df_i)))

                        def smart_sample_j(remaining_j_set, df_j, target_n):
                            selected = []
                            
                            # 1. 优先从剩余样本选择
                            remaining_list = list(remaining_j_set)
                            priority_count = min(target_n, len(remaining_list))
                            if priority_count > 0:
                                selected.extend(random.sample(remaining_list, priority_count))
                            
                            # 2. 不足时从所有 df_j 样本补充
                            if len(selected) < target_n:
                                needed = target_n - len(selected)
                                available = set(df_j.index) - set(selected)
                                supplement_count = min(needed, len(available))
                                if supplement_count > 0:
                                    selected.extend(random.sample(list(available), supplement_count))
                            
                            return selected

                        j_indices = smart_sample_j(remaining_j, df_j, n)
                        samp_j = df_j.loc[j_indices]
                    
                    # 🚨 验证采样结果
                    if len(samp_i) == 0 or len(samp_j) == 0:
                        print(f"⚠️ Empty sampling results: samp_i={len(samp_i)}, samp_j={len(samp_j)}")
                        break

                    # 生成候选因子
                    new_concepts = self.call_llm_propose_cs_concepts(
                        label_i, label_j, samp_i, samp_j, accepted_concepts
                    )
                    print(f"  🤖 LLM generated {len(new_concepts)} concepts")
                    
                    for concept in new_concepts:
                        # 1. 验证在 label_i 上：不能出现 -1
                        try:
                            results_i = self.evaluate_concept_on_all_samples(concept, samp_i)
                           
                            valid_i = self.is_concept_valid(results_i)
                          
                            if not valid_i:
                                # 显示具体的评分分布
                                score_dist_i = {}
                                for score, _, _ in results_i:
                                    score_dist_i[score] = score_dist_i.get(score, 0) + 1
                                print(f"    📈 Score distribution on {label_i}: {score_dist_i}")
                                continue
                        except Exception as e:
                            print(f"⚠️ Error evaluating concept on df_i: {e}")
                            continue

                        # 2. 验证在 label_j 上：必须全部是 -1或者0
                        try:
                            results_j = self.evaluate_concept_on_all_samples(concept, samp_j)
                            print(f"    📊 Results on {label_j}: {len(results_j)} evaluations")
                            
                            valid_j = self.is_concept_valid(results_j, reject_positive_match=True)
                            print(f"    ✅ Valid on {label_j} (reject_positive): {valid_j}")
                            
                            if not valid_j:
                                # 显示具体的评分分布
                                score_dist_j = {}
                                for score, _, _ in results_j:
                                    score_dist_j[score] = score_dist_j.get(score, 0) + 1
                                print(f"    📈 Score distribution on {label_j}: {score_dist_j}")
                                continue

                        except Exception as e:
                            print(f"⚠️ Error evaluating concept on df_j: {e}")
                            continue

                        # ✅ 构造结构化因子
                        concept_structured = {
                            "name": concept["name"],
                            "description": concept.get("description", "").strip(),
                            "explanation": concept.get("explanation", ""),
                            "support_labels": [label_i],
                            "exclude_labels": [label_j],
                            "scores_on_i": results_i,
                            "scores_on_j": results_j
                        }

                        accepted_concepts.append(concept_structured)

                        # 移除被解释的 label_j 样本
                        # matched_j_ids = [sid for score, sid, _ in results_j if score == -1]
                        # remaining_j -= set(matched_j_ids)

                        # 首先尝试用显式 -1 标记移除
                        matched_j_ids = [sid for score, sid, _ in results_j if score == -1]
                        # 如果没有显式负样本，退化为把中性(0)也当作排斥（fallback），以免 remaining_j 无法收缩
                        if not matched_j_ids:
                            matched_j_ids = [sid for score, sid, _ in results_j if score == 0]
                        print(f"    🔁 Matched J ids to remove ({len(matched_j_ids)}): {matched_j_ids}")
                        remaining_j -= set(matched_j_ids)

                        if len(accepted_concepts) >= max_concepts or not remaining_j:
                            break

                # ✅ 保存本次 label_i__label_j 的结果
                # try:
                #     with open(save_path, "w") as f:
                #         json.dump(accepted_concepts, f, indent=2)
                #     structured_factors[save_key] = accepted_concepts
                #     print(f"✅ Saved {len(accepted_concepts)} concepts to: {save_path}")
                # except Exception as e:
                #     print(f"❌ Error saving to {save_path}: {e}")
                #     structured_factors[save_key] = accepted_concepts

                try:
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    temp_path = save_path + ".tmp"
                    with open(temp_path, "w", encoding='utf-8') as f:
                        json.dump(accepted_concepts, f, ensure_ascii=False, indent=2)
                    # verify and atomically replace
                    with open(temp_path, "r", encoding='utf-8') as f:
                        json.load(f)
                    os.replace(temp_path, save_path)
                    structured_factors[save_key] = accepted_concepts
                    print(f"✅ Saved {len(accepted_concepts)} concepts to: {save_path}")
                except Exception as e:
                    print(f"❌ Error saving to {save_path}: {e}")
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    structured_factors[save_key] = accepted_concepts

        return structured_factors
    
    def call_llm_propose_cs_concepts(
            self,
            label_i: str,
            label_j: str,
            samples_i,
            samples_j,
            existing_concepts=None
        ):
            """
            从 LLM 生成 Cs(i, j) 候选因子，用于支持 label_i 并排除 label_j。
            """

            existing = "\n".join([f"- {c['name']}" for c in existing_concepts]) if existing_concepts else "None"

            def format_samples(df, tag):
                return "\n".join(
                    [f"{tag} Sample {i+1}: {row['text'][:400]}" for i, (_, row) in enumerate(df.iterrows())]
                )

            examples_text = (
                f"### Examples from label {label_i}:\n{format_samples(samples_i, 'A')}\n\n"
                f"### Examples from label {label_j}:\n{format_samples(samples_j, 'B')}"
            )

            prompt = get_prompt_propose_cs_concepts(self.dataset_name, label_i, label_j, existing, examples_text)
            llm_response = self.call_llm(prompt)

            print(f"    🤖 LLM Response for {label_i} vs {label_j}:")
            print(f"    📝 Response length: {len(llm_response)} characters")
            print(f"    📝 First 200 chars: {llm_response[:200]}...")
            

            try:
                parsed = self.parse_deepseek_response(llm_response, label_i)
                print(f"    ✅ Parsed {len(parsed)} concepts from LLM response")

                for i, concept in enumerate(parsed):
                    print(f"      Concept {i+1}: {concept.get('name', 'No name')} - {concept.get('description', 'No desc')[:50]}...")

            except json.JSONDecodeError:
                print("❌ Failed to parse LLM response:")
                print(llm_response)
                return []
            return parsed
    
    def parse_scoring_response(self, llm_response):
        """
        专门用于解析评分响应的函数，保留 index, score, reason 字段
        """
        # Step 1: 提取 JSON 块
        json_match = re.search(r'```json\s*(\[[\s\S]*?\])\s*```', llm_response)
        if json_match:
            json_str = json_match.group(1)
        else:
            json_match = re.search(r'(\[[\s\S]*?\])', llm_response)
            if json_match:
                json_str = json_match.group(1)
            else:
                print("❌ No JSON array found in scoring response")
                return []
        
        # Step 2: 解析 JSON
        try:
            parsed = json.loads(json_str)
        except json.JSONDecodeError as e:
            print("❌ JSON parsing failed in scoring response:", e)
            print("Raw JSON:", json_str)
            return []
        
        # Step 3: 验证必要字段并返回原始结构
        valid_items = []
        for item in parsed:
            if isinstance(item, dict) and "index" in item and "score" in item:
                valid_items.append(item)
            else:
                print(f"⚠️ Invalid scoring item (missing index/score): {item}")
        
        return valid_items

  
    def is_concept_valid(self, results, reject_positive_match=False) -> bool:
        """
        检查一个概念是否有效。

        - 若包含 -1（相反的语义），则认为无效
        - 若设置 reject_positive_match=True（如用于 label_j 上验证 Cs），则大部分应该是非正面的
        """
        if reject_positive_match:
            # 🚨 修改：对于 label_j，不要求全部是 -1，而是要求：
            # 1. 没有强烈的正面支持（score == 1）
            # 2. 或者负面/中性占大多数
            
            positive_count = sum(1 for score, _, _ in results if score == 1)
            negative_count = sum(1 for score, _, _ in results if score == -1) 
            neutral_count = sum(1 for score, _, _ in results if score == 0)
            total = len(results)
            
            if total == 0:
                return False
                
            # 策略1：不允许有正面支持
            return positive_count == 0
            
            # # 策略2：正面支持不能超过 30%
            # positive_ratio = positive_count / total
            # return positive_ratio <= 0.3
            
            # 策略3：负面+中性 要占大多数
            # non_positive_ratio = (negative_count + neutral_count) / total
            # return non_positive_ratio >= 0.7


            
        else:
            # 对于 label_i，不允许有-1分，且至少有一个正面评分
            positive_count = 0
            for score, _, _ in results:
                if score == -1:
                    return False  # 发现负面评分，直接返回无效
                elif score == 1:
                    positive_count += 1
            return positive_count > 0

    
    def extract_cn_factors_from_samples(self, train_df, label_names, k=10):
        """
        对每个标签抽取多条样本，使用 LLM 提取代表性的 Cn 因子。
        输入: train_df 包含 'text', 'label'; label_names 是所有标签名。
        输出: {label: [factor_dict, ...], ...}
        """
        all_cn_factors = {}
        df = train_df.reset_index(drop=False).rename(columns={"index": "source_id"})

        for label in label_names:
            sub_df = df[df["label_text"] == label]
            sampled = sub_df.sample(n=min(k, len(sub_df)), random_state=42)

            samples = sampled["text"].tolist()
            sample_ids = sampled["source_id"].tolist()

            sample_block = "\n".join([f"Sample {i+1}: {text}" for i, text in enumerate(samples)])

            prompt = get_prompt_extract_cn_factors(self.dataset_name, label, samples, sample_block)

            llm_response = self.call_llm(prompt)
            parsed = self.parse_deepseek_response(llm_response, label=label)

            factors = []
            for item in parsed:
                source_idx = None
                for i, text in enumerate(samples):
                    if item["quote"] in text:
                        source_idx = sample_ids[i]
                        break
                factors.append({
                    "name": item["name"],
                    "description": item["description"],
                    "quote": [item["quote"]],
                    "label": [label],
                    "source_id": [source_idx] if source_idx is not None else []
                })

            all_cn_factors[label] = factors

        return all_cn_factors

    
    

    def get_supporting_samples(structured_factors, factor, df, k=3, fallback_label=None):
        """
        返回当前 factor 支持的样本文本。如果找不到，就 fallback 到当前标签下的随机样本。
        """
        scores = factor.get("scores", []) if factor else []
        pos_ids = [sid for score, sid, _ in scores if score == 1]

        if not pos_ids and fallback_label is not None:
            print(f"⚠️ No supporting scores found for factor '{factor.get('name', 'N/A')}', using fallback samples from label {fallback_label}")
            label_df = df[df["label"] == fallback_label]
            sample_rows = label_df.sample(n=min(k, len(label_df)))
            return "\n".join([f"[{r.name}] {r['text']}" for _, r in sample_rows.iterrows()])

        pos_ids = pos_ids[:k]
        examples = []
        for sid in pos_ids:
            try:
                row = df.loc[sid]
                examples.append(f"[{sid}] {row['text']}")
            except Exception:
                continue
        
        return "\n".join(examples) if examples else "No examples found."

    
    
    def select_best_description(
        self,
        factor,
        method="llm",
        val_df=None,
        model=None,
        k=5
    ):
        # 🚨 添加 val_df 类型检查
        candidates = factor.get("candidate_descriptions", [])
        if not candidates:
            print(f"⚠️ No candidate descriptions for factor: {factor.get('name', 'Unknown')}")
            return factor.get("description", factor.get("name", "unnamed_factor"))
        
        if val_df is None:
            return factor["candidate_descriptions"][0]
        
        # 安全获取标签
        label = (
            factor.get("support_labels", [None])[0]
            if "support_labels" in factor
            else factor.get("label", [None])[0]  # fallback to Cn
        )

        if label is None:
            print("⚠️ No label found in factor, using first candidate description")
            return factor["candidate_descriptions"][0]

        # 🚨 添加安全检查和类型验证
        try:
            label_samples = val_df[val_df["label_text"] == label]
        
            if len(label_samples) == 0:
                return factor["candidate_descriptions"][0]
            
            # 调整样本数量
            actual_k = min(k, len(label_samples))
            val_samples = label_samples.sample(n=actual_k, random_state=42)
            
        except Exception as e:
            return factor["candidate_descriptions"][0]

        if method == "llm":
            return self.select_with_llm(factor, val_samples)
        elif method == "embedding":
            return self.select_with_embedding(factor, val_samples, model)
        else:
            raise ValueError("Unsupported method")



        
    def select_with_embedding(self, factor, val_samples, model):
        """
        使用 embedding 相似度选择最佳描述，包括原始描述
        """
        candidates = factor.get("candidate_descriptions", [])
        original_description = factor.get("description", "")
        
        # 🚨 将原始描述加入候选
        all_candidates = [original_description] if original_description else []
        all_candidates.extend(candidates)
        
        if not all_candidates:
            return ""
        
        # 计算描述的 embeddings
        desc_embs = self.embedding_model.encode(all_candidates, normalize_embeddings=True)

        # 计算样本的 embeddings
        sample_texts = val_samples["text"].tolist()
        sample_embs = self.embedding_model.encode(sample_texts, normalize_embeddings=True)

        # 计算平均样本 embedding
        avg_sample_emb = sample_embs.mean(axis=0)

        # 计算每个描述与样本的相似度
        similarities = [desc_emb.dot(avg_sample_emb) for desc_emb in desc_embs]
        best_idx = int(np.argmax(similarities))
        
        # 🚨 记录选择的描述类型
        if best_idx == 0 and original_description:
            print(f"      ✅ Selected original description (similarity: {similarities[best_idx]:.4f})")
        else:
            print(f"      ✅ Selected candidate {best_idx} (similarity: {similarities[best_idx]:.4f})")
        
        return all_candidates[best_idx]



    def refine_until_converged(
        self,
        args,
        train_df,
        structured_factors,
        model,
        val_df=None,
        topk=2,
        max_rounds=3,
        select_method="llm",  # or "llm"
    ):
        """
        针对每个标签自动 refine Cn，直到 top-k 命中率为 100% 或达到最大迭代次数。
        每轮都会更新 Cn embedding，并调用指定策略选择最佳描述。
        """
        print("🔄 Refining Cn until convergence...")

        def embed_text(text):
            return self.embedding_model.encode(text, normalize_embeddings=True)
        
        all_labels = list(train_df["label_text"].unique())
        rounds = 0
        previous_total_errors = None 

        while rounds < max_rounds:
            rounds += 1
            print(f"\n🔄 === Round {rounds} ===")

            total_misclassified = 0
            round_had_updates = False

            for label in all_labels:
                print(f"\n🔄 Refining Cn for label: {label}")
                label_samples = train_df[train_df["label_text"] == label]

                if len(label_samples) == 0:
                    print(f"  ⚠️ No samples found for label '{label}', skipping refinement.")
                    continue

                # Step 1: 找出该 label 的 top-k 未命中样本
                misclassified = []
                current_factor_details = {}

                for i, row in train_df.iterrows():
                    if row["label_text"] != label:
                        continue

                    # topk_labels, _ = self.get_topk_candidate_labels(row["text"], structured_factors, model, topk, method=args.cn_embedding_method)
                    topk_labels, cn_scores, factor_details = self.get_topk_candidate_labels(
                                                                row["text"], 
                                                                structured_factors, 
                                                                model=model, 
                                                                k=topk, 
                                                                method=args.cn_embedding_method,
                                                                use_cs_scoring=False,
                                                                cs_method=args.score_method,
                                                                return_factor_details=True,
                                                                factor_embedding_method= args.factor_embedding_method# 🚨 启用因子详情
                                                            )#score is similarity
                    preds = [l for l, _ in topk_labels]

                    if label not in preds:
                        misclassified.append({
                            "text": row["text"],
                            "true_label": label,
                            "sample_index": i,
                            "predicted_label": preds[0] if preds else "N/A",
                            "predicted_factor": factor_details[preds[0]]if preds else "N/A",
                        })
                        print(f"predicted_factor: {factor_details[preds[0]]['best_cn_factor'] if preds else 'N/A'}")

                        # 保存当前样本的 factor_details，用于后续相似度阈值计算
                        current_factor_details[i] = factor_details

                if not misclassified:
                    print("✅ All samples correctly classified.")
                    continue

                total_misclassified += len(misclassified)
                print(f"  📊 Found {len(misclassified)} misclassified samples")


                # Step 2: 按因子分析错误样本
                factor_analysis = self.analyze_factors_with_errors(
                    label, structured_factors, misclassified, train_df
                )
                if not factor_analysis:
                    print(f"  ⚠️ No factors with errors found for label '{label}'")
                    continue

                # Step 3: 对每个有错误的因子进行 refinement
                updated_factors = []
                for factor_info in factor_analysis:
                    print(f"    🔧 Refining factor: {factor_info['factor_name']}")

                    refined_factor = self.refine_factor_description(
                        label=label,
                        factor_name=factor_info['factor_name'],
                        original_factor=factor_info['original_factor'],
                        misclassified_samples=factor_info['misclassified_samples'],
                        correct_samples=factor_info['correct_samples']
                    )
                    
                    if refined_factor:
                        updated_factors.append((refined_factor, factor_info))
                    

                # Step 4: 使用新的相似度阈值策略选择最佳描述
                for refined_factor, factor_info in updated_factors:
                    if "candidate_descriptions" in refined_factor:
                        try:
                            # 获取相似度阈值
                            similarity_threshold = self.get_similarity_threshold_for_factor(
                                refined_factor, misclassified, current_factor_details
                            )
                            
                            # 使用新的选择策略
                            best_description = self.select_best_description_with_threshold(
                                factor=refined_factor,
                                misclassified_samples=factor_info['misclassified_samples'],
                                correct_samples=factor_info['correct_samples'],
                                similarity_threshold=similarity_threshold,
                                model=model,
                                factor_embedding_method=args.factor_embedding_method
                            )
                            
                            refined_factor["description"] = best_description
                            del refined_factor["candidate_descriptions"]
                            print(f"      ✅ Updated description for {refined_factor['name']} with threshold {similarity_threshold:.4f}")
                            round_had_updates = True
                            
                        except Exception as e:
                            print(f"      ⚠️ Error selecting description for {refined_factor['name']}: {e}")
                            refined_factor["description"] = refined_factor["candidate_descriptions"][0] if refined_factor["candidate_descriptions"] else ""
                            if "candidate_descriptions" in refined_factor:
                                del refined_factor["candidate_descriptions"]
                # Step 5: 更新该标签的因子到 structured_factors

                if updated_factors:
                    for refined_factor, factor_info in updated_factors:
                        factor_name = refined_factor["name"]
                        for i, existing_factor in enumerate(structured_factors[label]["Cn"]):
                            if existing_factor["name"] == factor_name:
                                structured_factors[label]["Cn"][i] = refined_factor
                                break

                    # 重建该标签的 embedding
                    try:
                        full_desc = " ".join(f["description"] for f in structured_factors[label]["Cn"])
                        cn_embedding = embed_text(full_desc)
                        structured_factors[label]["cn_embedding"] = cn_embedding
                        print(f"    ✅ Updated embedding for label {label}")
                    except Exception as e:
                        print(f"    ⚠️ Error creating embedding for label {label}: {e}")

            # 🚨 关键修复：所有标签处理完后，重新计算整体错误数量
            print(f"\n📊 === Round {rounds} - Final Convergence Check ===")
            total_misclassified_after_update = 0
            label_error_details = {}  # 🚨 新增：记录每个标签的错误详情
            
            for label in all_labels:
                label_errors = 0
                for i, row in train_df.iterrows():
                    if row["label_text"] != label:
                        continue

                    topk_labels, _, _ = self.get_topk_candidate_labels(
                        row["text"], 
                        structured_factors, 
                        model=model, 
                        k=topk, 
                        method=args.cn_embedding_method,
                        use_cs_scoring=False,
                        return_factor_details=True,
                        factor_embedding_method=args.factor_embedding_method
                    )
                    
                    preds = [l for l, _ in topk_labels]
                    if label not in preds:
                        label_errors += 1
                        total_misclassified_after_update += 1

                label_error_details[label] = label_errors
                if label_errors > 0:
                    print(f"  📉 Label '{label}': {label_errors} remaining errors")
            
            print(f"📊 Total misclassified after round {rounds}: {total_misclassified_after_update}")

            if previous_total_errors is not None:
                error_change = total_misclassified_after_update - previous_total_errors
                if error_change < 0:
                    print(f"📈 ✅ Improvement: {abs(error_change)} fewer errors than round {rounds-1}")
                elif error_change > 0:
                    print(f"📈 ⚠️ Regression: {error_change} more errors than round {rounds-1}")
                else:
                    print(f"📈 ➡️ No change: same as round {rounds-1}")
                    
                # 🚨 新增：显示详细的标签级别变化（可选）
                print("🔍 === Per-Label Error Changes ===")
                for label in all_labels:
                    current_errors = label_error_details[label]
                    if label in getattr(self, '_previous_label_errors', {}):
                        prev_errors = self._previous_label_errors[label]
                        change = current_errors - prev_errors
                        if change != 0:
                            change_symbol = "📉" if change < 0 else "📈"
                            change_text = f"{abs(change)} {'fewer' if change < 0 else 'more'}"
                            print(f"  {change_symbol} {label}: {current_errors} ({change_text} than last round)")
            else:
                print("📈 ℹ️ First round - no comparison available")
            
            print(f"🔄 Had factor updates: {'Yes' if round_had_updates else 'No'}")

             # 🚨 新增：保存当前轮的错误数量，供下一轮比较
            previous_total_errors = total_misclassified_after_update
            self._previous_label_errors = label_error_details.copy()  # 保存详细的标签错误信息

            # 🎯 基于更新后的结果进行收敛判断
            if total_misclassified_after_update == 0:
                print("🎉 ✅ Convergence achieved: All samples correctly classified!")
                break
            elif not round_had_updates:
                print("⏸️ No factor updates in this round, stopping early.")
                break

        # # 🎯 基于更新后的结果进行收敛判断
        # if total_misclassified_after_update == 0:
        #     print("🎉 ✅ Convergence achieved: All samples correctly classified!")
        #     break
        # elif not round_had_updates:
        #     print("⏸️ No factor updates in this round, stopping early.")
        #     break

        else:
            print(f"  ⚠️ Max rounds reached for {label}")
         # 🚨 新增：最终总结
        if hasattr(self, '_previous_label_errors'):
            delattr(self, '_previous_label_errors')  # 清理临时变量


        return structured_factors
    
    def get_similarity_threshold_for_factor(self, factor, misclassified_samples, current_factor_details):
        """
        从错误样本中提取相似度阈值
        
        Args:
            factor: 当前要更新的因子
            misclassified_samples: 错误样本列表
            current_factor_details: 每个样本的 factor_details
        
        Returns:
            float: 相似度阈值
        """
        factor_name = factor["name"]
        thresholds = []
        
        for error_sample in misclassified_samples:
            sample_index = error_sample["sample_index"]
            predicted_factor = error_sample.get("predicted_factor", {})
            
            # 获取预测因子的 cn_similarity
            cn_similarity = predicted_factor.get("cn_similarity", 0.0)
            if cn_similarity > 0:
                thresholds.append(cn_similarity)
        
        if thresholds:
            # 使用平均值作为阈值
            threshold = sum(thresholds) / len(thresholds)
            print(f"      📊 Similarity threshold for factor '{factor_name}': {threshold:.4f} (from {len(thresholds)} samples)")
            return threshold
        else:
            # 默认阈值
            default_threshold = 0.5
            print(f"      ⚠️ No valid thresholds found for factor '{factor_name}', using default: {default_threshold}")
            return default_threshold
        
    def select_best_description_with_threshold(
        self, 
        factor, 
        misclassified_samples, 
        correct_samples, 
        similarity_threshold, 
        model, 
        factor_embedding_method="desc_only"
    ):
        """
        使用相似度阈值策略选择最佳候选描述
        
        Args:
            factor: 包含候选描述的因子
            misclassified_samples: 误分类样本文本列表
            correct_samples: 正确样本文本列表
            similarity_threshold: 相似度阈值
            model: embedding 模型
            factor_embedding_method: 因子 embedding 方法 ("desc_only", "nameNdesc")
        
        Returns:
            str: 选中的最佳描述
        """
        candidates = factor.get("candidate_descriptions", [])
        original_description = factor.get("description", "")
        
        all_candidates = []
        if original_description:
            all_candidates.append(original_description)
        all_candidates.extend(candidates)
        
        if not all_candidates:
            print(f"      ⚠️ No descriptions available for factor '{factor.get('name', 'Unknown')}'")
            return ""
        
        factor_name = factor["name"]
        all_sample_texts = misclassified_samples + correct_samples
        
        if not all_sample_texts:
            print(f"      ⚠️ No samples provided for factor '{factor_name}', using first candidate")
            return candidates[0]
        
        # 编码所有样本文本
        sample_embeddings = model.encode(all_sample_texts, convert_to_numpy=True)
        
        # 分析每个候选描述
        candidate_results = []
        
        for i, candidate_desc in enumerate(candidates):
            # 编码候选描述
            desc_embedding = model.encode([candidate_desc], convert_to_numpy=True)
            
            # 计算与所有样本的相似度
            similarities = cosine_similarity(desc_embedding, sample_embeddings)[0]
            
            # 计算满足阈值的样本数量
            above_threshold_count = sum(1 for sim in similarities if sim >= similarity_threshold)
            
            # 计算误分类样本中满足阈值的数量
            misclassified_above_threshold = sum(
                1 for j, sim in enumerate(similarities[:len(misclassified_samples)]) 
                if sim >= similarity_threshold
            )
            
            # 计算总相似度分数
            total_similarity_score = sum(similarities)
            
            # 🚨 标记是否为原始描述
            is_original = (i == 0 and original_description)
            description_type = "Original" if is_original else f"Candidate {i if not original_description else i}"
            
                
            candidate_results.append({
                "index": i,
                "description": candidate_desc,
                "above_threshold_count": above_threshold_count,
                "misclassified_above_threshold": misclassified_above_threshold,
                "total_similarity_score": total_similarity_score,
                "average_similarity": total_similarity_score / len(similarities),
                "similarities": similarities.tolist(),
                "is_original": is_original,
                "description_type": description_type
            })
            
            print(f"        Candidate {i+1}: {above_threshold_count}/{len(all_sample_texts)} above threshold, "
                f"misclassified: {misclassified_above_threshold}/{len(misclassified_samples)}, "
                f"avg_sim: {total_similarity_score/len(similarities):.4f}")
        
        # 🚨 选择策略：
        # 1. 优先选择所有样本都满足阈值的候选
        # 2. 如果没有，选择误分类样本满足阈值数量最少的
        # 3. 在满足上述条件的候选中，选择总相似度分数最高的
        
        # 找出所有样本都满足阈值的候选
        perfect_candidates = [
            result for result in candidate_results 
            if result["above_threshold_count"] == len(all_sample_texts)
        ]
        
        if perfect_candidates:
            # 选择总相似度分数最高的
            best_candidate = max(perfect_candidates, key=lambda x: x["total_similarity_score"])
            print(f"      ✅ Found perfect candidate {best_candidate['index']+1} with total_score: {best_candidate['total_similarity_score']:.4f}")
            return best_candidate["description"]
        
        else:
            # 没有完美候选，选择误分类样本满足阈值数量最少的
            min_misclassified_above = min(
                result["misclassified_above_threshold"] for result in candidate_results
            )
            
            minimal_misclassified_candidates = [
                result for result in candidate_results 
                if result["misclassified_above_threshold"] == min_misclassified_above
            ]
            
            # 在这些候选中选择总相似度分数最高的
            best_candidate = max(minimal_misclassified_candidates, key=lambda x: x["total_similarity_score"])
            
            print(f"      📉 Selected candidate {best_candidate['index']+1} with min_misclassified: {min_misclassified_above}, "
                f"total_score: {best_candidate['total_similarity_score']:.4f}")
            
            return best_candidate["description"]
    
    def analyze_factors_with_errors(self, label, structured_factors, misclassified, train_df):
        """
        分析每个因子的错误样本和正确样本
        
        Returns:
            List[Dict]: 每个元素包含因子信息和其对应的错误/正确样本
        """
        if label not in structured_factors or "Cn" not in structured_factors[label]:
            return []

        cn_factors = structured_factors[label]["Cn"]
        factor_analysis = []

        # 提取所有错误样本的索引
        misclassified_indices = {sample["sample_index"] for sample in misclassified}
        
        for factor in cn_factors:
            factor_name = factor["name"]
            
            # 获取该因子评分为1的样本索引
            positive_samples = set()
            scores = factor.get("scores", [])
            for score, sample_id, reason in scores:
                if score == 1:
                    positive_samples.add(sample_id)
            
            if not positive_samples:
                continue  # 跳过没有正面样本的因子
            
            # 分离错误样本和正确样本
            factor_misclassified = positive_samples & misclassified_indices
            factor_correct = positive_samples - misclassified_indices
            
            if not factor_misclassified:
                continue  # 跳过没有错误样本的因子
                
            print(f"    📈 Factor '{factor_name}': {len(factor_misclassified)} errors, {len(factor_correct)} correct")
            
            # 获取样本文本
            misclassified_texts = []
            correct_texts = []
            
            try:
                if factor_misclassified:
                    misclassified_samples_df = train_df.loc[list(factor_misclassified)]
                    misclassified_texts = misclassified_samples_df["text"].tolist()
                
                if factor_correct:
                    correct_samples_df = train_df.loc[list(factor_correct)]
                    correct_texts = correct_samples_df["text"].tolist()
            except Exception as e:
                print(f"      ⚠️ Error accessing samples for factor {factor_name}: {e}")
                continue
            
            factor_analysis.append({
                "factor_name": factor_name,
                "original_factor": factor.copy(),
                "misclassified_samples": misclassified_texts,
                "correct_samples": correct_texts,
                "misclassified_indices": factor_misclassified,
                "correct_indices": factor_correct
            })
        
        return factor_analysis
    
    def refine_factor_description(self, label, factor_name, original_factor, misclassified_samples, correct_samples):
        """
        针对单个因子进行描述 refinement
        
        Args:
            label: 标签名
            factor_name: 因子名
            original_factor: 原始因子信息
            misclassified_samples: 被误分类的样本文本列表
            correct_samples: 正确分类的样本文本列表
        
        Returns:
            Dict: 更新后的因子信息（包含 candidate_descriptions）
        """
        if not misclassified_samples:
            return None
        
        # 构建样本展示
        misclassified_block = "\n".join([
            f"[Error {i+1}] {text[:300]}..." if len(text) > 300 else f"[Error {i+1}] {text}"
            for i, text in enumerate(misclassified_samples[:3])  # 最多显示3个错误样本
        ])
        
        correct_block = "\n".join([
            f"[Correct {i+1}] {text[:300]}..." if len(text) > 300 else f"[Correct {i+1}] {text}"
            for i, text in enumerate(correct_samples[:3])  # 最多显示3个正确样本
        ])
        
        original_description = original_factor.get("description", "")
        
        prompt = get_prompt_refine_cn_concept(
            dataset_name=self.dataset_name,
            label=label,
            factor_name=factor_name,
            original_description=original_description,
            misclassified_block=misclassified_block,
            correct_block=correct_block
        )

        try:
            llm_response = self.call_llm(prompt)
            
            # 解析 JSON 响应
            json_match = re.search(r'```json\s*(\{[\s\S]*?\})\s*```', llm_response)
            if json_match:
                json_str = json_match.group(1)
            else:
                json_match = re.search(r'(\{[\s\S]*?\})', llm_response)
                if json_match:
                    json_str = json_match.group(1)
                else:
                    print(f"❌ No valid JSON found for factor {factor_name}")
                    return None

            parsed = json.loads(json_str)
            candidates = parsed.get("candidate_descriptions", [])
            
            if not candidates:
                print(f"❌ No candidate descriptions found for factor {factor_name}")
                return None
            
            # 构建更新后的因子
            updated_factor = original_factor.copy()
            updated_factor["candidate_descriptions"] = candidates
            
            print(f"      ✅ Generated {len(candidates)} candidate descriptions for {factor_name}")
            return updated_factor
            
        except Exception as e:
            print(f"❌ Error refining factor {factor_name}: {e}")
            return None
    
    def find_all_factors_by_sample(self, structured_factors, label, sample_index, score=1):
        """
        查找所有对特定样本评分为指定值的因子
        """
        if label not in structured_factors or "Cn" not in structured_factors[label]:
            return []
        
        cn_factors = structured_factors[label]["Cn"]
        matching_factors = []
        
        for factor in cn_factors:
            scores = factor.get("scores", [])
            
            for factor_score, sample_id, reason in scores:
                if factor_score == score and sample_id == sample_index:
                    matching_factors.append(factor)
                    break  # 避免同一个因子被添加多次
        
        return matching_factors


    def refine_until_converged_for_cs(
        self,
        args,
        train_df,
        structured_factors,
        model,
        val_df=None,
        topk=3,
        max_rounds=3,
        num_ref_samples=3,
        select_method="llm",
    ):
        """
        对每个标签对 (i, j)，根据误分类 (i → j) 进行 Cs(i, j) 和 Cs(j, i) 的双向 refine
        """

        def embed_text(text):
            return model.encode(text, normalize_embeddings=True)

        label_set = list(train_df["label_text"].unique())

        for label_i in label_set:
            print(f"\n🔄 Refining Cs for label: {label_i} ...")
            rounds = 0

            while rounds < max_rounds:
                rounds += 1
                print(f"  Round {rounds}...")

                for label_j in label_set:
                    if label_i == label_j:
                        continue

                    # 找出真实是 i，被误判为 j 的样本
                    error_pairs = []
                    for i, row in train_df.iterrows():
                        if row["label_text"] != label_i:
                            continue

                        topk_labels, _, factor_details = self.get_topk_candidate_labels(
                            row["text"],
                            structured_factors,
                            model,
                            topk,
                            method=args.cn_embedding_method,
                            use_cs_scoring=True,
                            cs_method=args.score_method,
                            return_factor_details=True,
                            factor_embedding_method=args.factor_embedding_method
                        )

                        predicted_label = topk_labels[0][0] if topk_labels else None

                        if predicted_label == label_j:
                            # 🚨 使用你的 find_best_cs_factors 逻辑
                            result = self.find_best_cs_factors(
                                text=row["text"],
                                label_i=label_i, 
                                label_j=predicted_label,
                                structured_factors=structured_factors,
                                model=model
                            )
                            cs_ij_factor = result["cs_ij"]["factor"] if result["cs_ij"] else {}
                            cs_ji_factor = result["cs_ji"]["factor"] if result["cs_ji"] else {}

                            error_pairs.append({
                                "text": row["text"],
                                "true_label": label_i,
                                "predicted_label": label_j,
                                "cs_ij": cs_ij_factor,
                                "cs_ji": cs_ji_factor
                            })

                    if not error_pairs:
                        continue

                    print(f"    🔍 Found {len(error_pairs)} samples misclassified as {label_j}")

                    # 抽取支持样本
                    ref_samples_i = train_df[train_df["label_text"] == label_i].sample(
                        n=min(num_ref_samples, len(train_df))
                    )
                    ref_samples_j = train_df[train_df["label_text"] == label_j].sample(
                        n=min(num_ref_samples, len(train_df))
                    )

                    # 提取已有 Cs(i,j)
                    # existing_cs = structured_factors[label_i]["Cs"] + structured_factors[label_j]["Cs"]
                    
                    updated_ij, updated_ji = self.refine_cs_for_label_pair(
                        label_i=label_i,
                        label_j=label_j,
                        error_samples=error_pairs,
                        ref_samples_i=ref_samples_i,
                        ref_samples_j=ref_samples_j,
                        structured_factors=structured_factors
                    )

                    # 🎯 筛选最佳描述
                    for f in updated_ij + updated_ji:
                        if "candidate_descriptions" in f:
                            try:
                                f["description"] = self.select_best_description(
                                    f,
                                    method=select_method,
                                    val_df=val_df,
                                    model=model,
                                    k=5
                                )
                            except Exception as e:
                                print(f"      ⚠️ Error selecting description for {f['name']}: {e}")
                                f["description"] = f["candidate_descriptions"][0] if f["candidate_descriptions"] else ""
                            del f["candidate_descriptions"]

                    # 🧩 合并更新 Cs(i,j)
                    structured_factors[label_i]["Cs"] = [
                        f for f in structured_factors[label_i]["Cs"]
                        if f["exclude_labels"] != [label_j]
                    ] + updated_ij

                    # 🧩 合并更新 Cs(j,i)
                    structured_factors[label_j]["Cs"] = [
                        f for f in structured_factors[label_j]["Cs"]
                        if f["exclude_labels"] != [label_i]
                    ] + updated_ji

            else:
                print(f"  ⚠️ Max rounds reached for {label_i} (Cs refine)")

        return structured_factors
    
    def find_best_cs_factors(self, text, label_i, label_j, structured_factors, model):
        """
        找到文本与 Cs(i,j) 和 Cs(j,i) 中相似度最高的因子
        
        Returns:
            dict: {
                "cs_ij": {"factor": {...}, "similarity": 0.xx},
                "cs_ji": {"factor": {...}, "similarity": 0.xx}
            }
        """
        text_emb = model.encode([text], convert_to_numpy=True)
        
        # 获取 Cs(i,j) - 支持 i 排斥 j 的因子
        cs_ij = [f for f in structured_factors[label_i]["Cs"] if label_j in f["exclude_labels"]]
        
        # 获取 Cs(j,i) - 支持 j 排斥 i 的因子
        cs_ji = [f for f in structured_factors[label_j]["Cs"] if label_i in f["exclude_labels"]]
        
        # 找最佳匹配
        sim_ij, best_ij = self.get_similarity_to_factors_with_details(text_emb, cs_ij, model, strategy="max")
        sim_ji, best_ji = self.get_similarity_to_factors_with_details(text_emb, cs_ji, model, strategy="max")
        
        return {
            "cs_ij": {"factor": best_ij, "similarity": sim_ij} if best_ij else None,
            "cs_ji": {"factor": best_ji, "similarity": sim_ji} if best_ji else None,
            "net_score": sim_ij - sim_ji  # 净支持度
        }

    
    def refine_cs_for_label_pair(
        self,
        label_i,
        label_j,
        error_samples,
        ref_samples_i,
        ref_samples_j,
        structured_factors,
        val_df=None,
        top_k_examples=3
    ):
        """
        使用 LLM 分析 label_i ➝ label_j 的误判样本，根据支持/排斥因子进行改写或扩充 Cs(i, j)。
        """
        existing_cs_ij = [f for f in structured_factors[label_i]["Cs"] if f["exclude_labels"] == [label_j]]
        existing_cs_ji = [f for f in structured_factors[label_j]["Cs"] if f["exclude_labels"] == [label_i]]

        updated_ij = existing_cs_ij.copy()
        updated_ji = existing_cs_ji.copy()

        ref_block_i = "\n".join([
            f"- Label {label_i} Example: \"{row['text']}\"" for _, row in ref_samples_i.iterrows()
        ])
        ref_block_j = "\n".join([
            f"- Label {label_j} Example: \"{row['text']}\"" for _, row in ref_samples_j.iterrows()
        ])

        for idx, err in enumerate(error_samples):
            cs_ij = err.get("cs_ij", {})
            cs_ji = err.get("cs_ji", {})
            cs_ij_name = err.get("cs_ij", {}).get("factor", {}).get("name", "N/A")
            cs_ji_name = err.get("cs_ji", {}).get("factor", {}).get("name", "N/A")
            cs_ij_desc = err.get("cs_ij", {}).get("factor", {}).get("description", "N/A")
            cs_ji_desc = err.get("cs_ji", {}).get("factor", {}).get("description", "N/A")
        
            # 示例文本
            error_text = err["text"]

            # 查找支持因子正向样本（score=1）
            if cs_ij_name:
                support_examples = [
                    sid for score, sid, _ in cs_ij.get("scores", []) if score == 1
                ]
                if val_df is not None:
                    support_sample_texts = val_df[val_df.index.isin(support_examples)]["text"].tolist()[:top_k_examples]
                else:
                    support_sample_texts = []
            else:
                support_sample_texts = []

            # 查找排斥因子反向样本（score=1）
            if cs_ji_name:
                exclude_examples = [
                    sid for score, sid, _ in cs_ji.get("scores", []) if score == 1
                ]
                if val_df is not None:
                    exclude_sample_texts = val_df[val_df.index.isin(exclude_examples)]["text"].tolist()[:top_k_examples]
                else:
                    exclude_sample_texts = []
            else:
                exclude_sample_texts = []

            prompt = get_prompt_refine_cs_concepts(
                dataset_name=self.dataset_name,
                label_i=label_i,
                label_j=label_j,
                cs_ij_name=cs_ij_name,
                cs_ij_desc=cs_ij_desc,
                cs_ji_name=cs_ji_name,
                cs_ji_desc=cs_ji_desc,
                error_text=error_text,
                support_sample_texts=support_sample_texts,
                exclude_sample_texts=exclude_sample_texts,
                ref_block_i=ref_block_i,
                ref_block_j=ref_block_j
            )
            # 调用 LLM
            llm_response = self.call_llm(prompt)

            # 解析 JSON 响应
            try:
                json_match = re.search(r'```json\s*(\[[\s\S]*?\])\s*```', llm_response)
                if json_match:
                    json_str = json_match.group(1)
                else:
                    json_match = re.search(r'(\[[\s\S]*?\])', llm_response)
                    if json_match:
                        json_str = json_match.group(1)
                    else:
                        print(f"❌ No valid JSON in sample #{idx}")
                        continue

                parsed = json.loads(json_str)

                for item in parsed:
                    name = item.get("name", "")
                    candidates = item.get("candidates", [])
                    if not name or not candidates:
                        continue

                    # 更新对应方向
                    if name == cs_ij_name:
                        for f in updated_ij:
                            if f["name"] == name:
                                f["candidate_descriptions"] = candidates
                                print(f"  🔁 Revised Cs({label_i},{label_j}): {name}")
                                break
                    elif name == cs_ji_name:
                        for f in updated_ji:
                            if f["name"] == name:
                                f["candidate_descriptions"] = candidates
                                print(f"  🔁 Revised Cs({label_j},{label_i}): {name}")
                                break

            except Exception as e:
                print(f"❌ Error parsing LLM response for Cs refine: {e}")

        return updated_ij, updated_ji


        


    
    def extract_initial_factors_incremental(self, train_df, label_names, existing_factors, processed_samples):
        """
        增量提取初始因子，跳过已处理的样本
        """
        new_factors = []
        new_processed = set()
        
        for label in label_names:
            samples = train_df[train_df["label_text"] == label]
            print(f"Processing label: {label}")
            
            for idx, row in samples.iterrows():
                # 创建样本唯一标识符
                sample_id = f"{label}_{idx}_{hash(row['text'][:50])}"
                
                if sample_id in processed_samples:
                    continue  # 跳过已处理的样本
                    
                try:
                    print(f"  Processing sample {idx}")
                    result = self.call_llm_extract_factors(row["text"], label)
                    
                    for f in result:
                        if "name" in f and "quote" in f:
                            new_factors.append({
                                "name": f["name"],
                                "quote": f["quote"],
                                "label": label,
                                "source_id": row.get("id", idx)
                            })
                    
                    new_processed.add(sample_id)
                    
                    # 每处理10个样本就保存一次（可选的中间保存）
                    if len(new_processed) % 10 == 0:
                        print(f"    Intermediate save: {len(new_processed)} samples processed")
                        temp_factors = existing_factors + new_factors
                        temp_processed = processed_samples | new_processed
                        save_object(temp_factors, "initial_factors_temp", self.checkpoint_dir)
                        save_object(list(temp_processed), "processed_samples_temp", self.checkpoint_dir)
                        
                except Exception as e:
                    print(f"    ❌ Error processing sample {idx}: {e}")
                    continue
        
        return new_factors, new_processed
    
    def cluster_and_merge_factors(self, factor_pool):
        """
        对每个 label 内部的因子，基于 quote 语义聚类，用 LLM 判断是否要合并
        返回结构化的 merged_factors：List[Dict]
        """

        merged_factors = []

        # Step 1: 按 label 分组
        grouped = self.group_factors_by_label(factor_pool)
        print("finished the grouping")

        # Step 2: 对每个 label 做聚类 + 合并判断
        for label, factors in grouped.items():
            print(f"Clustering and merging factors for label: {label} (num factors: {len(factors)})")
             # Step 2a: 语义聚类
            clusters = self.cluster_factors_by_embedding(factors)
            for cluster in clusters:
                merged = self.call_llm_merge_factors(cluster, label)
                merged_factors.extend(merged)
                print(f"  Merged cluster {cluster['cluster_id']} into {len(merged)} factors.")

        return merged_factors


    def categorize_cn_cs(self, train_df, all_labels, merged_factors):
        """
        结合 embedding 相似度 + LLM 对比推理，构建每个标签的 Cn 和 Cs。
        Cs 的构建对每个 (label, exclude_label) 调用一次 LLM。
        """
        structured = {}
        for label in all_labels:
            print(f"🔍 Building Cn / Cs for label: {label}")

            # Step 1: 获取当前标签的 Cn（根据样本匹配因子）
            cn_factors = self.find_topk_closest_factors(label, merged_factors, train_df, self.embedding_model, k=3)

            # Step 2: 初始化 Cs
            cs_factors = []

            # Step 3: 针对每个其他标签，调用 LLM 获取排斥因子
            for exclude_label in all_labels:
                if exclude_label == label:
                    continue
                cs_factors.extend(
                    self.call_llm_find_cs(
                        label=label,
                        cn_factors=cn_factors,
                        merged_factors=merged_factors,
                        train_df=train_df,
                        num_ref_samples=3,
                        exclude_label=exclude_label  # 现在明确传入
                    )
                )

            structured[label] = {
                "Cn": cn_factors,
                "Cs": cs_factors
            }

        return structured
    def categorize_cn_cs_incremental(self, train_df, remaining_labels, merged_factors, existing_structured, cn_k = 5):
        """
        增量构建结构化因子，只处理剩余的标签
        """
        new_structured = {}
        
        for label in remaining_labels:
            print(f"  Building Cn/Cs for label: {label}")
            
            try:
                # 构建 Cn 因子
                cn_factors = self.find_topk_closest_factors(
                    label, merged_factors, train_df, self.embedding_model, cn_k
                )
                
                # 构建 Cs 因子
                cs_factors = []
                for exclude_label in self.labels:
                    if exclude_label == label:
                        continue
                    cs_factors.extend(
                        self.call_llm_find_cs(
                            label=label,
                            cn_factors=cn_factors,
                            merged_factors=merged_factors,
                            train_df=train_df,
                            num_ref_samples=5,
                            exclude_label=exclude_label
                        )
                    )
                
                new_structured[label] = {
                    "Cn": cn_factors,
                    "Cs": cs_factors
                }
                
                # 每处理一个标签就保存一次
                temp_structured = {**existing_structured, **new_structured}
                save_object(temp_structured, "structured_factors_temp", self.checkpoint_dir)
                
                print(f"    ✅ Completed: Cn={len(cn_factors)}, Cs={len(cs_factors)}")
                
            except Exception as e:
                print(f"    ❌ Error processing label {label}: {e}")
                continue
        
        return new_structured
    
    def evaluate(self, data, args=None, is_train=False):
        """
        Evaluate the factor-based method on test data using trained structured factors.
        
        Args:
            data (pd.DataFrame): DataFrame containing 'text' and 'label_text' columns
            args: Arguments containing evaluation configuration
            
        Returns:
            pd.DataFrame: DataFrame with additional 'prediction' column and evaluation results
        """
        if not hasattr(self, 'structured_factors') or not self.structured_factors:
            raise ValueError("Model must be trained first. Call train() before evaluate().")
        
        if "text" not in data.columns or "label_text" not in data.columns:
            raise ValueError("DataFrame must contain 'text' and 'label_text' columns.")
        
        # Set default parameters
        method = args.score_method
        topk = args.eval_topk
        cn_weight = args.cn_weight
        cs_weight = args.cs_weight
        cn_embedding_method = args.cn_embedding_method  # 🚨 添加 cn_embedding_method
        
        model = self.embedding_model
        predictions = []
        logs = []
        
        # 🚨 动态生成 topk 统计字典
        topk_stats = {
            "total": 0,
            "topk_correct": 0  # 保留原有的 topk_correct
        }
        
        # 动态添加 top1 到 topk 的统计
        for i in range(1, topk + 1):
            topk_stats[f"top{i}_correct"] = 0
        
        print(f"🔍 Evaluating with method='{method}', topk={topk}, cn_weight={cn_weight}, cs_weight={cs_weight}, cn_embedding_method='{cn_embedding_method}'")

        model.to("cuda")

        structured_factors_with_embedding = self.structured_factors.copy()
        # 预计算所有因子的嵌入
        for label in structured_factors_with_embedding:
            for factor_type in ["Cn", "Cs"]:
                for factor in structured_factors_with_embedding[label].get(factor_type, []):
                    factor_text = self.get_factor_embedding_text(factor, args.factor_embedding_method)
                    if "embedding" not in factor:
                        factor["embedding"] = model.encode([factor_text], convert_to_numpy=True)
        
        for idx, row in data.iterrows():
            text = row["text"]
            true_label = row["label_text"]

            text_embedding = model.encode([text], convert_to_numpy=True)

            # print(text_embedding.shape)

            
            # Step 1: Get top-k candidate labels using Cn similarity
            # 🚨 修复：传递 cn_embedding_method 参数
            topk_labels, cn_sim_dict = self.get_topk_candidate_labels(
                text_embedding, structured_factors_with_embedding, model=model, k=topk, 
                method=cn_embedding_method, factor_embedding_method =args.factor_embedding_method  # 🚨 使用动态的 cn_embedding_method
            )
            candidate_labels = [label for label, _ in topk_labels]
            
            # Step 2: 🚨 动态更新候选覆盖统计
            topk_stats["total"] += 1
            
            # 检查 true_label 在 top-i 中的位置
            for i in range(1, min(topk + 1, len(topk_labels) + 1)):
                top_i_labels = [label for label, _ in topk_labels[:i]]
                if true_label in top_i_labels:
                    topk_stats[f"top{i}_correct"] += 1
            
            # 检查是否在完整的候选列表中
            if true_label in candidate_labels:
                topk_stats["topk_correct"] += 1
            
            # Step 3: Score candidates using Cs-based reasoning
            cs_score_dict = self.score_with_cs(
                text_embedding, candidate_labels, structured_factors_with_embedding, model=model, method=method
            )
            
            # Step 4: Combine Cn and Cs scores
            final_scores = {}
            for label in candidate_labels:
                cn_score = cn_sim_dict.get(label, 0.0)
                cs_score = cs_score_dict.get(label, 0.0)
                final_scores[label] = cn_weight * cn_score + cs_weight * cs_score
            
            # Step 5: Make prediction
            predicted = max(final_scores, key=final_scores.get) if final_scores else candidate_labels[0]
            predictions.append(predicted)
            
            # Step 6: Log detailed results
            is_correct = predicted == true_label
            logs.append({
                "text": text,
                "true_label": true_label,
                "predicted": predicted,
                "is_correct": is_correct,
                "topk_candidates": candidate_labels,
                "topk_scores": [(label, round(score, 4)) for label, score in topk_labels],
                "true_in_candidates": true_label in candidate_labels,
                "cn_scores": {l: round(cn_sim_dict.get(l, 0.0), 4) for l in candidate_labels},
                "cs_scores": {l: round(cs_score_dict.get(l, 0.0), 4) for l in candidate_labels},
                "final_scores": {l: round(final_scores.get(l, 0.0), 4) for l in candidate_labels}
            })
            
            # Progress indicator
            if idx % 50 == 0:
                candidate_hit = "✅" if true_label in candidate_labels else "❌"
                print(f"[{idx+1}] True: {true_label} | Pred: {predicted} | {'✔️' if is_correct else '❌'} | Candidates: {candidate_hit}")
        
        # Add predictions to dataframe
        data = data.copy()
        data["prediction"] = predictions
        
        # Calculate accuracies
        correct = sum(1 for log in logs if log["is_correct"])
        total = len(logs)
        acc = correct / total if total > 0 else 0
        
        # 🚨 动态计算所有 top-i 准确率
        accuracy_results = {}
        for i in range(1, topk + 1):
            top_i_acc = topk_stats[f"top{i}_correct"] / topk_stats["total"] if topk_stats["total"] > 0 else 0
            accuracy_results[f"top{i}_accuracy"] = top_i_acc
        
        topk_coverage_acc = topk_stats["topk_correct"] / topk_stats["total"] if topk_stats["total"] > 0 else 0
        
        # Print results
        print(f"\n🎯 === EVALUATION RESULTS ===")
        print(f"Final Prediction Accuracy: {acc:.4f} ({correct}/{total})")
        print(f"\n📊 === CANDIDATE COVERAGE ANALYSIS ===")
        
        # 🚨 动态打印所有 top-i 结果
        for i in range(1, topk + 1):
            top_i_count = topk_stats[f"top{i}_correct"]
            top_i_acc = accuracy_results[f"top{i}_accuracy"]
            print(f"Top-{i} Candidate Accuracy: {top_i_acc:.4f} ({top_i_count}/{topk_stats['total']})")
        
        print(f"Top-{topk} Coverage Accuracy: {topk_coverage_acc:.4f} ({topk_stats['topk_correct']}/{topk_stats['total']})")
        
        # Store evaluation results as instance attributes for later access
        self.eval_results = {
            "accuracy": acc,
            "logs": logs,
            "stats": {
                "final_accuracy": acc,
                "candidate_coverage": {
                    **accuracy_results,  # 包含所有 top-i 准确率
                    "topk_coverage_accuracy": topk_coverage_acc,
                    "topk_value": topk
                },
                "raw_counts": topk_stats
            }
        }

        if is_train:
            save_object(self.eval_results, "eval_results"+self.postfix, self.checkpoint_dir)
            return None
        else:
            return data
        
    def get_factor_embedding_text(self, factor, embedding_method="desc_only"):
        """
        根据 embedding_method 生成因子的文本表示
        
        Args:
            factor: 因子字典，包含 name 和 description
            embedding_method: embedding 方法 ("desc_only", "nameNdesc")
        
        Returns:
            str: 用于 embedding 的文本
        """
        if embedding_method == "desc_only":
            return factor["description"]
        elif embedding_method == "nameNdesc":
            name = factor.get("name", "")
            desc = factor.get("description", "")
            return f"{name}: {desc}" if name and desc else (name or desc)
        else:
            raise ValueError(f"Unknown factor_embedding_method: {embedding_method}")
        
    def compute_cn_similarity(self, text_embedding, cn_factors, model, method="max", factor_embedding_method="desc_only"):
        """
        计算文本与 Cn 因子的相似度
        
        Args:
            text_embedding: 文本的 embedding
            cn_factors: Cn 因子列表
            model: embedding 模型
            method: 计算方法 ("concat", "max", "avg", "weighted_avg")
            factor_embedding_method: 因子 embedding 方法
        
        Returns:
            tuple: (similarity_score, factor_details_dict)
        """
        if not cn_factors:
            return 0.0, {"best_cn_factor": None, "cn_similarity": 0.0}

        if method == "concat":
            cn_texts = [self.get_factor_embedding_text(f, factor_embedding_method) for f in cn_factors]
            cn_text = " ".join(cn_texts)
            cn_embedding = model.encode([cn_text], convert_to_numpy=True)
            sim = cosine_similarity(text_embedding, cn_embedding)[0][0]
            
            return float(sim), {
                "best_cn_factor": "concatenated_factors", 
                "cn_similarity": float(sim),
                "all_cn_factors": [f["name"] for f in cn_factors]
            }
            
        elif method == "max":
            max_sim = 0.0
            best_factor = None
            for cn_factor in cn_factors:
                factor_text = self.get_factor_embedding_text(cn_factor, factor_embedding_method)
                cn_embedding = model.encode([factor_text], convert_to_numpy=True)
                factor_sim = cosine_similarity(text_embedding, cn_embedding)[0][0]
                if factor_sim > max_sim:
                    max_sim = factor_sim
                    best_factor = cn_factor
            
            return float(max_sim), {
                "best_cn_factor": best_factor["name"] if best_factor else None,
                "cn_similarity": float(max_sim),
                "best_cn_description": best_factor["description"] if best_factor else None
            }
            
        elif method == "avg":
            sims = []
            factor_sims = []
            for cn_factor in cn_factors:
                factor_text = self.get_factor_embedding_text(cn_factor, factor_embedding_method)
                cn_embedding = model.encode([factor_text], convert_to_numpy=True)
                factor_sim = cosine_similarity(text_embedding, cn_embedding)[0][0]
                sims.append(factor_sim)
                factor_sims.append((cn_factor["name"], float(factor_sim)))
            
            sim = np.mean(sims) if sims else 0.0
            factor_sims.sort(key=lambda x: x[1], reverse=True)
            
            return float(sim), {
                "best_cn_factor": factor_sims[0][0] if factor_sims else None,
                "cn_similarity": float(sim),
                "all_cn_similarities": factor_sims
            }
            
        elif method == "weighted_avg":
            weighted_sum = 0.0
            total_weight = 0.0
            factor_sims = []
            for cn_factor in cn_factors:
                weight = cn_factor.get("weight", 1.0)
                if "embedding" in cn_factor.keys():
                    cn_embedding = cn_factor["embedding"]
                else:
                    factor_text = self.get_factor_embedding_text(cn_factor, factor_embedding_method)
                    cn_embedding = model.encode([factor_text], convert_to_numpy=True)
                factor_sim = cosine_similarity(text_embedding, cn_embedding)[0][0]
                weighted_sum += factor_sim * weight
                total_weight += weight
                factor_sims.append((cn_factor["name"], float(factor_sim), weight))
            
            sim = weighted_sum / total_weight if total_weight > 0 else 0.0
            factor_sims.sort(key=lambda x: x[1] * x[2], reverse=True)
            
            return float(sim), {
                "best_cn_factor": factor_sims[0][0] if factor_sims else None,
                "cn_similarity": float(sim),
                "weighted_cn_similarities": factor_sims
            }
        
        elif method == "top3_avg":  # 🚨 新增方法
            """
            选取与样本最相似的前3个 Cn 因子并计算平均相似度
            """
            factor_sims = []
            for cn_factor in cn_factors:
                if "embedding" in cn_factor.keys():
                    cn_embedding = cn_factor["embedding"]
                else:
                    factor_text = self.get_factor_embedding_text(cn_factor, factor_embedding_method)
                    cn_embedding = model.encode([factor_text], convert_to_numpy=True)
                # factor_text = self.get_factor_embedding_text(cn_factor, factor_embedding_method)
                # cn_embedding = model.encode([factor_text], convert_to_numpy=True)
                factor_sim = cosine_similarity(text_embedding, cn_embedding)[0][0]
                factor_sims.append((cn_factor["name"], float(factor_sim), cn_factor))
            
            # 按相似度排序，取前3个
            factor_sims.sort(key=lambda x: x[1], reverse=True)
            top3_factors = factor_sims[:3]  # 取前3个，如果不足3个就取全部
            
            if not top3_factors:
                return 0.0, {"best_cn_factor": None, "cn_similarity": 0.0}
            
            # 计算前3个的平均相似度
            top3_similarities = [sim for _, sim, _ in top3_factors]
            avg_sim = np.mean(top3_similarities)
            
            # 构建详细信息
            top3_details = [
                {
                    "name": name,
                    "similarity": sim,
                    "description": factor.get("description", "")
                }
                for name, sim, factor in top3_factors
            ]
            
            return float(avg_sim), {
                "best_cn_factor": top3_factors[0][0],  # 最相似的因子名称
                "cn_similarity": float(avg_sim),
                "method": "top3_avg",
                "top3_factors": top3_details,
                "top3_count": len(top3_factors),
                "top3_similarities": top3_similarities
            }
            
        else:
            raise ValueError(f"Unknown method: {method}")
    
    

    def parse_deepseek_response(self, llm_response, label):
        """
        提取 deepseek 返回中的 JSON 区块并标准化为 Cn 因子结构
        """
        # Step 1: 提取 JSON 块（优先处理 markdown 格式 ```json ... ```)
        match = self.re.search(r"```json\s*(\[\s*{[\s\S]*?}\s*])\s*```", llm_response) if hasattr(self, 're') else re.search(r"```json\s*(\[\s*{[\s\S]*?}\s*])\s*```", llm_response)
        if match:
            json_str = match.group(1)
        else:
            # 如果没有markdown格式，尝试直接找出数组
            match = self.re.search(r"(\[\s*{[\s\S]*?}\s*])", llm_response) if hasattr(self, 're') else re.search(r"(\[\s*{[\s\S]*?}\s*])", llm_response)
            if match:
                json_str = match.group(1)
            else:
                print("❌ Failed to extract JSON array from LLM response:")
                print(llm_response)
                return []

        # Step 2: 尝试解析 JSON
        try:
            parsed = self.json.loads(json_str) if hasattr(self, 'json') else json.loads(json_str)
        except json.JSONDecodeError as e:
            print("❌ JSON decoding failed:", e)
            print("Raw JSON candidate:")
            print(json_str)
            return []

        # Step 3: 构造标准化的 Cn 因子格式
        factors = []
        for i, f in enumerate(parsed):
            try:
            # 必须的字段
                if "name" not in f:
                    print(f"⚠️ Missing required 'name' field in factor {i}, skipping.")
                    continue
                
                factor = {
                    "name": f["name"].strip(),
                    "label": [label],      # 默认无证据
                }
                
                # 可选字段：description
                if "description" in f:
                    factor["description"] = f["description"].strip()
                
                # 可选字段：counterfactual（只对 Cn prior 有意义）
                if "counterfactual" in f:
                    factor["counterfactual"] = f["counterfactual"].strip()
                
                # 可选字段：quote（用于 extract_factors）
                if "quote" in f:
                    factor["quote"] = f["quote"].strip()
                    
                # 可选字段：exclude_labels（用于 Cs 因子）
                if "exclude_labels" in f:
                    factor["exclude_labels"] = f["exclude_labels"]

                if "support_labels" in f:
                    factor["support_labels"] = f["support_labels"]
                    
                factors.append(factor)
            
            except KeyError as e:
                print(f"⚠️ Missing key in factor {i}: {e}, skipping this factor.")
                continue

        return factors


    def get_topk_candidate_labels(self, text, structured_factors, model, k=3, method="concat", 
                                use_cs_scoring=False, cs_method="max_diff", 
                                return_factor_details=False, factor_embedding_method="desc_only", use_gpu=False):
        """
        输入 text，输出与每个 label 的相似度最高的 top-k 标签
        
        Args:
            text: 输入文本
            structured_factors: 结构化因子
            model: embedding 模型
            k: 返回前k个候选标签
            method: Cn相似度计算方法 ("concat", "max", "avg", "weighted_avg")
            use_cs_scoring: 是否使用 Cs 评分方法进行最终排序
            cs_method: Cs评分方法 ("max_diff", "avg_diff", "max_diff_concat_cn")
            return_factor_details: 是否返回具体的匹配因子信息
            factor_embedding_method: 因子embedding方法 ("desc_only", "nameNdesc")
        
        返回: 
            如果 return_factor_details=False: List[(label, final_score)], cn_scores
            如果 return_factor_details=True: List[(label, final_score)], cn_scores, factor_details
        """
        # Step 1: 计算 text embedding
        # Check if text is a string, if not, assume it's already an embedding
        if isinstance(text, str):
            text_embedding = model.encode([text], convert_to_numpy=True)
        else:
            text_embedding = text

        # Step 2: 计算 Cn 相似度（用于初步筛选）
        cn_scores = {}
        factor_details = {}
        all_labels = list(structured_factors.keys())

        for label, factors in structured_factors.items():
            cn_factors = factors.get("Cn", [])
            
            # 🚨 使用抽取的函数计算相似度
            sim, factor_detail = self.compute_cn_similarity(
                text_embedding, cn_factors, model, method, factor_embedding_method
            )
            
            cn_scores[label] = sim
            factor_details[label] = factor_detail

            

        # Step 3: 处理 Cs 评分（如果启用）
        if use_cs_scoring:
            cn_sorted = sorted(cn_scores.items(), key=lambda x: x[1], reverse=True)
            expanded_k = min(k, len(all_labels))
            candidate_labels = [label for label, _ in cn_sorted[:expanded_k]]
            
            # 传递 factor_embedding_method 给 score_with_cs
            cs_scores, cs_factor_details = self.score_with_cs(
                text_embedding, candidate_labels, structured_factors, 
                model=model, method=cs_method,
                return_factor_details=True,
                factor_embedding_method=factor_embedding_method
            )
            
            # 合并 Cn 和 Cs 的因子详情
            for label in candidate_labels:
                if label in cs_factor_details:
                    factor_details[label].update(cs_factor_details[label])
            
            final_scores = {}
            for label in candidate_labels:
                cs_score = cs_scores.get(label, 0.0)
                final_scores[label] = cs_score
                
            sorted_labels = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
            
        else:
            sorted_labels = sorted(cn_scores.items(), key=lambda x: x[1], reverse=True)

        # Step 4: 返回结果
        if return_factor_details:
            return sorted_labels[:k], cn_scores, factor_details
        else:
            return sorted_labels[:k], cn_scores


    def score_method_max_diff(self, text, candidate_labels, structured_factors, model, return_factor_details=False, factor_embedding_method="desc_only"):
        # Check if text is a string, if not, assume it's already an embedding
        if isinstance(text, str):
            text_emb = model.encode([text], convert_to_numpy=True)
        else:
            text_emb = text
        scores = {}
        factor_details = {} if return_factor_details else None
        
         # 🚨 优化：topk=2时只计算一次
        if len(candidate_labels) == 2:
            i, j = candidate_labels
            cs_ij = [f for f in structured_factors[i]["Cs"] if j in f["exclude_labels"]]
            cs_ji = [f for f in structured_factors[j]["Cs"] if i in f["exclude_labels"]]

            sim_ij, best_ij = self.get_similarity_to_factors_with_details(
                text_emb, cs_ij, model, strategy="max", factor_embedding_method=factor_embedding_method
            )
            sim_ji, best_ji = self.get_similarity_to_factors_with_details(
                text_emb, cs_ji, model, strategy="max", factor_embedding_method=factor_embedding_method
            )

            scores[i] = sim_ij - sim_ji
            scores[j] = sim_ji - sim_ij

            if return_factor_details:
                factor_details[i] = {"best_cs_factors": {"supporting": [(best_ij, sim_ij, f"vs_{j}")], "excluding": [(best_ji, sim_ji, f"from_{i}")]}}
                factor_details[j] = {"best_cs_factors": {"supporting": [(best_ji, sim_ji, f"vs_{i}")], "excluding": [(best_ij, sim_ij, f"from_{j}")]}}
            return (scores, factor_details) if return_factor_details else scores


        for i in candidate_labels:
            score = 0
            best_cs_factors = {"supporting": [], "excluding": []} if return_factor_details else None
            
            for j in candidate_labels:
                if i == j: continue

                cs_ij = [f for f in structured_factors[i]["Cs"] if j in f["exclude_labels"]]
                cs_ji = [f for f in structured_factors[j]["Cs"] if i in f["exclude_labels"]]

                # 🚨 传递 factor_embedding_method
                sim_ij, best_ij = self.get_similarity_to_factors_with_details(text_emb, cs_ij, model, strategy="max", factor_embedding_method=factor_embedding_method)
                sim_ji, best_ji = self.get_similarity_to_factors_with_details(text_emb, cs_ji, model, strategy="max", factor_embedding_method=factor_embedding_method)
                
                score += sim_ij - sim_ji
                
                if return_factor_details:
                    if best_ij:
                        best_cs_factors["supporting"].append((best_ij, sim_ij, f"vs_{j}"))
                    if best_ji:
                        best_cs_factors["excluding"].append((best_ji, sim_ji, f"from_{j}"))

            scores[i] = score
            if return_factor_details:
                best_cs_factors["supporting"].sort(key=lambda x: x[1], reverse=True)
                best_cs_factors["excluding"].sort(key=lambda x: x[1], reverse=True)
                factor_details[i] = {"best_cs_factors": best_cs_factors}

        if return_factor_details:
            return scores, factor_details
        else:
            return scores

    def get_similarity_to_factors_with_details(self, text_embedding, factor_list, model, strategy="max", factor_embedding_method="desc_only"):
        """
        计算相似度并返回最匹配的因子详情
        
        返回: (similarity_score, best_factor_info)
        """
        if not factor_list:
            return 0.0, None

        #  # 🚨 使用新的 embedding 方法
        # if factor_list and "embedding" in factor_list[0]:
        #     embeddings = np.concatenate([f["embedding"] for f in factor_list], axis=0)
        # else:
        #     texts = [self.get_factor_embedding_text(f, factor_embedding_method) for f in factor_list]
        #     embeddings = model.encode(texts, convert_to_numpy=True)
        # sims = cosine_similarity(text_embedding, embeddings)[0]
         # 规范化 text_embedding -> 2D (1, dim)
        te = np.asarray(text_embedding)
        if te.ndim == 1:
            te = te.reshape(1, -1)
        elif te.ndim == 2 and te.shape[0] != 1:
            te = te[0:1, :]

        # 准备 embedding 占位，记录需要 batch encode 的文本与索引
        emb_rows = [None] * len(factor_list)
        to_encode_texts = []
        to_encode_idxs = []

        for idx, f in enumerate(factor_list):
            emb_val = f.get("embedding") if isinstance(f, dict) else None
            if emb_val is not None:
                e = np.asarray(emb_val)
                if e.ndim == 1:
                    e = e.reshape(1, -1)
                elif e.ndim == 2 and e.shape[0] > 1:
                    e = e[0:1, :]
                emb_rows[idx] = e
            else:
                to_encode_texts.append(self.get_factor_embedding_text(f, factor_embedding_method))
                to_encode_idxs.append(idx)

        # 批量 encode 缺失 embedding 的文本
        if to_encode_texts:
            encoded = model.encode(to_encode_texts, convert_to_numpy=True)
            encoded = np.asarray(encoded)
            if encoded.ndim == 1:
                encoded = encoded.reshape(1, -1)
            for k, idx in enumerate(to_encode_idxs):
                e = encoded[k]
                if e.ndim == 1:
                    e = e.reshape(1, -1)
                emb_rows[idx] = e
        # 尝试垂直堆叠为 (N, dim)，失败时退化为逐项相似度计算
        try:
            embeddings = np.vstack(emb_rows)  # shape (N, dim)
            sims = cosine_similarity(te, embeddings)[0]
        except Exception as e:
            # 退化：逐项计算相似度，避免因为单个异常向量中断整个流程
            sims_list = []
            for r in emb_rows:
                try:
                    arr = np.asarray(r)
                    if arr.ndim == 1:
                        arr = arr.reshape(1, -1)
                    sims_list.append(float(cosine_similarity(te, arr)[0][0]))
                except Exception:
                    sims_list.append(0.0)
            sims = np.asarray(sims_list)


        if strategy == "max":
            best_idx = np.argmax(sims)
            best_sim = float(sims[best_idx])
            best_factor = {
                "name": factor_list[best_idx]["name"],
                "description": factor_list[best_idx]["description"],
                "similarity": best_sim
            }
            return best_sim, best_factor
        else:  # avg
            avg_sim = float(np.mean(sims))
            best_idx = np.argmax(sims)
            best_factor = {
                "name": factor_list[best_idx]["name"],
                "description": factor_list[best_idx]["description"],
                "similarity": float(sims[best_idx]),
                "avg_similarity": avg_sim
            }
            return avg_sim, best_factor
        
    def score_with_cs(self, text, candidate_labels, structured_factors, model, method="max_diff", 
                    return_factor_details=False, factor_embedding_method="desc_only"):
        if method == "max_diff":
            return self.score_method_max_diff(text, candidate_labels, structured_factors, model, return_factor_details, factor_embedding_method)
        elif method == "avg_diff":
            return self.score_method_avg_diff(text, candidate_labels, structured_factors, model, return_factor_details, factor_embedding_method)
        elif method == "max_diff_concat_cn":
            return self.score_method_max_diff_concat_cn(text, candidate_labels, structured_factors, model, return_factor_details, factor_embedding_method)
        elif method == "top3_avg_diff":  # 新增
            return self.score_method_top3_avg_diff(text, candidate_labels, structured_factors, model, return_factor_details, factor_embedding_method)
        else:
            raise ValueError(f"Unknown scoring method: {method}")

    
    def get_similarity_to_factors(self, text_embedding, factor_list, model, strategy="max", concat_text=None):
        if not factor_list:
            return 0.0
        
        if 'embedding' in factor_list[0]:
            embeddings = [f["embedding"] for f in factor_list]
        else:
            texts = []
            for f in factor_list:
                desc = f["description"]
                if concat_text:
                    desc = desc + " " + concat_text
                texts.append(desc)
            embeddings = model.encode(texts, convert_to_numpy=True)
        
        sims = cosine_similarity(text_embedding, embeddings)[0]

        if strategy == "avg":
            return float(np.mean(sims))
        else:  # default to max
            return float(np.max(sims))

    
    def score_method_avg_diff(self, text, candidate_labels, structured_factors, model, return_factor_details=False, factor_embedding_method="desc_only"):
        
        # Check if text is a string, if not, assume it's already an embedding
        if isinstance(text, str):
            text_emb = model.encode([text], convert_to_numpy=True)[0]
        else:
            text_emb = text
        scores = {}
        factor_details = {} if return_factor_details else None

        for i in candidate_labels:
            score = 0
            best_cs_factors = {"supporting": [], "excluding": []} if return_factor_details else None
            
            for j in candidate_labels:
                if i == j: continue

                cs_ij = [f for f in structured_factors[i]["Cs"] if j in f["exclude_labels"]]
                cs_ji = [f for f in structured_factors[j]["Cs"] if i in f["exclude_labels"]]

                # 🚨 修改：使用 get_similarity_to_factors_with_details 来支持因子详情
                if return_factor_details:
                    sim_ij, best_ij = self.get_similarity_to_factors_with_details(text_emb, cs_ij, model, strategy="avg", factor_embedding_method=factor_embedding_method)
                    sim_ji, best_ji = self.get_similarity_to_factors_with_details(text_emb, cs_ji, model, strategy="avg", factor_embedding_method=factor_embedding_method)
                    
                    if best_ij:
                        best_cs_factors["supporting"].append((best_ij, sim_ij, f"vs_{j}"))
                    if best_ji:
                        best_cs_factors["excluding"].append((best_ji, sim_ji, f"from_{j}"))
                else:
                    sim_ij = self.get_similarity_to_factors(text_emb, cs_ij, model, strategy="avg")
                    sim_ji = self.get_similarity_to_factors(text_emb, cs_ji, model, strategy="avg")
                
                score += sim_ij - sim_ji

            scores[i] = score
            if return_factor_details:
                best_cs_factors["supporting"].sort(key=lambda x: x[1], reverse=True)
                best_cs_factors["excluding"].sort(key=lambda x: x[1], reverse=True)
                factor_details[i] = {"best_cs_factors": best_cs_factors}

        if return_factor_details:
            return scores, factor_details
        else:
            return scores
        
    def score_method_top3_avg_diff(self, text, candidate_labels, structured_factors, model, return_factor_details=False, factor_embedding_method="desc_only"):
    # Check if text is a string, if not, assume it's already an embedding
        if isinstance(text, str):
            text_emb = model.encode([text], convert_to_numpy=True)
        else:
            text_emb = text
        scores = {}
        factor_details = {} if return_factor_details else None

        # 🚀 优化：topk=2时只计算一次
        if len(candidate_labels) == 2:
            i, j = candidate_labels
            cs_ij = [f for f in structured_factors[i]["Cs"] if j in f["exclude_labels"]]
            cs_ji = [f for f in structured_factors[j]["Cs"] if i in f["exclude_labels"]]

            # 计算top3平均
            sim_ij, best_ij = self.get_similarity_to_factors_with_details(
                text_emb, cs_ij, model, strategy="top3_avg", factor_embedding_method=factor_embedding_method
            )
            sim_ji, best_ji = self.get_similarity_to_factors_with_details(
                text_emb, cs_ji, model, strategy="top3_avg", factor_embedding_method=factor_embedding_method
            )

            scores[i] = sim_ij - sim_ji
            scores[j] = sim_ji - sim_ij

            if return_factor_details:
                factor_details[i] = {"best_cs_factors": {"supporting": [(best_ij, sim_ij, f"vs_{j}")], "excluding": [(best_ji, sim_ji, f"from_{i}")]}}
                factor_details[j] = {"best_cs_factors": {"supporting": [(best_ji, sim_ji, f"vs_{i}")], "excluding": [(best_ij, sim_ij, f"from_{j}")]}}
            return (scores, factor_details) if return_factor_details else scores

        # 多于2个候选时，遍历所有pair
        for i in candidate_labels:
            score = 0
            best_cs_factors = {"supporting": [], "excluding": []} if return_factor_details else None
            for j in candidate_labels:
                if i == j: continue
                cs_ij = [f for f in structured_factors[i]["Cs"] if j in f["exclude_labels"]]
                cs_ji = [f for f in structured_factors[j]["Cs"] if i in f["exclude_labels"]]

                sim_ij, best_ij = self.get_similarity_to_factors_with_details(
                    text_emb, cs_ij, model, strategy="top3_avg", factor_embedding_method=factor_embedding_method
                )
                sim_ji, best_ji = self.get_similarity_to_factors_with_details(
                    text_emb, cs_ji, model, strategy="top3_avg", factor_embedding_method=factor_embedding_method
                )
                score += sim_ij - sim_ji

                if return_factor_details:
                    if best_ij:
                        best_cs_factors["supporting"].append((best_ij, sim_ij, f"vs_{j}"))
                    if best_ji:
                        best_cs_factors["excluding"].append((best_ji, sim_ji, f"from_{j}"))
            scores[i] = score
            if return_factor_details:
                best_cs_factors["supporting"].sort(key=lambda x: x[1], reverse=True)
                best_cs_factors["excluding"].sort(key=lambda x: x[1], reverse=True)
                factor_details[i] = {"best_cs_factors": best_cs_factors}

        return (scores, factor_details) if return_factor_details else scores
    



    def get_embedding_model(self, model_name="all-mpnet-base-v2"):
        """
        获取 SentenceTransformer 模型实例
        """
        try:
            if "Qwen" in model_name:
                return SentenceTransformer(model_name, local_files_only=False, device="cuda" if torch.cuda.is_available() else "cpu")
            else:
                return SentenceTransformer(model_name, local_files_only=False, device="cuda" if torch.cuda.is_available() else "cpu")
        except Exception as e:
            print(f"Error loading model {model_name}: {e}")
            raise e
        
    def save_iteration_progress(self, round_num, structured_factors, checkpoint_file, final=False):
        """
        保存迭代进度到检查点文件
        
        Args:
            round_num: 当前完成的轮数
            structured_factors: 当前的结构化因子
            checkpoint_file: 检查点文件路径
            final: 是否为最终保存
        """
        try:
            progress = {
                "last_completed_round": round_num,
                "current_structured_factors": structured_factors,
                "timestamp": str(pd.Timestamp.now()),
                "is_final": final
            }
            
            # 先保存到临时文件
            temp_file = checkpoint_file + ".tmp"
            with open(temp_file, "w", encoding='utf-8') as f:
                json.dump(progress, f, ensure_ascii=False, indent=2, default=str)
            
            # 验证文件完整性
            with open(temp_file, "r", encoding='utf-8') as f:
                json.load(f)
            
            # 替换原文件
            os.rename(temp_file, checkpoint_file)
            
            status = "final" if final else "intermediate"
            print(f"💾 Saved {status} progress after round {round_num}")
            
        except Exception as e:
            print(f"⚠️ Error saving progress: {e}")
            if os.path.exists(temp_file):
                os.remove(temp_file)

    def check_new_factors_exist(self, save_dir, train_df):
        """
        检查指定目录是否已经包含新抽取的因子
        
        Args:
            save_dir: 保存目录
            train_df: 训练数据，用于获取标签列表
        
        Returns:
            bool: 是否存在完整的新因子
        """
        if not os.path.exists(save_dir):
            return False
        
        expected_labels = set(train_df["label_text"].unique())
        existing_files = set()
        
        for label in expected_labels:
            factor_file = os.path.join(save_dir, f"{label}.json")
            if os.path.exists(factor_file):
                try:
                    # 验证文件完整性
                    with open(factor_file, "r", encoding='utf-8') as f:
                        content = f.read().strip()
                        if content:
                            json.loads(content)
                            existing_files.add(label)
                except:
                    continue
        
        # 如果所有标签都有对应的因子文件，认为存在
        has_all_labels = existing_files == expected_labels
        
        if has_all_labels:
            print(f"  📂 Found complete factor set in {save_dir}")
            print(f"    Labels: {sorted(existing_files)}")
        else:
            missing = expected_labels - existing_files
            if missing:
                print(f"  ⚠️ Incomplete factor set in {save_dir}, missing: {sorted(missing)}")
        
        return has_all_labels

    def load_existing_factors(self, save_dir, train_df):
        """
        从指定目录加载已抽取的因子
        
        Args:
            save_dir: 保存目录
            train_df: 训练数据
        
        Returns:
            dict: 加载的因子字典 {label: [factors]}
        """
        factors = {}
        labels = train_df["label_text"].unique()
        
        for label in labels:
            factor_file = os.path.join(save_dir, f"{label}.json")
            
            if os.path.exists(factor_file):
                try:
                    with open(factor_file, "r", encoding='utf-8') as f:
                        content = f.read().strip()
                        if content:
                            factors[label] = json.loads(content)
                            print(f"    ✅ Loaded {len(factors[label])} factors for '{label}'")
                        else:
                            factors[label] = []
                            print(f"    ⚠️ Empty factor file for '{label}'")
                except Exception as e:
                    print(f"    ❌ Error loading factors for '{label}': {e}")
                    factors[label] = []
            else:
                factors[label] = []
                print(f"    ⚠️ No factor file found for '{label}'")
        
        total_factors = sum(len(factor_list) for factor_list in factors.values())
        print(f"  📊 Total loaded factors: {total_factors}")
        
        return factors

    def cleanup_iteration_progress(self, checkpoint_file=None):
        """
        清理迭代进度文件，用于强制重新开始
        """
        if checkpoint_file is None:
            checkpoint_file = os.path.join(self.checkpoint_dir, f"iterative_refinement_progress{self.postfix}.json")
        
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)
            print(f"🗑️ Cleaned up progress file: {checkpoint_file}")
        else:
            print(f"ℹ️ No progress file to clean: {checkpoint_file}")