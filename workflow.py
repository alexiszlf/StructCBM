from src.process_data.load_dataset import load_single_dataset
from src.utils.io import load_config, load_api_keys
from src.utils.seed import set_seed
from src.experiments import train_labeling_method, evaluate_labeling_method, save_experiment_results
from pathlib import Path
import os
import sys


def load_and_prepare_datasets(args):
    # Load the dataset
    dataset = load_single_dataset(args.dataset_name, args.data_dir, train_frac=args.train_frac, eval_frac=args.eval_frac, test_frac=args.test_frac, random_state=args.seed)
    return dataset

def init_labeling_method(args):
    if args.method == "direct":
        from src.methods.direct import DirectMethod
        return DirectMethod(args)
    if args.method == "rl":
        from src.methods.rl import RLMethod
        return RLMethod(args)
    if args.method == "factor":
        print("Using Factor Method for labeling...")
        from src.methods.factor import FactorMethod
        return FactorMethod(args)
    if args.method == "icl":
        from src.methods.icl import ICLMethod
        return ICLMethod(args)
    else:
        raise ValueError(f"Unknown labeling method: {args.method}")

def main():
    # Get the absolute path to the project root (parent of this script)
    project_root = Path(__file__).resolve().parent
    sys.path.append(str(project_root))
    
    # 检查是否指定了特殊的配置文件
    embedding_config_path = os.environ.get('EMBEDDING_CONFIG_PATH')
    if embedding_config_path:
        config_path = Path(embedding_config_path)
        print(f"🎯 Using embedding training config: {config_path}")
    else:
        config_path = project_root / "config" / "base.yaml"
    
    args = load_config(config_path)
    args.data_dir = Path(project_root / args.data_dir)  # Ensure data_dir is a Path object
    args.project_root = project_root

    if not args.data_dir.exists():
        args.data_dir.mkdir(parents=True, exist_ok=True)

    args.api_key = load_api_keys(args, api_keys_path=project_root / "config" / "api_keys.txt")
    
    set_seed(args.seed)  # Set the random seed for reproducibility

    # Point to the data/raw directory relative to the project root
    full_info = load_and_prepare_datasets(args)

    
    data = full_info['original_splits'] if args.original_split else full_info['data']
    args.labels = full_info["info"]['labels']
    train_data, test_data = data['train'], data['test']

    test_data = test_data.sample(n=1000, random_state=args.seed).reset_index(drop=True)

    # train_data = train_data.iloc[:60]
    train_data = train_data.groupby('label_text', group_keys=False).apply(
        lambda x: x.sample(n=min(len(x), args.samples_per_label), random_state=42)
    ).reset_index(drop=True)
    
    
    # test_data = test_data.iloc[:100]


    print(train_data.head())

    print(f"Train Data Size: {len(train_data)}, Test Data Size: {len(test_data)}")

    model = init_labeling_method(args)

    if args.method not in ["direct", "rl"]:
        model.train(train_data, args, test_data=test_data)

    # print("Using direct labeling method. No training required.")
    # train_results = evaluate_labeling_method(model, train_data)
    # print("Evaluation Results on Train Data:\n\n", train_results)

     # Step 1: 训练并进行初次评估
    # initial_results = model.train(train_data, args)
    
    # # Step 2: 如果初次结果满意，可以进行 refinement
    # if initial_results['accuracy'] > 0.5:  # 或其他条件
    #     # 分别设置训练、验证、测试集
    #     refined_results = model.refine_factors(train_data, val_data, test_data, args)
        
    #     # Step 3: 评估 refinement 后的效果
    #     final_results = model.evaluate_after_refine(test_data, args)
        
    #     # Step 4: 比较结果
    #     model.compare_results(args)
    # else:
    #     print("Initial results not satisfactory, skipping refinement.")

    # 如果是factor方法，可以选择训练embedding模型
    if args.method == "factor" and hasattr(args, 'train_embedding') and args.train_embedding:
        print("\n🤖 Training embedding model...")
        trained_model, embedding_results = model.train_embedding_model(args, test_data=test_data)
        if trained_model is not None:
            print("✅ Embedding model training completed!")
            print(f"📊 Embedding Results:")
            
            # 显示关键结果
            if 'embedding_accuracy' in embedding_results:
                print(f"   Embedding Model Accuracy: {embedding_results['embedding_accuracy']:.4f}")
            
            if 'improvement' in embedding_results:
                print(f"   Improvement over Original: {embedding_results['improvement']:+.4f}")
            
            # 显示其他信息
            for key, value in embedding_results.items():
                if key not in ['embedding_accuracy', 'improvement', 'eval_results']:
                    if isinstance(value, dict) and 'mean' in value:
                        print(f"   {key}: mean={value['mean']:.4f}, std={value['std']:.4f}")
                    elif not isinstance(value, dict):
                        print(f"   {key}: {value}")
            
            # Save the embedding results
            save_experiment_results(embedding_results, args, output_dir=project_root / "results", filename_prefix="embedding_")
            print(f"Embedding results saved to {project_root / 'results'}")
        


    test_results = evaluate_labeling_method(model, test_data, args, is_train=False)
    print("Evaluation Results on Test Data:\n\n", test_results)

    # # Save the results
    save_experiment_results(test_results, args, output_dir=project_root / "results")
    print(f"Experiment completed. Results saved to {project_root / 'results'}")
    

if __name__ == "__main__":
    main()