from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder
import os
import json
from datetime import datetime

def evaluate_labeling_method(model, data, args=None, is_train=False):
    """
    Evaluate the labeling method on the provided data.
    
    Args:
        model: The trained labeling method model.
        data: The dataset to evaluate on.
        
    Returns:
        dict: Evaluation results including accuracy, precision, recall, and F1 score.
    """
    results = model.evaluate(data, args, is_train=is_train)

    y_true = results['label_text']
    y_pred = results['prediction']

    # If labels are not numeric, encode them
    if y_true.dtype == object or y_pred.dtype == object:
        le = LabelEncoder()
        all_labels = list(set(y_true) | set(y_pred))
        le.fit(all_labels)
        y_true = le.transform(y_true)
        y_pred = le.transform(y_pred)

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )

    results_dict = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
    # results = {'results_df': results, 'metrics': results_dict}
    return results_dict


def save_experiment_results(results, args, output_dir="results", filename_prefix=""):
    """
    Save experiment results to a file with detailed metadata for reproducibility.

    Args:
        results (dict): The results dictionary returned by evaluate_labeling_method.
        method (str): The labeling method used.
        llm_model (str): The LLM model name.
        dataset (str): The dataset name.
        output_dir (str): Directory to save results in.
    """
    # Create directory structure: output_dir/dataset/model/
    dir_path = os.path.join(output_dir, args.dataset_name, args.method)
    os.makedirs(dir_path, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = filename_prefix + f"{timestamp}_{args.llm_model}.json"
    filepath = os.path.join(dir_path, filename)

    # Prepare a serializable version of results
    serializable_results = results.copy()
    if 'results_df' in serializable_results:
        # Convert DataFrame to dict if necessary
        try:
            serializable_results['results_df'] = serializable_results['results_df'].to_dict(orient='list')
        except AttributeError:
            pass  # Already serializable

    experiment_details = {
        "timestamp": timestamp,
        "method": args.method,
        "llm_model": args.llm_model,
        "dataset": args.dataset_name,
        "results": serializable_results
    }

    with open(filepath, "a") as f:
        json.dump(experiment_details, f, indent=2)
    print(f"Results saved to {filepath}")