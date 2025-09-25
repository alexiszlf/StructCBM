import os
import json
from pathlib import Path
from datasets import load_dataset
import pandas as pd

FORMAL_TO_NORMAL_NAME = {
    "mteb/emotion": "Emotion",
    # "mteb/amazon_counterfactual": "AmazonCounterfactual",
    "TimSchopf/medical_abstracts": "MedicalAbstracts",
    # "ccdv/patent-classification": "PatentAbstracts",
    "fancyzhx/ag_news": "AGNews",
    "Akhil-Theerthala/Personal-Finance-Queries": "FinancialQueries",
    "SetFit/sst2": "SST2"
}

# Function to download and save dataset
def download_and_save_dataset(dataset_info, data_dir):
    """Download dataset and save to data/raw directory using consistent names"""
    dataset_name = dataset_info["name"]
    config = dataset_info["config"]

    raw_data_dir = data_dir / "raw"
    
    print(f"Loading dataset: {dataset_name}")
    
    try:
        # Load dataset
        try:
            if config:
                ds = load_dataset(dataset_name, config)
            else:
                ds = load_dataset(dataset_name)
        except Exception as e:
            print(f"Trying to load with huggingface-cli")
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
            os.system(f"huggingface-cli download --repo-type dataset {dataset_name} --cache-dir {raw_data_dir}")

            # os.system(f"huggingface-cli download --repo-type dataset {dataset_name} --cache-dir {raw_data_dir}")
            downloaded_dir = raw_data_dir / ("--").join(["datasets", dataset_name.replace("/", "--")])
            print(f"Downloaded dataset to: {downloaded_dir}")
            with open(downloaded_dir / "refs/main", "r") as f:
                special_dir = f.read().strip()

            data_file_dir = downloaded_dir/f"snapshots/{special_dir}/data"
            files = os.listdir(data_file_dir)
            data_files = {file.split('-')[0]: file for file in files if file.endswith('.parquet')}
            ds = load_dataset("parquet", data_dir=data_file_dir, data_files=data_files)

        # Use the normal name for saving
        save_name = FORMAL_TO_NORMAL_NAME[dataset_name]
        dataset_path = data_dir / save_name
        dataset_path.mkdir(exist_ok=True)

        # Save each split
        for split_name, split_data in ds.items():
            split_file = dataset_path / f"{split_name}.json"
            
            # Convert to pandas DataFrame for easier handling
            df = split_data.to_pandas()

            if save_name == "MedicalAbstracts":
                label2text = {1: "Neoplasms", 2: "Digestive system diseases", 3: "Nervous system diseases", 4: "Cardiovascular diseases", 5: "General pathological conditions"}
                df = df.rename(columns={
                    "medical_abstract": "text",
                    "condition_label": "label"
                })

                
                print(df.head())
                df["label_text"] = df["label"].apply(lambda x: label2text[x])
                df['label'] = df['label'] - 1

            if save_name == "PatentAbstracts":
                label2text = {0: "Human Necessities", 1: "Performing Operations; Transporting", 2: "Chemistry; Metallurgy", 3: "Textiles; Paper", 4: "Fixed Constructions", 5: "Mechanical Engineering; Lightning; Heating; Weapons; Blasting", 6: "Physics", 7: "Electricity", 8: "General tagging of new or cross-sectional technology"}
                df["label_text"] = df["label"].apply(lambda x: label2text[x])
                print(df.head())

            if save_name == "AGNews":
                label2text = {2: "Business", 0: "World", 1: "Sports", 3: "Sci/Tech"}
                df["label_text"] = df["label"].apply(lambda x: label2text[x])
                print(df.head())

            if save_name == "FinancialQueries":
                df = df.rename(columns={
                    "category": "label_text",
                    "query": "text"
                })
                df = df[["text", "label_text"]]
                text2label = df["label_text"].drop_duplicates().reset_index(drop=True).to_dict()
                text2label = {v: k for k, v in text2label.items()}
                df["label"] = df["label_text"].apply(lambda x: text2label[x])
                print(df.head())
                

            # Save as JSON
            df.to_json(split_file, orient="records", indent=2)
            
            # # Also save as CSV for easier inspection
            # csv_file = dataset_path / f"{split_name}.csv"
            # df.to_csv(csv_file, index=False)
            
            print(f"  - Saved {split_name} split: {len(df)} samples")

        label_text = df["label_text"].unique().tolist() if "label_text" in df.columns else None
        
        # Save dataset info
        info_file = dataset_path / "dataset_info.json"
        dataset_info_dict = {
            "name": dataset_name,
            "config": config,
            "splits": list(ds.keys()),
            "features": {split: list(ds[split].features.keys()) for split in ds.keys()},
            "num_samples": {split: len(ds[split]) for split in ds.keys()},
            "labels": label_text,
        }
        
        with open(info_file, "w") as f:
            json.dump(dataset_info_dict, f, indent=2)
        
        print(f"✓ Successfully downloaded and saved {dataset_name}")
        return True
        
    except Exception as e:
        print(f"✗ Failed to download {dataset_name}: {str(e)}")
        return False



def download_datasets_if_missing(dataset_names, data_dir):
    """
    Download datasets if they do not already exist in data_dir.
    Args:
        dataset_names (list): List of dataset names (str), e.g. ["mteb/emotion", "mteb/amazon_counterfactual"]
        data_dir (Path): Directory to save datasets.
    Returns:
        dict: Summary of download process.
    """
    successful_downloads = []
    failed_downloads = []
    already_present = []

    allowed_dataset_info = {
        "Emotion": {"name": "mteb/emotion", "config": None},
        "AmazonCounterfactual": {"name": "mteb/amazon_counterfactual", "config": "en"},
        "MedicalAbstracts": {"name": "TimSchopf/medical_abstracts", "config": None},
        "PatentAbstracts": {"name": "ccdv/patent-classification", "config": "abstract"},
        "AGNews": {"name": "fancyzhx/ag_news", "config": None},
        "FinantialQueries": {"name": "Akhil-Theerthala/Personal-Finance-Queries", "config": None},
        "SST2": {"name": "SetFit/sst2", "config": None}
    }

    for dataset_name in dataset_names:
        # Check if dataset directory exists
        # safe_name = dataset_name.replace("/", "_").replace("-", "_")
        dataset_path = data_dir / dataset_name
        if dataset_path.exists():
            already_present.append(dataset_name)
            continue

        if dataset_name not in allowed_dataset_info:
            print(f"Dataset {dataset_name} is not in the allowed list. Skipping.")
            continue
        downloaded = False
        if download_and_save_dataset(allowed_dataset_info[dataset_name], data_dir):
            successful_downloads.append(dataset_name)
            downloaded = True
        if not downloaded:
            failed_downloads.append(dataset_name)

    summary = {
        "successful": successful_downloads,
        "failed": failed_downloads,
        "already_present": already_present
    }

    print(f"\nDownload Summary:")
    print(f"Already present: {len(already_present)} datasets")
    print(f"Successfully downloaded: {len(successful_downloads)} datasets")
    print(f"Failed downloads: {len(failed_downloads)} datasets")

    if already_present:
        print(f"\nAlready present:")
        for name in already_present:
            print(f"  - {name}")

    if successful_downloads:
        print(f"\nSuccessful downloads:")
        for name in successful_downloads:
            print(f"  - {name}")

    if failed_downloads:
        print(f"\nFailed downloads:")
        for name in failed_downloads:
            print(f"  - {name}")

    return summary


from sklearn.model_selection import train_test_split
import subprocess
import sys

def load_single_dataset(dataset_name, data_dir, train_frac=0.8, eval_frac=0.1, test_frac=0.1, random_state=42):
    """Load a single dataset using consistent names"""
    # Validate fractions
    if abs(train_frac + eval_frac + test_frac - 1.0) > 1e-6:
        raise ValueError(f"Fractions must sum to 1.0, got {train_frac + eval_frac + test_frac}")

    dataset_path = data_dir / dataset_name

    if not dataset_path.exists():
        print(f"Dataset directory {dataset_path} does not exist!")
        download_datasets_if_missing([dataset_name], data_dir)

    # Load dataset info
    info_file = dataset_path / "dataset_info.json"
    if not info_file.exists():
        print(f"dataset_info.json not found in {dataset_path}")
        return None

    with open(info_file, 'r') as f:
        dataset_info = json.load(f)

    # Load and combine all splits first
    all_data = []
    original_splits = {}

    for split_name in dataset_info["splits"]:
        json_file = dataset_path / f"{split_name}.json"
        if json_file.exists():
            df = pd.read_json(json_file)
            original_splits[split_name] = df
            all_data.append(df)
        else:
            print(f"  - Warning: {split_name} file not found in {dataset_path}")

    if not all_data:
        print(f"No data files found in {dataset_path}")
        return None

    # Combine all data
    combined_data = pd.concat(all_data, ignore_index=True)
    total_samples = len(combined_data)

    # Shuffle the data
    combined_data = combined_data.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # Create new splits based on fractions
    splits = {}

    if 'label' in combined_data.columns:
        labels = combined_data['label']
    else:
        labels = None

    if test_frac > 0:
        # First split: train+eval vs test
        train_eval_data, test_data = train_test_split(
            combined_data, 
            test_size=test_frac, 
            random_state=random_state,
            stratify=labels
        )
        splits['test'] = test_data

        if eval_frac > 0:
            # Second split: train vs eval (from remaining data)
            eval_size = eval_frac / (train_frac + eval_frac)
            if labels is not None:
                train_eval_labels = train_eval_data['label']
            else:
                train_eval_labels = None
            train_data, eval_data = train_test_split(
                train_eval_data, 
                test_size=eval_size, 
                random_state=random_state,
                stratify=train_eval_labels
            )
            splits['train'] = train_data
            splits['eval'] = eval_data
        else:
            splits['train'] = train_eval_data
    else:
        if eval_frac > 0:
            # Only train and eval splits
            train_data, eval_data = train_test_split(
                combined_data, 
                test_size=eval_frac, 
                random_state=random_state
            )
            splits['train'] = train_data
            splits['eval'] = eval_data
        else:
            # Only train split
            splits['train'] = combined_data

    if len(original_splits.keys()) == 1:
        original_splits = splits

    return {
        "data": splits,
        "original_splits": original_splits,
        "info": dataset_info,
        "split_config": {
            "train_frac": train_frac,
            "eval_frac": eval_frac,
            "test_frac": test_frac,
            "random_state": random_state,
            "total_samples": total_samples
        }
    }

# # Function to load all datasets from data/raw directory with custom split fractions
# def load_all_datasets(data_dir, train_frac=0.8, eval_frac=0.1, test_frac=0.1, random_state=42):
#     """
#     Load all datasets from the data/raw directory with custom split fractions
    
#     Args:
#         data_dir: Path to the data directory
#         train_frac: Fraction of data for training (default: 0.8)
#         eval_frac: Fraction of data for evaluation (default: 0.1)
#         test_frac: Fraction of data for testing (default: 0.1)
#         random_state: Random seed for reproducible splits
#     """
#     from sklearn.model_selection import train_test_split
#     import numpy as np
    
#     # Validate fractions
#     if abs(train_frac + eval_frac + test_frac - 1.0) > 1e-6:
#         raise ValueError(f"Fractions must sum to 1.0, got {train_frac + eval_frac + test_frac}")
    
#     datasets = {}
    
#     if not data_dir.exists():
#         print(f"Data directory {data_dir} does not exist!")
#         return datasets
    
#     # Get all dataset directories
#     dataset_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    
#     if not dataset_dirs:
#         print("No datasets found in data/raw directory!")
#         return datasets
    
#     print(f"Found {len(dataset_dirs)} dataset directories")
#     print(f"Using split fractions: train={train_frac}, eval={eval_frac}, test={test_frac}")
    
#     for dataset_dir in dataset_dirs:
#         dataset_name = dataset_dir.name
#         print(f"\nLoading dataset: {dataset_name}")
        
#         try:
#             # Load dataset info
#             info_file = dataset_dir / "dataset_info.json"
#             if info_file.exists():
#                 with open(info_file, 'r') as f:
#                     dataset_info = json.load(f)
                
#                 # Load and combine all splits first
#                 all_data = []
#                 original_splits = {}
                
#                 for split_name in dataset_info["splits"]:
#                     json_file = dataset_dir / f"{split_name}.json"
#                     if json_file.exists():
#                         df = pd.read_json(json_file)
#                         original_splits[split_name] = df
#                         all_data.append(df)
#                         print(f"  - Loaded original {split_name}: {len(df)} samples")
#                     else:
#                         print(f"  - Warning: {split_name} file not found")
                
#                 if all_data:
#                     # Combine all data
#                     combined_data = pd.concat(all_data, ignore_index=True)
#                     total_samples = len(combined_data)
#                     print(f"  - Combined total samples: {total_samples}")
                    
#                     # Shuffle the data
#                     combined_data = combined_data.sample(frac=1, random_state=random_state).reset_index(drop=True)
                    
#                     # Create new splits based on fractions
#                     splits = {}
                    
#                     if test_frac > 0:
#                         # First split: train+eval vs test
#                         train_eval_data, test_data = train_test_split(
#                             combined_data, 
#                             test_size=test_frac, 
#                             random_state=random_state
#                         )
#                         splits['test'] = test_data
#                         print(f"  - Created test split: {len(test_data)} samples")
                        
#                         if eval_frac > 0:
#                             # Second split: train vs eval (from remaining data)
#                             eval_size = eval_frac / (train_frac + eval_frac)
#                             train_data, eval_data = train_test_split(
#                                 train_eval_data, 
#                                 test_size=eval_size, 
#                                 random_state=random_state
#                             )
#                             splits['train'] = train_data
#                             splits['eval'] = eval_data
#                             print(f"  - Created train split: {len(train_data)} samples")
#                             print(f"  - Created eval split: {len(eval_data)} samples")
#                         else:
#                             splits['train'] = train_eval_data
#                             print(f"  - Created train split: {len(train_eval_data)} samples")
#                     else:
#                         if eval_frac > 0:
#                             # Only train and eval splits
#                             train_data, eval_data = train_test_split(
#                                 combined_data, 
#                                 test_size=eval_frac, 
#                                 random_state=random_state
#                             )
#                             splits['train'] = train_data
#                             splits['eval'] = eval_data
#                             print(f"  - Created train split: {len(train_data)} samples")
#                             print(f"  - Created eval split: {len(eval_data)} samples")
#                         else:
#                             # Only train split
#                             splits['train'] = combined_data
#                             print(f"  - Created train split: {len(combined_data)} samples")
                    
#                     datasets[dataset_name] = {
#                         "data": splits,
#                         "original_splits": original_splits,
#                         "info": dataset_info,
#                         "split_config": {
#                             "train_frac": train_frac,
#                             "eval_frac": eval_frac,
#                             "test_frac": test_frac,
#                             "random_state": random_state,
#                             "total_samples": total_samples
#                         }
#                     }
                    
#                     print(f"✓ Successfully loaded and re-split {dataset_name}")
#                 else:
#                     print(f"  - No data files found for {dataset_name}")
#             else:
#                 print(f"  - Warning: dataset_info.json not found for {dataset_name}")
                
#         except Exception as e:
#             print(f"✗ Failed to load {dataset_name}: {str(e)}")
    
#     return datasets

# Testing code to validate the dataset downloading, saving, and loading logic
if __name__ == "__main__":
    # Set up directories
    # Get the absolute path to the current script
    script_dir = Path(__file__).resolve().parent
    # Point to the data/raw directory relative to the project root
    data_dir = script_dir.parent.parent / "data" / "raw"


    print(f"Using data directory: {data_dir}")
    data_dir.mkdir(parents=True, exist_ok=True)

    print("Starting tests for dataset downloading and loading...")

    # Test dataset downloading
    test_datasets = ["Emotion", "AmazonCounterfactual"]
    print("\nTesting dataset downloading...")
    download_summary = download_datasets_if_missing(test_datasets, data_dir=data_dir)
    print("Download Summary:")
    print(download_summary)

    # Test loading a single dataset
    print("\nTesting single dataset loading...")
    emotion_dataset = load_single_dataset("Emotion", data_dir, train_frac=0.7, eval_frac=0.2, test_frac=0.1, random_state=42)
    if emotion_dataset:
        print("Emotion dataset loaded successfully!")
        print("Dataset Info:")
        print(emotion_dataset["info"])
        print("Split Configuration:")
        print(emotion_dataset["split_config"])
        print("Data Splits:")
        for split_name, split_data in emotion_dataset["data"].items():
            print(f"  {split_name}: {len(split_data)} samples")

    # Test loading all datasets
    print("\nTesting loading all datasets...")
    all_datasets = load_all_datasets(data_dir, train_frac=0.8, eval_frac=0.1, test_frac=0.1, random_state=42)
    print("All Datasets Loaded:")
    for dataset_name, dataset in all_datasets.items():
        print(f"Dataset: {dataset_name}")
        print(f"  Original Name: {dataset['info']['name']}")
        print(f"  Config: {dataset['info']['config']}")
        print(f"  Total Samples: {dataset['split_config']['total_samples']}")
        print(f"  Splits: {list(dataset['data'].keys())}")
        for split_name, split_data in dataset["data"].items():
            print(f"    {split_name}: {len(split_data)} samples")

    print("\nAll tests completed successfully!")