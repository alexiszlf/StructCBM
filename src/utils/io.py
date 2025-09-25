import yaml

def load_config(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    if not isinstance(config, dict):
        raise TypeError(f"Expected a dictionary from YAML file, but got {type(config).__name__}")
    
    class Args:
        def __init__(self, **entries):
            self.__dict__.update(entries)
    
    return Args(**config)

def load_api_keys(args, api_keys_path="config/api_keys.txt"):
    """
    Load API keys from a text file.
    
    Args:
        api_keys_path (str): Path to the API keys file.
        
    Returns:
        dict: A dictionary mapping API names to their keys.
    """
    api_keys = {}
    with open(api_keys_path, "r") as f:
        for line in f:
            if line.strip():  # Skip empty lines
                key, value = line.split()
                api_keys[key] = value.strip()

    return api_keys[args.llm_model]