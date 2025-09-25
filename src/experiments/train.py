def train_labeling_method(dataset, args):
    """
    Train the labeling method on the provided dataset.
    
    Args:
        dataset: The dataset to train on.
        args: Arguments containing configuration for the training process.
    
    Returns:
        model: The trained labeling model.
    """
    # Initialize the labeling method based on the provided arguments
    if args.method == "direct":
        from src.methods.direct import DirectMethod
        model = DirectMethod(args)
    else:
        raise ValueError(f"Unknown labeling method: {args.method}")

    # Train the model (if applicable)
    if hasattr(model, 'train'):
        model.train(dataset)

    return model